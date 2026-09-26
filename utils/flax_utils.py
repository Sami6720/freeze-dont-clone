import functools
import glob
import os
import pickle
from typing import Any, Dict, Mapping, Sequence

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
import wandb

from utils.optimizer_utils import (
    compute_distribution_metrics,
    compute_optimizer_metrics,
    extract_adam_moments,
    extract_named_layers,
    step_shadow_optimizer,
    tree_cosine_sim,
    tree_l2_norm,
    tree_sub,
)

nonpytree_field = functools.partial(flax.struct.field, pytree_node=False)


class ModuleDict(nn.Module):
    """A dictionary of modules.

    This allows sharing parameters between modules and provides a convenient way to access them.

    Attributes:
        modules: Dictionary of modules.
    """

    modules: Dict[str, nn.Module]

    @nn.compact
    def __call__(self, *args, name=None, **kwargs):
        """Forward pass.

        For initialization, call with `name=None` and provide the arguments for each module in `kwargs`.
        Otherwise, call with `name=<module_name>` and provide the arguments for that module.
        """
        if name is None:
            if kwargs.keys() != self.modules.keys():
                raise ValueError(
                    f'When `name` is not specified, kwargs must contain the arguments for each module. '
                    f'Got kwargs keys {kwargs.keys()} but module keys {self.modules.keys()}'
                )
            out = {}
            for key, value in kwargs.items():
                if isinstance(value, Mapping):
                    out[key] = self.modules[key](**value)
                elif isinstance(value, Sequence):
                    out[key] = self.modules[key](*value)
                else:
                    out[key] = self.modules[key](value)
            return out

        return self.modules[name](*args, **kwargs)


class TrainState(flax.struct.PyTreeNode):
    """Custom train state for models.

    Attributes:
        step: Counter to keep track of the training steps. It is incremented by 1 after each `apply_gradients` call.
        apply_fn: Apply function of the model.
        model_def: Model definition.
        params: Parameters of the model.
        tx: optax optimizer.
        opt_state: Optimizer state.
        params_t0: Initial parameters at t=0.
        params_online_start: Snapshot of parameters at offline-to-online transition.
        shadow_opt_state: Detached shadow optimizer state initialized at online start.
        lr: Base learning rate.
    """

    step: int
    apply_fn: Any = nonpytree_field()
    model_def: Any = nonpytree_field()
    params: Any
    tx: Any = nonpytree_field()
    opt_state: Any
    params_t0: Any = None
    params_online_start: Any = None
    shadow_opt_state: Any = None
    lr: float = nonpytree_field(default=3e-4)

    @classmethod
    def create(cls, model_def, params, tx=None, lr=3e-4, **kwargs):
        """Create a new train state."""
        if tx is not None:
            opt_state = tx.init(params)
        else:
            opt_state = None

        return cls(
            step=1,
            apply_fn=model_def.apply,
            model_def=model_def,
            params=params,
            tx=tx,
            opt_state=opt_state,
            params_t0=params,
            params_online_start=None,
            shadow_opt_state=None,
            lr=lr,
            **kwargs,
        )

    def set_online_start(self):
        """Snapshot online start parameters and initialize shadow optimizer."""
        shadow_opt_state = self.tx.init(self.params) if self.tx is not None else None
        return self.replace(
            params_online_start=self.params,
            shadow_opt_state=shadow_opt_state,
        )

    def reset_optimizer(self):
        """Reset optimizer state to clean initialization."""
        new_opt_state = self.tx.init(self.params) if self.tx is not None else None
        return self.replace(
            opt_state=new_opt_state,
        )

    def __call__(self, *args, params=None, method=None, **kwargs):
        """Forward pass.

        When `params` is not provided, it uses the stored parameters.

        The typical use case is to set `params` to `None` when you want to *stop* the gradients, and to pass the current
        traced parameters when you want to flow the gradients. In other words, the default behavior is to stop the
        gradients, and you need to explicitly provide the parameters to flow the gradients.

        Args:
            *args: Arguments to pass to the model.
            params: Parameters to use for the forward pass. If `None`, it uses the stored parameters, without flowing
                the gradients.
            method: Method to call in the model. If `None`, it uses the default `apply` method.
            **kwargs: Keyword arguments to pass to the model.
        """
        if params is None:
            params = self.params
        variables = {'params': params}
        if method is not None:
            method_name = getattr(self.model_def, method)
        else:
            method_name = None

        return self.apply_fn(variables, *args, method=method_name, **kwargs)

    def select(self, name):
        """Helper function to select a module from a `ModuleDict`."""
        return functools.partial(self, name=name)

    def apply_gradients(self, grads, **kwargs):
        """Apply the gradients and return the updated state."""
        updates, new_opt_state = self.tx.update(grads, self.opt_state, self.params)
        new_params = optax.apply_updates(self.params, updates)

        return self.replace(
            step=self.step + 1,
            params=new_params,
            opt_state=new_opt_state,
            **kwargs,
        )

    def apply_loss_fn(self, loss_fn):
        """Apply the loss function and return the updated state and info.

        It additionally computes optimizer statistics and adds them to the dictionary.
        """
        grads, info = jax.grad(loss_fn, has_aux=True)(self.params)

        grad_max = jax.tree_util.tree_map(jnp.max, grads)
        grad_min = jax.tree_util.tree_map(jnp.min, grads)
        grad_norm = jax.tree_util.tree_map(jnp.linalg.norm, grads)

        grad_max_flat = jnp.concatenate([jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_max)], axis=0)
        grad_min_flat = jnp.concatenate([jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_min)], axis=0)
        grad_norm_flat = jnp.concatenate([jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_norm)], axis=0)

        final_grad_max = jnp.max(grad_max_flat)
        final_grad_min = jnp.min(grad_min_flat)
        final_grad_norm = jnp.linalg.norm(grad_norm_flat, ord=1)

        info.update(
            {
                'grad/max': final_grad_max,
                'grad/min': final_grad_min,
                'grad/norm': final_grad_norm,
            }
        )

        if self.tx is not None:
            updates, new_opt_state = self.tx.update(grads, self.opt_state, self.params)
            new_params = optax.apply_updates(self.params, updates)

            opt_metrics = compute_optimizer_metrics(
                grads=grads,
                updates=updates,
                params=self.params,
                opt_state=new_opt_state,
                params_t0=self.params_t0,
                params_online_start=self.params_online_start,
                lr=self.lr,
            )
            info.update(opt_metrics)

            mu, nu = extract_adam_moments(new_opt_state)
            if isinstance(self.params, (dict, flax.core.FrozenDict)):
                for k in self.params.keys():
                    if k.startswith('modules_target_'):
                        continue
                    sub_name = k[len('modules_'):] if k.startswith('modules_') else k
                    p_sub = self.params.get(k)
                    g_sub = grads.get(k) if isinstance(grads, (dict, flax.core.FrozenDict)) else None
                    u_sub = updates.get(k) if isinstance(updates, (dict, flax.core.FrozenDict)) else None
                    p0_sub = self.params_t0.get(k) if isinstance(self.params_t0, (dict, flax.core.FrozenDict)) else None
                    pon_sub = self.params_online_start.get(k) if isinstance(self.params_online_start, (dict, flax.core.FrozenDict)) else None
                    mu_sub = mu.get(k) if (mu is not None and isinstance(mu, (dict, flax.core.FrozenDict))) else None
                    nu_sub = nu.get(k) if (nu is not None and isinstance(nu, (dict, flax.core.FrozenDict))) else None

                    if g_sub is not None and u_sub is not None:
                        sub_g_norm = tree_l2_norm(g_sub)
                        sub_u_norm = tree_l2_norm(u_sub)
                        sub_p_norm = tree_l2_norm(p_sub)
                        info[f'opt/{sub_name}/grad/norm'] = sub_g_norm
                        info[f'opt/{sub_name}/update/norm'] = sub_u_norm
                        info[f'opt/{sub_name}/param/norm'] = sub_p_norm
                        info[f'opt/{sub_name}/update_to_grad_ratio'] = sub_u_norm / (sub_g_norm + 1e-8)
                        info[f'opt/{sub_name}/update_to_param_ratio'] = sub_u_norm / (sub_p_norm + 1e-8)
                        if mu_sub is not None:
                            info[f'opt/{sub_name}/mu_to_grad_ratio'] = tree_l2_norm(mu_sub) / (sub_g_norm + 1e-8)
                        if p0_sub is not None:
                            info[f'opt/{sub_name}/param_drift_t0'] = tree_l2_norm(tree_sub(p_sub, p0_sub))
                        if pon_sub is not None:
                            info[f'opt/{sub_name}/param_drift_online'] = tree_l2_norm(tree_sub(p_sub, pon_sub))

                        sub_dist = compute_distribution_metrics(
                            mu=mu_sub,
                            updates=u_sub,
                            grads=g_sub,
                            nu=nu_sub,
                            lr=self.lr,
                        )
                        for dk, dv in sub_dist.items():
                            info[f'opt/{sub_name}/{dk}'] = dv

                # Layer-level granular metrics
                layers_p = extract_named_layers(self.params)
                layers_g = extract_named_layers(grads) if isinstance(grads, (dict, flax.core.FrozenDict)) else {}
                layers_u = extract_named_layers(updates) if isinstance(updates, (dict, flax.core.FrozenDict)) else {}
                layers_p0 = extract_named_layers(self.params_t0) if isinstance(self.params_t0, (dict, flax.core.FrozenDict)) else {}
                layers_pon = extract_named_layers(self.params_online_start) if isinstance(self.params_online_start, (dict, flax.core.FrozenDict)) else {}
                layers_mu = extract_named_layers(mu) if (mu is not None and isinstance(mu, (dict, flax.core.FrozenDict))) else {}

                for layer_name, p_layer in layers_p.items():
                    g_layer = layers_g.get(layer_name)
                    u_layer = layers_u.get(layer_name)
                    if g_layer is not None and u_layer is not None:
                        l_g_norm = tree_l2_norm(g_layer)
                        l_u_norm = tree_l2_norm(u_layer)
                        l_p_norm = tree_l2_norm(p_layer)
                        neg_g_layer = jax.tree_util.tree_map(lambda g: -g, g_layer)
                        l_cos_sim = tree_cosine_sim(neg_g_layer, u_layer, eps=1e-8)

                        info[f'layer/{layer_name}/grad_norm'] = l_g_norm
                        info[f'layer/{layer_name}/update_norm'] = l_u_norm
                        info[f'layer/{layer_name}/param_norm'] = l_p_norm
                        info[f'layer/{layer_name}/cosine_sim_grad_update'] = l_cos_sim
                        info[f'layer/{layer_name}/update_to_grad_ratio'] = l_u_norm / (l_g_norm + 1e-8)
                        info[f'layer/{layer_name}/update_to_param_ratio'] = l_u_norm / (l_p_norm + 1e-8)

                        mu_layer = layers_mu.get(layer_name)
                        if mu_layer is not None:
                            l_mu_norm = tree_l2_norm(mu_layer)
                            info[f'layer/{layer_name}/mu_norm'] = l_mu_norm
                            info[f'layer/{layer_name}/mu_to_grad_ratio'] = l_mu_norm / (l_g_norm + 1e-8)

                        p0_layer = layers_p0.get(layer_name)
                        if p0_layer is not None:
                            info[f'layer/{layer_name}/param_drift_t0'] = tree_l2_norm(tree_sub(p_layer, p0_layer))

                        pon_layer = layers_pon.get(layer_name)
                        if pon_layer is not None:
                            info[f'layer/{layer_name}/param_drift_online'] = tree_l2_norm(tree_sub(p_layer, pon_layer))

            new_shadow_opt_state, shadow_metrics = step_shadow_optimizer(
                tx=self.tx,
                shadow_opt_state=self.shadow_opt_state,
                grads=grads,
                params=self.params,
                cont_opt_state=new_opt_state,
                cont_updates=updates,
            )
            info.update(shadow_metrics)

            new_state = self.replace(
                step=self.step + 1,
                params=new_params,
                opt_state=new_opt_state,
                shadow_opt_state=new_shadow_opt_state,
            )
        else:
            new_state = self

        return new_state, info


def save_agent(agent, save_dir, epoch, upload_to_wandb=True):
    """Save the agent to a file.

    Args:
        agent: Agent.
        save_dir: Directory to save the agent.
        epoch: Epoch number.
        upload_to_wandb: Whether to upload to WandB.
    """

    save_dict = dict(
        agent=flax.serialization.to_state_dict(agent),
    )
    save_path = os.path.join(save_dir, f'params_{epoch}.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(save_dict, f)

    print(f'Saved to {save_path}')

    if upload_to_wandb and wandb.run is not None:
        try:
            wandb.save(save_path, base_path=save_dir)
            print(f'Uploaded checkpoint {save_path} to wandb')
        except Exception as e:
            print(f'Warning: failed to upload checkpoint to wandb: {e}')


def restore_agent(agent, restore_path, restore_epoch):
    """Restore the agent from a file.

    Args:
        agent: Agent.
        restore_path: Path to the directory containing the saved agent.
        restore_epoch: Epoch number.
    """
    candidates = glob.glob(restore_path)

    assert len(candidates) == 1, f'Found {len(candidates)} candidates: {candidates}'

    restore_path = candidates[0] + f'/params_{restore_epoch}.pkl'

    with open(restore_path, 'rb') as f:
        load_dict = pickle.load(f)

    agent = flax.serialization.from_state_dict(agent, load_dict['agent'])

    print(f'Restored from {restore_path}')

    return agent


def transfer_iql_to_rlpd(
    iql_agent,
    seed,
    ex_observations,
    ex_actions,
    rlpd_config,
    target_agent_cls=None,
):
    """Transfer actor and broadcast critic weights from an IQL agent to a new RLPD/SAC agent.

    Args:
        iql_agent: Pre-trained IQLAgent.
        seed: Random seed.
        ex_observations: Example batch of observations.
        ex_actions: Example batch of actions.
        rlpd_config: Configuration dict for the target online agent.
        target_agent_cls: Target agent class (defaults to RLPDAgent).
    """
    import copy
    if target_agent_cls is None:
        from agents.rlpd import RLPDAgent
        target_agent_cls = RLPDAgent

    target_agent = target_agent_cls.create(
        seed=seed,
        ex_observations=ex_observations,
        ex_actions=ex_actions,
        config=rlpd_config,
    )

    target_params = flax.core.unfreeze(target_agent.network.params)
    iql_params = iql_agent.network.params

    # 1. Transfer actor parameters (actor_net, mean_net, and log_std_net if compatible)
    if 'modules_actor' in iql_params and 'modules_actor' in target_params:
        for submod in ['actor_net', 'mean_net', 'log_std_net']:
            if submod in iql_params['modules_actor'] and submod in target_params['modules_actor']:
                target_params['modules_actor'][submod] = iql_params['modules_actor'][submod]

    # 2. Broadcast critic parameters along ensemble dimension (axis 0)
    if 'modules_critic' in iql_params and 'modules_critic' in target_params:
        def broadcast_ensemble(src_param, tgt_param):
            src_size = src_param.shape[0]
            tgt_size = tgt_param.shape[0]
            indices = jnp.arange(tgt_size) % src_size
            return jnp.take(src_param, indices, axis=0)

        broadcasted_critic = jax.tree_util.tree_map(
            broadcast_ensemble,
            iql_params['modules_critic'],
            target_params['modules_critic'],
        )
        target_params['modules_critic'] = broadcasted_critic
        target_params['modules_target_critic'] = copy.deepcopy(broadcasted_critic)

    target_params = flax.core.unfreeze(target_params)
    new_opt_state = target_agent.network.tx.init(target_params)

    new_network = target_agent.network.replace(
        params=target_params,
        opt_state=new_opt_state,
        step=1,
        params_t0=target_params,
    )

    return target_agent.replace(network=new_network)


@functools.partial(jax.jit, static_argnames=('utd_ratio_critic', 'utd_ratio_actor', 'is_online'))
def scan_high_utd(
    agent,
    batch,
    *,
    utd_ratio_critic: int = 1,
    utd_ratio_actor: int = 1,
    is_online: bool = True,
):
    """JIT-compiled high-UTD update scanning over minibatches with decoupled UTD ratios.

    Divides the batch into minibatches for the critic (evaluated across `utd_ratio_critic`
    steps using jax.lax.scan), and updates the actor according to `utd_ratio_actor`.
    """
    batch_size = batch['rewards'].shape[0]

    # 1. Critic update(s)
    if utd_ratio_critic > 1:
        assert (
            batch_size % utd_ratio_critic == 0
        ), f'Batch size {batch_size} must be divisible by utd_ratio_critic {utd_ratio_critic}'
        minibatch_size_critic = batch_size // utd_ratio_critic

        def make_critic_minibatch(data):
            return jnp.reshape(data, (utd_ratio_critic, minibatch_size_critic) + data.shape[1:])

        critic_minibatches = jax.tree_util.tree_map(make_critic_minibatch, batch)

        def critic_scan_body(carry, minibatch):
            ag = carry
            ag, info = ag.update(
                minibatch,
                is_online=is_online,
                update_critic=True,
                update_actor=False,
            )
            return ag, info

        agent, critic_infos = jax.lax.scan(critic_scan_body, agent, critic_minibatches)
        critic_info = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), critic_infos)
    elif utd_ratio_critic == 1:
        agent, critic_info = agent.update(
            batch,
            is_online=is_online,
            update_critic=True,
            update_actor=False,
        )
    else:
        critic_info = {}

    # 2. Actor update(s)
    if utd_ratio_actor == 1:
        agent, actor_info = agent.update(
            batch,
            is_online=is_online,
            update_critic=False,
            update_actor=True,
        )
    elif utd_ratio_actor > 1:
        assert (
            batch_size % utd_ratio_actor == 0
        ), f'Batch size {batch_size} must be divisible by utd_ratio_actor {utd_ratio_actor}'
        minibatch_size_actor = batch_size // utd_ratio_actor

        def make_actor_minibatch(data):
            return jnp.reshape(data, (utd_ratio_actor, minibatch_size_actor) + data.shape[1:])

        actor_minibatches = jax.tree_util.tree_map(make_actor_minibatch, batch)

        def actor_scan_body(carry, minibatch):
            ag = carry
            ag, info = ag.update(
                minibatch,
                is_online=is_online,
                update_critic=False,
                update_actor=True,
            )
            return ag, info

        agent, actor_infos = jax.lax.scan(actor_scan_body, agent, actor_minibatches)
        actor_info = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), actor_infos)
    else:
        actor_info = {}

    merged_info = {**critic_info, **actor_info}
    return agent, merged_info

