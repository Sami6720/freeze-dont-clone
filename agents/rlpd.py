import copy
from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field, scan_high_utd
from utils.networks import Actor, LogParam, Value
from utils.optimizer_utils import compute_split_gns, estimate_hessian_trace


class RLPDAgent(flax.struct.PyTreeNode):
    """Reinforcement Learning with Prior Data (RLPD) agent with action chunking."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params, rng):
        """Compute the critic ensemble Bellman loss."""
        if self.config.get('action_chunking', False) and self.config.get('horizon_length', 1) > 1:
            batch_actions = jnp.reshape(batch['actions'], (batch['actions'].shape[0], -1))
        else:
            batch_actions = batch['actions'][..., 0, :] if batch['actions'].ndim > 2 else batch['actions']

        rng, sample_rng = jax.random.split(rng)

        if batch['next_observations'].ndim == 3:
            next_obs = batch['next_observations'][..., -1, :]
        else:
            next_obs = batch['next_observations']

        next_dist = self.network.select('actor')(next_obs)
        next_actions = next_dist.sample(seed=sample_rng)

        next_qs = self.network.select('target_critic')(next_obs, next_actions)
        next_q = next_qs.mean(axis=0) - next_qs.std(axis=0) * self.config['rho']

        horizon = self.config.get('horizon_length', 1) if self.config.get('action_chunking', False) else 1
        discount_factor = self.config['discount'] ** horizon

        rewards = batch['rewards'][..., -1] if batch['rewards'].ndim > 1 else batch['rewards']
        masks = batch['masks'][..., -1] if batch['masks'].ndim > 1 else batch['masks']

        target_q = rewards + discount_factor * masks * next_q

        obs = batch['observations'][..., 0, :] if batch['observations'].ndim == 3 else batch['observations']
        q = self.network.select('critic')(obs, batch_actions, params=grad_params)

        if 'valid' in batch:
            valid = batch['valid'][..., -1] if batch['valid'].ndim > 1 else batch['valid']
            critic_loss = (jnp.square(q - target_q) * valid).mean()
        else:
            critic_loss = jnp.square(q - target_q).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
            'q_std': next_qs.std(axis=0).mean(),
        }

    def actor_loss(self, batch, grad_params, rng):
        """Compute the SAC actor loss, entropy loss, and optional auxiliary BC loss."""
        if self.config.get('action_chunking', False) and self.config.get('horizon_length', 1) > 1:
            batch_actions = jnp.reshape(batch['actions'], (batch['actions'].shape[0], -1))
        else:
            batch_actions = batch['actions'][..., 0, :] if batch['actions'].ndim > 2 else batch['actions']

        obs = batch['observations'][..., 0, :] if batch['observations'].ndim == 3 else batch['observations']

        dist = self.network.select('actor')(obs, params=grad_params)
        actions, log_probs = dist.sample_and_log_prob(seed=rng)

        # Actor Q-loss
        qs = self.network.select('critic')(obs, actions)
        q = jnp.mean(qs, axis=0) - jnp.std(qs, axis=0) * self.config['rho']

        alpha_val = self.network.select('alpha')()
        actor_loss = (log_probs * alpha_val - q).mean()

        # Entropy temperature loss
        alpha = self.network.select('alpha')(params=grad_params)
        entropy = -jax.lax.stop_gradient(log_probs).mean()
        alpha_loss = (alpha * (entropy - self.config['target_entropy'])).mean()

        # Auxiliary BC regularizer
        if self.config.get('bc_alpha', 0.0) > 0.0:
            clipped_batch_actions = jnp.clip(batch_actions, -1.0 + 1e-4, 1.0 - 1e-4)
            bc_log_probs = dist.log_prob(clipped_batch_actions)
            if 'valid' in batch:
                valid = batch['valid'][..., -1] if batch['valid'].ndim > 1 else batch['valid']
                bc_loss = -(bc_log_probs * valid).mean() * self.config['bc_alpha']
            else:
                bc_loss = -bc_log_probs.mean() * self.config['bc_alpha']
        else:
            bc_loss = jnp.array(0.0)

        total_loss = actor_loss + alpha_loss + bc_loss

        return total_loss, {
            'total_loss': total_loss,
            'actor_loss': actor_loss,
            'alpha_loss': alpha_loss,
            'bc_loss': bc_loss,
            'alpha': alpha,
            'entropy': entropy,
            'q': q.mean(),
        }

    @partial(jax.jit, static_argnames=('update_critic', 'update_actor'))
    def total_loss(self, batch, grad_params, rng=None, update_critic=True, update_actor=True):
        """Compute the total combined loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        loss = 0.0
        if update_critic:
            critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
            for k, v in critic_info.items():
                info[f'critic/{k}'] = v
            loss = loss + critic_loss

        if update_actor:
            actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
            for k, v in actor_info.items():
                info[f'actor/{k}'] = v
            loss = loss + actor_loss

        return loss, info

    def target_update(self, network, module_name):
        """Update target network parameters."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @partial(jax.jit, static_argnames=('is_online', 'update_critic', 'update_actor'))
    def update(self, batch, is_online=False, update_critic=True, update_actor=True):
        """Update the agent networks and return updated agent with info dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(
                batch,
                grad_params,
                rng=rng,
                update_critic=update_critic,
                update_actor=update_actor,
            )

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        if update_critic:
            self.target_update(new_network, 'critic')

        return self.replace(network=new_network, rng=new_rng), info

    update_high_utd = scan_high_utd

    @jax.jit
    def sample_actions(
        self,
        observations,
        seed=None,
        rng=None,
        temperature=1.0,
    ):
        """Sample actions from the actor policy."""
        key = seed if seed is not None else rng
        dist = self.network.select('actor')(observations, temperature=temperature)
        if key is not None:
            actions = dist.sample(seed=key)
        else:
            actions = dist.mode()
        actions = jnp.clip(actions, -1.0, 1.0)
        return actions

    def set_online_start(self):
        """Snapshot parameters for online drift tracking and initialize shadow optimizers."""
        return self.replace(network=self.network.set_online_start())

    def reset_optimizers(self):
        """Reset optimizer state for ablation studies."""
        return self.replace(network=self.network.reset_optimizer())

    def compute_gns(self, batch):
        """Compute Gradient Noise Scale for critic and actor."""
        def critic_loss_fn(params, b):
            _, rng = jax.random.split(self.rng)
            loss, _ = self.critic_loss(b, params, rng)
            return loss, {}

        def actor_loss_fn(params, b):
            _, rng = jax.random.split(self.rng)
            loss, _ = self.actor_loss(b, params, rng)
            return loss, {}

        gns_crit, _, _ = compute_split_gns(critic_loss_fn, self.network.params, batch)
        gns_actor, _, _ = compute_split_gns(actor_loss_fn, self.network.params, batch)

        return {
            'opt/critic/gradient_noise_scale': gns_crit,
            'opt/actor/gradient_noise_scale': gns_actor,
        }

    def compute_hessian_traces(self, batch, rng, num_samples=5):
        """Compute Hutchinson Hessian trace for critic and actor."""
        def critic_loss_fn(params, b):
            loss_rng, _ = jax.random.split(rng)
            loss, _ = self.critic_loss(b, params, loss_rng)
            return loss, {}

        def actor_loss_fn(params, b):
            loss_rng, _ = jax.random.split(rng)
            loss, _ = self.actor_loss(b, params, loss_rng)
            return loss, {}

        rng1, rng2 = jax.random.split(rng, 2)
        tr_crit = estimate_hessian_trace(critic_loss_fn, self.network.params, batch, rng1, num_samples=num_samples)
        tr_actor = estimate_hessian_trace(actor_loss_fn, self.network.params, batch, rng2, num_samples=num_samples)

        return {
            'evaluation/hessian_trace_critic': tr_crit,
            'evaluation/hessian_trace_actor': tr_actor,
        }

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new RLPD agent."""
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        horizon = config.get('horizon_length', 1)
        if config.get('action_chunking', False) and horizon > 1:
            if ex_actions.ndim == 3 and ex_actions.shape[-2] == horizon:
                full_actions = jnp.reshape(ex_actions, (ex_actions.shape[0], -1))
            else:
                full_actions = jnp.concatenate([ex_actions] * horizon, axis=-1)
        else:
            full_actions = ex_actions if ex_actions.ndim == 2 else ex_actions[..., 0, :]
        full_action_dim = full_actions.shape[-1]

        if config['target_entropy'] is None:
            config['target_entropy'] = -config['target_entropy_multiplier'] * full_action_dim

        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
            num_ensembles=config['num_qs'],
        )

        actor_def = Actor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=full_action_dim,
            layer_norm=config['actor_layer_norm'],
            tanh_squash=True,
            state_dependent_std=True,
            final_fc_init_scale=config['actor_fc_scale'],
        )

        alpha_def = LogParam(init_value=config['init_temp'])

        obs_for_init = ex_observations[..., 0, :] if ex_observations.ndim == 3 else ex_observations

        network_info = dict(
            critic=(critic_def, (obs_for_init, full_actions)),
            target_critic=(copy.deepcopy(critic_def), (obs_for_init, full_actions)),
            actor=(actor_def, (obs_for_init,)),
            alpha=(alpha_def, ()),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'], b1=config['b1'], b2=config['b2'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx, lr=config['lr'])

        params = network.params
        params['modules_target_critic'] = params['modules_critic']

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    """Get default RLPD configuration."""
    config = ml_collections.ConfigDict(
        dict(
            agent_name='rlpd',
            lr=3e-4,
            b1=0.9,
            b2=0.999,
            batch_size=256,
            actor_hidden_dims=(512, 512, 512, 512),
            actor_layer_norm=False,
            actor_fc_scale=0.01,
            value_hidden_dims=(512, 512, 512, 512),
            value_layer_norm=True,
            horizon_length=1,
            action_chunking=False,
            num_qs=10,
            rho=0.5,
            discount=0.99,
            tau=0.005,
            bc_alpha=0.0,
            target_entropy=ml_collections.config_dict.placeholder(float),
            target_entropy_multiplier=0.5,
            init_temp=1.0,
        )
    )
    return config
