import copy
from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field, scan_high_utd
from utils.networks import Actor, LogParam, Value
from utils.optimizer_utils import compute_split_gns, estimate_hessian_trace


def compute_mc_returns(dataset, discount=0.99, env_name='', sparse=False):
    """Compute Monte Carlo return-to-go for Cal-QL calibration."""
    rewards = np.array(dataset['rewards'])
    terminals = np.array(dataset['terminals'])
    masks = np.array(dataset.get('masks', 1.0 - terminals))
    timeouts = np.array(dataset.get('timeouts', np.zeros_like(terminals)))

    n = len(rewards)
    end_locs = np.nonzero((terminals > 0) | (timeouts > 0))[0]
    if len(end_locs) == 0 or end_locs[-1] != n - 1:
        end_locs = np.concatenate([end_locs, [n - 1]])
    start_locs = np.concatenate([[0], end_locs[:-1] + 1])

    is_sparse = sparse or ('antmaze' in env_name) or ('binary' in env_name)
    reward_neg = -1.0 if is_sparse else 0.0

    mc_returns = np.zeros(n, dtype=np.float32)
    for s, e in zip(start_locs, end_locs):
        ep_rewards = rewards[s : e + 1]
        ep_masks = masks[s : e + 1]
        if is_sparse and np.all(ep_rewards == reward_neg):
            mc_returns[s : e + 1] = reward_neg / (1.0 - discount)
        else:
            prev_return = 0.0
            for i in reversed(range(len(ep_rewards))):
                ret = ep_rewards[i] + discount * prev_return * ep_masks[i]
                mc_returns[s + i] = ret
                prev_return = ret
    return mc_returns


class CalQLAgent(flax.struct.PyTreeNode):
    """Calibrated Q-Learning (Cal-QL) and Conservative Q-Learning (CQL) agent.

    Subclasses SAC architecture, supporting offline conservative pretraining with
    candidate action sampling and Monte Carlo return lower-bounding, and seamless
    transition to online SAC fine-tuning.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params, rng, is_online=False):
        """Compute the critic loss (TD loss + optional CQL / CalQL conservative penalty)."""
        batch_size = batch['rewards'].shape[0]
        action_dim = batch['actions'].shape[-1]
        obs_dim = batch['observations'].shape[-1]
        info = {}

        # 1. Target Q computation (TD loss)
        use_max_target = self.config['cql_max_target_backup'] and (not is_online or self.config['online_cql'])
        rng, next_rng = jax.random.split(rng)

        if use_max_target:
            next_dist = self.network.select('actor')(batch['next_observations'])
            next_actions, next_log_probs = next_dist.sample_and_log_prob(
                seed=next_rng, sample_shape=(self.config['cql_n_actions'],)
            )
            # Shapes: (n_actions, batch_size, action_dim) -> transpose to (batch_size, n_actions, action_dim)
            next_actions = jnp.swapaxes(next_actions, 0, 1)
            next_log_probs = jnp.swapaxes(next_log_probs, 0, 1)

            next_obs_rep = jnp.broadcast_to(
                jnp.expand_dims(batch['next_observations'], 1),
                (batch_size, self.config['cql_n_actions'], obs_dim),
            )
            next_qs = self.network.select('target_critic')(next_obs_rep, next_actions)
            # next_qs shape: (num_critics, batch_size, n_actions)
            if self.config.get('critic_subsample_size') is not None:
                rng, subsample_rng = jax.random.split(rng)
                subsample_idcs = jax.random.randint(
                    subsample_rng,
                    (self.config['critic_subsample_size'],),
                    0,
                    self.config.get('num_qs', next_qs.shape[0]),
                )
                next_qs = next_qs[subsample_idcs]

            if self.config['q_agg'] == 'min':
                next_q = next_qs.min(axis=0)
            else:
                next_q = next_qs.mean(axis=0)

            if self.config['backup_entropy']:
                next_q = (
                    next_q
                    - self.config['discount']
                    * batch['masks'][:, None]
                    * next_log_probs
                    * self.network.select('alpha')()
                )
            next_q = next_q.max(axis=-1)  # (batch_size,)
        else:
            next_dist = self.network.select('actor')(batch['next_observations'])
            next_actions, next_log_probs = next_dist.sample_and_log_prob(seed=next_rng)

            next_qs = self.network.select('target_critic')(batch['next_observations'], next_actions)
            if self.config.get('critic_subsample_size') is not None:
                rng, subsample_rng = jax.random.split(rng)
                subsample_idcs = jax.random.randint(
                    subsample_rng,
                    (self.config['critic_subsample_size'],),
                    0,
                    self.config.get('num_qs', next_qs.shape[0]),
                )
                next_qs = next_qs[subsample_idcs]

            if self.config['q_agg'] == 'min':
                next_q = next_qs.min(axis=0)
            else:
                next_q = next_qs.mean(axis=0)

            if self.config['backup_entropy']:
                next_q = next_q - self.config['discount'] * batch['masks'] * next_log_probs * self.network.select('alpha')()

        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_q
        q = self.network.select('critic')(batch['observations'], batch['actions'], params=grad_params)

        if self.config['use_td_loss']:
            td_loss = jnp.square(q - target_q).mean()
        else:
            td_loss = 0.0

        info['td_loss'] = td_loss
        info['q_mean'] = q.mean()
        info['q_max'] = q.max()
        info['q_min'] = q.min()

        # 2. Conservative penalty (CQL / Cal-QL)
        apply_cql = self.config['use_cql_loss'] and (not is_online or self.config['online_cql'])
        if apply_cql:
            rng, action_rng, cur_rng, nxt_rng = jax.random.split(rng, 4)

            # Sample candidate actions
            if self.config['cql_action_sample_method'] == 'uniform':
                cql_random_actions = jax.random.uniform(
                    action_rng,
                    shape=(batch_size, self.config['cql_n_actions'], action_dim),
                    minval=-1.0,
                    maxval=1.0,
                )
            elif self.config['cql_action_sample_method'] == 'normal':
                cql_random_actions = jax.random.normal(
                    action_rng,
                    shape=(batch_size, self.config['cql_n_actions'], action_dim),
                )
            else:
                raise NotImplementedError(f"Unsupported action sampling method: {self.config['cql_action_sample_method']}")

            cur_dist = self.network.select('actor')(batch['observations'])
            cql_cur_actions, cql_cur_log_pis = cur_dist.sample_and_log_prob(
                seed=cur_rng, sample_shape=(self.config['cql_n_actions'],)
            )
            cql_cur_actions = jnp.swapaxes(cql_cur_actions, 0, 1)
            cql_cur_log_pis = jnp.swapaxes(cql_cur_log_pis, 0, 1)

            nxt_dist = self.network.select('actor')(batch['next_observations'])
            cql_nxt_actions, cql_nxt_log_pis = nxt_dist.sample_and_log_prob(
                seed=nxt_rng, sample_shape=(self.config['cql_n_actions'],)
            )
            cql_nxt_actions = jnp.swapaxes(cql_nxt_actions, 0, 1)
            cql_nxt_log_pis = jnp.swapaxes(cql_nxt_log_pis, 0, 1)

            all_sampled_actions = jnp.concatenate(
                [cql_random_actions, cql_cur_actions, cql_nxt_actions],
                axis=1,
            )  # (batch_size, 3 * cql_n_actions, action_dim)

            obs_expanded = jnp.broadcast_to(
                jnp.expand_dims(batch['observations'], 1),
                (batch_size, all_sampled_actions.shape[1], obs_dim),
            )
            cql_q_samples = self.network.select('critic')(obs_expanded, all_sampled_actions, params=grad_params)
            # cql_q_samples shape: (num_critics, batch_size, 3 * cql_n_actions)

            q_pred = q
            if self.config.get('critic_subsample_size') is not None:
                rng, subsample_rng = jax.random.split(rng)
                subsample_idcs = jax.random.randint(
                    subsample_rng,
                    (self.config['critic_subsample_size'],),
                    0,
                    self.config['num_qs'],
                )
                cql_q_samples = cql_q_samples[subsample_idcs]
                q_pred = q_pred[subsample_idcs]

            # Cal-QL calibration: lower-bound candidate Q values by Monte Carlo returns
            if self.config['use_calql'] and 'mc_returns' in batch:
                if self.config['calql_bound_random_actions']:
                    mc_lower_bound = jnp.repeat(
                        batch['mc_returns'].reshape(1, -1, 1),
                        self.config['cql_n_actions'] * 3,
                        axis=2,
                    )
                else:
                    fake_lower_bound = jnp.full(
                        (1, batch_size, self.config['cql_n_actions']),
                        -jnp.inf,
                    )
                    real_lower_bound = jnp.repeat(
                        batch['mc_returns'].reshape(1, -1, 1),
                        self.config['cql_n_actions'] * 2,
                        axis=2,
                    )
                    mc_lower_bound = jnp.concatenate(
                        [fake_lower_bound, real_lower_bound], axis=2
                    )

                calql_bound_rate = (cql_q_samples < mc_lower_bound).mean()
                cql_q_samples = jnp.maximum(cql_q_samples, mc_lower_bound)
                info['calql_bound_rate'] = calql_bound_rate

            # Importance sampling adjustment
            if self.config['cql_importance_sample']:
                random_density = -action_dim * jnp.log(2.0)
                random_log_pis = jnp.full((batch_size, self.config['cql_n_actions']), random_density)
                importance_prob = jnp.concatenate(
                    [random_log_pis, cql_cur_log_pis, cql_nxt_log_pis],
                    axis=1,
                )
                cql_q_samples = cql_q_samples - jnp.expand_dims(importance_prob, 0)
            else:
                cql_q_samples = jnp.concatenate(
                    [cql_q_samples, jnp.expand_dims(q_pred, -1)],
                    axis=-1,
                )
                cql_q_samples = cql_q_samples - jnp.log(cql_q_samples.shape[-1]) * self.config['cql_temp']

            # Log-sum-exp over candidate actions
            cql_ood_values = (
                jax.scipy.special.logsumexp(
                    cql_q_samples / self.config['cql_temp'], axis=-1
                )
                * self.config['cql_temp']
            )
            cql_q_diff = cql_ood_values - q_pred

            if self.config['cql_autotune_alpha']:
                cql_alpha = self.network.select('cql_alpha')(params=grad_params)
                cql_loss = (cql_q_diff - self.config['cql_target_action_gap']).mean()
                cql_alpha_loss = cql_alpha * (self.config['cql_target_action_gap'] - jax.lax.stop_gradient(cql_q_diff.mean()))
                critic_loss = td_loss + jax.lax.stop_gradient(cql_alpha) * cql_loss
                info['cql_alpha_loss'] = cql_alpha_loss
            else:
                cql_alpha = self.config['cql_alpha']
                cql_loss = jnp.clip(
                    cql_q_diff,
                    self.config['cql_clip_diff_min'],
                    self.config['cql_clip_diff_max'],
                ).mean()
                critic_loss = td_loss + cql_alpha * cql_loss

            info['cql_loss'] = cql_loss
            info['cql_alpha'] = cql_alpha
            info['cql_diff'] = cql_q_diff.mean()
            info['cql_ood_values'] = cql_ood_values.mean()
        else:
            critic_loss = td_loss

        info['critic_loss'] = critic_loss
        return critic_loss, info

    def actor_loss(self, batch, grad_params, rng):
        """Compute the SAC actor loss."""
        dist = self.network.select('actor')(batch['observations'], params=grad_params)
        actions, log_probs = dist.sample_and_log_prob(seed=rng)

        # Actor loss
        qs = self.network.select('critic')(batch['observations'], actions)
        if self.config['q_agg'] == 'min':
            q = qs.min(axis=0)
        else:
            q = jnp.mean(qs, axis=0)

        actor_loss = (log_probs * self.network.select('alpha')() - q).mean()

        # Entropy loss
        alpha = self.network.select('alpha')(params=grad_params)
        entropy = -jax.lax.stop_gradient(log_probs).mean()
        alpha_loss = (alpha * (entropy - self.config['target_entropy'])).mean()

        total_loss = actor_loss + alpha_loss

        if self.config['tanh_squash']:
            action_std = dist._distribution.stddev()
        else:
            action_std = dist.stddev().mean()

        return total_loss, {
            'total_loss': total_loss,
            'actor_loss': actor_loss,
            'alpha_loss': alpha_loss,
            'alpha': alpha,
            'entropy': -log_probs.mean(),
            'std': action_std.mean(),
            'q': q.mean(),
        }

    @partial(jax.jit, static_argnames=('is_online', 'update_critic', 'update_actor'))
    def total_loss(self, batch, grad_params, rng=None, is_online=False, update_critic=True, update_actor=True):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        loss = 0.0
        if update_critic:
            critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng, is_online=is_online)
            for k, v in critic_info.items():
                info[f'critic/{k}'] = v
            loss = loss + critic_loss
            if 'cql_alpha_loss' in critic_info:
                loss = loss + critic_info['cql_alpha_loss']

        if update_actor:
            actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
            for k, v in actor_info.items():
                info[f'actor/{k}'] = v
            loss = loss + actor_loss

        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @partial(jax.jit, static_argnames=('is_online', 'update_critic', 'update_actor'))
    def update(self, batch, is_online=False, update_critic=True, update_actor=True):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(
                batch,
                grad_params,
                rng=rng,
                is_online=is_online,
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
        temperature=1.0,
    ):
        """Sample actions from the actor."""
        dist = self.network.select('actor')(observations, temperature=temperature)
        actions = dist.sample(seed=seed)
        actions = jnp.clip(actions, -1, 1)
        return actions

    def reset_optimizers(self):
        """Reset optimizer state for ablation studies."""
        return self.replace(network=self.network.reset_optimizer())

    def compute_gns(self, batch):
        """Compute Gradient Noise Scale for critic and actor."""
        def critic_loss_fn(params, b):
            _, rng = jax.random.split(self.rng)
            loss, _ = self.critic_loss(b, params, rng, is_online=False)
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
            loss, _ = self.critic_loss(b, params, loss_rng, is_online=False)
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
        """Create a new CalQL agent."""
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        action_dim = ex_actions.shape[-1]

        if config['target_entropy'] is None:
            config['target_entropy'] = -config['target_entropy_multiplier'] * action_dim

        # Define networks
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
        )
        actor_def = Actor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            tanh_squash=config['tanh_squash'],
            state_dependent_std=config['state_dependent_std'],
            const_std=False,
            final_fc_init_scale=config['actor_fc_scale'],
        )

        alpha_def = LogParam()
        cql_alpha_def = LogParam(init_value=config['cql_alpha'])

        network_info = dict(
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            actor=(actor_def, (ex_observations,)),
            alpha=(alpha_def, ()),
            cql_alpha=(cql_alpha_def, ()),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(
            learning_rate=config['lr'],
            b1=config.get('b1', 0.9),
            b2=config.get('b2', 0.999),
        )
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx, lr=config['lr'])

        params = network.params
        params['modules_target_critic'] = params['modules_critic']

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='calql',
            lr=3e-4,
            b1=0.9,
            b2=0.999,
            batch_size=256,
            actor_hidden_dims=(512, 512, 512, 512),
            value_hidden_dims=(512, 512, 512, 512),
            layer_norm=True,
            actor_layer_norm=False,
            discount=0.99,
            tau=0.005,
            target_entropy=ml_collections.config_dict.placeholder(float),
            target_entropy_multiplier=0.5,
            tanh_squash=True,
            state_dependent_std=True,
            actor_fc_scale=0.01,
            q_agg='min',
            backup_entropy=False,
            num_qs=2,
            critic_subsample_size=None,
            # CQL / CalQL specific configs
            cql_n_actions=10,
            cql_action_sample_method='uniform',
            cql_max_target_backup=True,
            cql_importance_sample=True,
            cql_autotune_alpha=False,
            cql_alpha=5.0,
            cql_target_action_gap=1.0,
            cql_temp=1.0,
            cql_clip_diff_min=-float('inf'),
            cql_clip_diff_max=float('inf'),
            use_td_loss=True,
            use_cql_loss=True,
            online_cql=False,
            use_calql=True,
            calql_bound_random_actions=False,
        )
    )
    return config
