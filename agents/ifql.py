from functools import partial
import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field, scan_high_utd
from utils.networks import Actor, ActorVectorField, Value
from utils.optimizer_utils import compute_split_gns, estimate_hessian_trace


class IFQLAgent(flax.struct.PyTreeNode):
    """Implicit flow Q-learning (IFQL) agent.

    IFQL is the flow variant of implicit diffusion Q-learning (IDQL).
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()
    is_online: bool = nonpytree_field(default=False)

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**2)

    def value_loss(self, batch, grad_params):
        """Compute the IQL value loss."""
        q1, q2 = self.network.select('target_critic')(batch['observations'], actions=batch['actions'])
        q = jnp.minimum(q1, q2)
        v = self.network.select('value')(batch['observations'], params=grad_params)
        value_loss = self.expectile_loss(q - v, q - v, self.config['expectile']).mean()

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
        }

    def critic_loss(self, batch, grad_params, rng=None):
        """Compute the critic loss."""
        if self.config.get('critic_type', 'iql') == 'bellman':
            rng = rng if rng is not None else self.rng
            sample_rng, _ = jax.random.split(rng)
            next_actions = self.sample_actions(batch['next_observations'], seed=sample_rng)
            next_q1, next_q2 = self.network.select('target_critic')(batch['next_observations'], actions=next_actions)
            next_q = jnp.minimum(next_q1, next_q2)
            target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_q

            q1, q2 = self.network.select('critic')(batch['observations'], actions=batch['actions'], params=grad_params)
            critic_loss = ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean()

            return critic_loss, {
                'critic_loss': critic_loss,
                'q_mean': target_q.mean(),
                'q_max': target_q.max(),
                'q_min': target_q.min(),
                'target_variance': jnp.var(target_q),
            }
        else:
            next_v = self.network.select('value')(batch['next_observations'])
            q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v

            q1, q2 = self.network.select('critic')(batch['observations'], actions=batch['actions'], params=grad_params)
            critic_loss = ((q1 - q) ** 2 + (q2 - q) ** 2).mean()

            return critic_loss, {
                'critic_loss': critic_loss,
                'q_mean': q.mean(),
                'q_max': q.max(),
                'q_min': q.min(),
                'target_variance': jnp.var(q),
            }

    def actor_loss(self, batch, grad_params, rng=None):
        """Compute the behavioral actor loss."""
        if self.config.get('actor_type', 'flow') == 'gaussian':
            dist = self.network.select('actor')(batch['observations'], params=grad_params)
            actions = dist.mode()
            actor_loss = jnp.mean(jnp.square(actions - batch['actions']))

            return actor_loss, {
                'actor_loss': actor_loss,
                'mse': actor_loss,
            }
        else:
            batch_size, action_dim = batch['actions'].shape
            rng, x_rng, t_rng = jax.random.split(rng, 3)

            x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
            x_1 = batch['actions']
            t = jax.random.uniform(t_rng, (batch_size, 1))
            x_t = (1 - t) * x_0 + t * x_1
            vel = x_1 - x_0

            pred = self.network.select('actor_flow')(batch['observations'], x_t, t, params=grad_params)
            actor_loss = jnp.mean((pred - vel) ** 2)

            return actor_loss, {
                'actor_loss': actor_loss,
            }

    @partial(jax.jit, static_argnames=('is_online', 'update_critic', 'update_actor'))
    def total_loss(self, batch, grad_params, rng=None, is_online=False, update_critic=True, update_actor=True):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        loss = 0.0
        if update_critic:
            if self.config.get('critic_type', 'iql') == 'iql':
                value_loss, value_info = self.value_loss(batch, grad_params)
                for k, v in value_info.items():
                    info[f'value/{k}'] = v
                loss = loss + value_loss

            critic_loss, critic_info = self.critic_loss(batch, grad_params, rng=rng)
            for k, v in critic_info.items():
                info[f'critic/{k}'] = v

            loss = loss + critic_loss

        if update_actor:
            if is_online and not self.config.get('online_bc', True):
                actor_loss = jnp.array(0.0)
                info['actor/actor_loss'] = jnp.array(0.0)
            else:
                rng, actor_rng = jax.random.split(rng)
                actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
                for k, v in actor_info.items():
                    info[f'actor/{k}'] = v
            alpha = self.config.get('alpha', 1.0)
            loss = loss + alpha * actor_loss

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

        return self.replace(network=new_network, rng=new_rng, is_online=is_online), info

    update_high_utd = scan_high_utd

    def set_online_start(self):
        """Snapshot parameters for online drift tracking and initialize shadow optimizers."""
        return self.replace(network=self.network.set_online_start(), is_online=True)

    def reset_optimizers(self):
        """Reset optimizer for ablation studies."""
        return self.replace(network=self.network.reset_optimizer())

    def compute_gns(self, batch):
        """Compute Gradient Noise Scale for value, critic and actor."""
        def value_loss_fn(params, b):
            loss, _ = self.value_loss(b, params)
            return loss, {}

        def critic_loss_fn(params, b):
            loss, _ = self.critic_loss(b, params)
            return loss, {}

        def actor_loss_fn(params, b):
            _, rng = jax.random.split(self.rng)
            loss, _ = self.actor_loss(b, params, rng)
            return loss, {}

        gns_val, _, _ = compute_split_gns(value_loss_fn, self.network.params, batch)
        gns_crit, _, _ = compute_split_gns(critic_loss_fn, self.network.params, batch)
        gns_actor, _, _ = compute_split_gns(actor_loss_fn, self.network.params, batch)

        return {
            'opt/value/gradient_noise_scale': gns_val,
            'opt/critic/gradient_noise_scale': gns_crit,
            'opt/actor/gradient_noise_scale': gns_actor,
        }

    def compute_hessian_traces(self, batch, rng, num_samples=5):
        """Compute Hutchinson Hessian trace for value, critic and actor."""
        def value_loss_fn(params, b):
            loss, _ = self.value_loss(b, params)
            return loss, {}

        def critic_loss_fn(params, b):
            loss, _ = self.critic_loss(b, params)
            return loss, {}

        def actor_loss_fn(params, b):
            loss_rng, _ = jax.random.split(rng)
            loss, _ = self.actor_loss(b, params, loss_rng)
            return loss, {}

        rng1, rng2, rng3 = jax.random.split(rng, 3)
        tr_val = estimate_hessian_trace(value_loss_fn, self.network.params, batch, rng1, num_samples=num_samples)
        tr_crit = estimate_hessian_trace(critic_loss_fn, self.network.params, batch, rng2, num_samples=num_samples)
        tr_actor = estimate_hessian_trace(actor_loss_fn, self.network.params, batch, rng3, num_samples=num_samples)

        return {
            'evaluation/hessian_trace_value': tr_val,
            'evaluation/hessian_trace_critic': tr_crit,
            'evaluation/hessian_trace_actor': tr_actor,
        }

    @jax.jit
    def sample_actions(
        self,
        observations,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor."""
        is_single = (observations.ndim == 1)
        if is_single:
            observations = jnp.expand_dims(observations, 0)

        orig_observations = observations
        if self.config['encoder'] is not None:
            enc_name = 'actor_encoder' if self.config.get('actor_type', 'flow') == 'gaussian' else 'actor_flow_encoder'
            observations = self.network.select(enc_name)(observations)
        action_seed, _ = jax.random.split(seed)

        b_size = observations.shape[0]
        k = self.config['num_samples']
        action_dim = self.config['action_dim']

        if self.is_online and self.config.get('online_uniform_proposals', False):
            actions = jax.random.uniform(action_seed, (b_size, k, action_dim), minval=-1.0, maxval=1.0)
        elif self.config.get('actor_type', 'flow') == 'gaussian':
            dist = self.network.select('actor')(observations, temperature=temperature)
            actions = dist.sample(seed=action_seed, sample_shape=(k,))
            actions = jnp.transpose(actions, (1, 0, 2))  # (b_size, k, action_dim)
            actions = jnp.clip(actions, -1, 1)
        else:
            actions = jax.random.normal(action_seed, (b_size, k, action_dim))
            n_observations = jnp.repeat(jnp.expand_dims(observations, 1), k, axis=1)
            flow_steps = self.config['flow_steps']
            for i in range(flow_steps):
                t = jnp.full((b_size, k, 1), i / flow_steps)
                vels = self.network.select('actor_flow')(n_observations, actions, t, is_encoded=True)
                actions = actions + vels / flow_steps
            actions = jnp.clip(actions, -1, 1)

        # Pick the action with the highest Q-value using online critic
        n_orig_observations = jnp.repeat(jnp.expand_dims(orig_observations, 1), k, axis=1)
        qs = self.network.select('critic')(n_orig_observations, actions=actions).min(axis=0)  # (b_size, k)
        indices = jnp.argmax(qs, axis=-1)  # (b_size,)
        best_actions = actions[jnp.arange(b_size), indices]  # (b_size, action_dim)

        if is_single:
            return best_actions[0]
        return best_actions

    @jax.jit
    def compute_candidate_diagnostics(self, observations, seed=None):
        """Evaluate candidate menu diagnostics across a batch of observations."""
        orig_observations = observations
        if self.config['encoder'] is not None:
            enc_name = 'actor_encoder' if self.config.get('actor_type', 'flow') == 'gaussian' else 'actor_flow_encoder'
            observations = self.network.select(enc_name)(observations)
        action_seed, _ = jax.random.split(seed)

        b_size = observations.shape[0]
        k = self.config['num_samples']
        action_dim = self.config['action_dim']

        if self.is_online and self.config.get('online_uniform_proposals', False):
            actions = jax.random.uniform(action_seed, (b_size, k, action_dim), minval=-1.0, maxval=1.0)
        elif self.config.get('actor_type', 'flow') == 'gaussian':
            dist = self.network.select('actor')(observations)
            actions = dist.sample(seed=action_seed, sample_shape=(k,))
            actions = jnp.transpose(actions, (1, 0, 2))  # (b_size, k, action_dim)
            actions = jnp.clip(actions, -1, 1)
        else:
            actions = jax.random.normal(action_seed, (b_size, k, action_dim))
            n_observations = jnp.repeat(jnp.expand_dims(observations, 1), k, axis=1)
            n_orig_observations = jnp.repeat(jnp.expand_dims(orig_observations, 1), k, axis=1)

            flow_steps = self.config['flow_steps']
            for i in range(flow_steps):
                t = jnp.full((b_size, k, 1), i / flow_steps)
                vels = self.network.select('actor_flow')(n_observations, actions, t, is_encoded=True)
                actions = actions + vels / flow_steps
            actions = jnp.clip(actions, -1, 1)

        n_orig_observations = jnp.repeat(jnp.expand_dims(orig_observations, 1), k, axis=1)
        qs = self.network.select('critic')(n_orig_observations, actions=actions)
        q_all = qs.min(axis=0)
        q_best = jnp.max(q_all, axis=-1)
        q_mean = jnp.mean(q_all, axis=-1)

        best_of_k_advantage = jnp.mean(q_best - q_mean)
        mean_candidate_q = jnp.mean(q_all)

        v = self.network.select('value')(orig_observations)
        q_selected_minus_v = jnp.mean(q_best - v)

        diff = actions[:, :, None, :] - actions[:, None, :, :]
        dist = jnp.linalg.norm(diff, axis=-1)
        denom = jnp.maximum(k * (k - 1), 1)
        candidate_action_diversity = jnp.mean(jnp.sum(dist, axis=(-2, -1)) / denom)

        return {
            'evaluation/mean_candidate_q': mean_candidate_q,
            'evaluation/candidate_action_diversity': candidate_action_diversity,
            'evaluation/best_of_k_advantage': best_of_k_advantage,
            'evaluation/q_selected_minus_v': q_selected_minus_v,
        }

    @jax.jit
    def evaluate_critic_gap(self, obs_top, act_top, obs_bottom, act_bottom):
        """Evaluate the Q-gap between top and bottom return transition slices."""
        q_top = self.network.select('critic')(obs_top, actions=act_top).min(axis=0)
        q_bottom = self.network.select('critic')(obs_bottom, actions=act_bottom).min(axis=0)
        return jnp.mean(q_top) - jnp.mean(q_bottom)

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_times = ex_actions[..., :1]
        action_dim = ex_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['value'] = encoder_module()
            encoders['critic'] = encoder_module()
            encoders['actor_flow'] = encoder_module()
            encoders['actor'] = encoder_module()

        # Define networks.
        value_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=1,
            encoder=encoders.get('value'),
        )
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
            encoder=encoders.get('critic'),
        )

        network_info = dict(
            value=(value_def, (ex_observations,)),
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
        )

        if config.get('actor_type', 'flow') == 'gaussian':
            actor_def = Actor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                layer_norm=config['actor_layer_norm'],
                tanh_squash=config.get('tanh_squash', True),
                state_dependent_std=False,
                const_std=True,
                final_fc_init_scale=1e-2,
                encoder=encoders.get('actor'),
            )
            network_info['actor'] = (actor_def, (ex_observations,))
            if encoders.get('actor') is not None:
                network_info['actor_encoder'] = (encoders.get('actor'), (ex_observations,))
        else:
            actor_flow_def = ActorVectorField(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                layer_norm=config['actor_layer_norm'],
                encoder=encoders.get('actor_flow'),
            )
            network_info['actor_flow'] = (actor_flow_def, (ex_observations, ex_actions, ex_times))
            if encoders.get('actor_flow') is not None:
                # Add actor_flow_encoder to ModuleDict to make it separately callable.
                network_info['actor_flow_encoder'] = (encoders.get('actor_flow'), (ex_observations,))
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

        params = network_params
        params['modules_target_critic'] = params['modules_critic']

        config['action_dim'] = action_dim
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='ifql',  # Agent name.
            actor_type='flow',  # Actor type: 'flow' or 'gaussian'.
            critic_type='iql',  # Critic update type: 'iql' (expectile) or 'bellman' (Double Q Best-of-N).
            tanh_squash=True,  # Whether to use tanh squash for Gaussian actor.
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension (will be set automatically).
            lr=3e-4,  # Learning rate.
            b1=0.9,  # Adam beta1.
            b2=0.999,  # Adam beta2.
            batch_size=256,  # Batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            actor_layer_norm=False,  # Whether to use layer normalization for the actor.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            expectile=0.9,  # IQL expectile.
            alpha=1.0,  # BC loss weight.
            num_samples=32,  # Number of action samples for rejection sampling.
            flow_steps=10,  # Number of flow steps.
            online_bc=True,  # Whether to train the BC flow matching component during online fine-tuning.
            online_uniform_proposals=False,  # Whether to propose actions uniformly in [-1, 1] during online phase.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
        )
    )
    return config
