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
from utils.networks import ActorVectorField, Value
from utils.optimizer_utils import compute_split_gns, estimate_hessian_trace


class FQLAgent(flax.struct.PyTreeNode):
    """Flow Q-learning (FQL) agent."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params, rng):
        """Compute the FQL critic loss."""
        rng, sample_rng = jax.random.split(rng)
        next_actions = self.sample_actions(batch['next_observations'], seed=sample_rng)
        next_actions = jnp.clip(next_actions, -1, 1)

        next_qs = self.network.select('target_critic')(batch['next_observations'], actions=next_actions)
        if self.config['q_agg'] == 'min':
            next_q = next_qs.min(axis=0)
        else:
            next_q = next_qs.mean(axis=0)

        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_q

        q = self.network.select('critic')(batch['observations'], actions=batch['actions'], params=grad_params)
        critic_loss = jnp.square(q - target_q).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    def actor_loss(self, batch, grad_params, rng, is_online=False):
        """Compute the FQL actor loss."""
        batch_size, action_dim = batch['actions'].shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)

        # BC flow loss.
        if is_online and not self.config.get('online_bc', True):
            bc_flow_loss = jnp.array(0.0)
        else:
            x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
            x_1 = batch['actions']
            t = jax.random.uniform(t_rng, (batch_size, 1))
            x_t = (1 - t) * x_0 + t * x_1
            vel = x_1 - x_0

            pred = self.network.select('actor_bc_flow')(batch['observations'], x_t, t, params=grad_params)
            bc_flow_loss = jnp.mean((pred - vel) ** 2)

        # Distillation loss.
        rng, noise_rng = jax.random.split(rng)
        noises = jax.random.normal(noise_rng, (batch_size, action_dim))
        if is_online and not self.config.get('online_distill', True):
            distill_loss = jnp.array(0.0)
        else:
            target_flow_actions = self.compute_flow_actions(batch['observations'], noises=noises)
            actor_actions = self.network.select('actor_onestep_flow')(batch['observations'], noises, params=grad_params)
            distill_loss = jnp.mean((actor_actions - target_flow_actions) ** 2)

        # Q loss.
        actor_actions = self.network.select('actor_onestep_flow')(batch['observations'], noises, params=grad_params)
        actor_actions = jnp.clip(actor_actions, -1, 1)
        qs = self.network.select('critic')(batch['observations'], actions=actor_actions)
        q = jnp.mean(qs, axis=0)

        q_loss = -q.mean()
        if self.config['normalize_q_loss']:
            lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
            q_loss = lam * q_loss

        # Total loss.
        actor_loss = bc_flow_loss + self.config['alpha'] * distill_loss + q_loss

        # Additional metrics for logging.
        actions = self.sample_actions(batch['observations'], seed=rng)
        mse = jnp.mean((actions - batch['actions']) ** 2)

        return actor_loss, {
            'actor_loss': actor_loss,
            'bc_flow_loss': bc_flow_loss,
            'distill_loss': distill_loss,
            'q_loss': q_loss,
            'q': q.mean(),
            'mse': mse,
        }

    @partial(jax.jit, static_argnames=('is_online', 'update_critic', 'update_actor'))
    def total_loss(self, batch, grad_params, rng=None, is_online=False, update_critic=True, update_actor=True):
        """Compute the total loss."""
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
            actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng, is_online=is_online)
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
        """Sample actions from the one-step policy."""
        action_seed, noise_seed = jax.random.split(seed)
        noises = jax.random.normal(
            action_seed,
            (
                *observations.shape[: -len(self.config['ob_dims'])],
                self.config['action_dim'],
            ),
        )
        actions = self.network.select('actor_onestep_flow')(observations, noises)
        actions = jnp.clip(actions, -1, 1)
        return actions

    @jax.jit
    def compute_flow_actions(
        self,
        observations,
        noises,
    ):
        """Compute actions from the BC flow model using the Euler method."""
        if self.config['encoder'] is not None:
            observations = self.network.select('actor_bc_flow_encoder')(observations)
        actions = noises
        # Euler method.
        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = self.network.select('actor_bc_flow')(observations, actions, t, is_encoded=True)
            actions = actions + vels / self.config['flow_steps']
        actions = jnp.clip(actions, -1, 1)
        return actions

    @jax.jit
    def compute_flow_loss(self, batch, rng=None):
        """Evaluate the flow matching BC loss on a batch."""
        batch_size, action_dim = batch['actions'].shape
        rng = rng if rng is not None else self.rng
        x_rng, t_rng = jax.random.split(rng, 2)

        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch['actions']
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select('actor_bc_flow')(batch['observations'], x_t, t)
        return jnp.mean((pred - vel) ** 2)

    @jax.jit
    def evaluate_critic_gap(self, obs_top, act_top, obs_bottom, act_bottom):
        """Evaluate the Q-gap between top and bottom return transition slices."""
        q_top = self.network.select('critic')(obs_top, actions=act_top).min(axis=0)
        q_bottom = self.network.select('critic')(obs_bottom, actions=act_bottom).min(axis=0)
        return jnp.mean(q_top) - jnp.mean(q_bottom)

    @jax.jit
    def compute_candidate_diagnostics(self, observations, seed=None):
        """Evaluate candidate menu diagnostics across a batch of observations."""
        b_size = observations.shape[0]
        k = self.config.get('actor_num_samples', self.config.get('num_samples', 32))
        action_dim = self.config['action_dim']

        noises = jax.random.normal(seed, (b_size, k, action_dim))
        rep_obs = jnp.repeat(jnp.expand_dims(observations, 1), k, axis=1)

        actions = self.network.select('actor_onestep_flow')(rep_obs, noises)
        actions = jnp.clip(actions, -1, 1)

        qs = self.network.select('critic')(rep_obs, actions=actions)
        q = qs.min(axis=0)
        q_best = jnp.max(q, axis=-1)
        q_mean = jnp.mean(q, axis=-1)
        best_of_k_advantage = jnp.mean(q_best - q_mean)
        mean_candidate_q = jnp.mean(q)

        diff = actions[:, :, None, :] - actions[:, None, :, :]
        dist = jnp.linalg.norm(diff, axis=-1)
        denom = jnp.maximum(k * (k - 1), 1)
        candidate_action_diversity = jnp.mean(jnp.sum(dist, axis=(-2, -1)) / denom)

        return {
            'evaluation/candidate_action_diversity': candidate_action_diversity,
            'evaluation/best_of_k_advantage': best_of_k_advantage,
            'evaluation/mean_candidate_q': mean_candidate_q,
        }

    def set_online_start(self):
        """Snapshot parameters for online drift tracking and initialize shadow optimizers."""
        return self.replace(network=self.network.set_online_start())

    def reset_optimizers(self):
        """Reset optimizer for ablation studies."""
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

        rng1, rng2 = jax.random.split(rng)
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
        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['critic'] = encoder_module()
            encoders['actor_bc_flow'] = encoder_module()
            encoders['actor_onestep_flow'] = encoder_module()

        # Define networks.
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
            encoder=encoders.get('critic'),
        )
        actor_bc_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_bc_flow'),
        )
        actor_onestep_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_onestep_flow'),
        )

        network_info = dict(
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            actor_bc_flow=(actor_bc_flow_def, (ex_observations, ex_actions, ex_times)),
            actor_onestep_flow=(actor_onestep_flow_def, (ex_observations, ex_actions)),
        )
        if encoders.get('actor_bc_flow') is not None:
            # Add actor_bc_flow_encoder to ModuleDict to make it separately callable.
            network_info['actor_bc_flow_encoder'] = (encoders.get('actor_bc_flow'), (ex_observations,))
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

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='fql',  # Agent name.
            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation dimensions (will be set automatically).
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
            q_agg='mean',  # Aggregation method for target Q values.
            alpha=10.0,  # BC coefficient (need to be tuned for each environment).
            flow_steps=10,  # Number of flow steps.
            normalize_q_loss=False,  # Whether to normalize the Q loss.
            online_bc=True,  # Whether to train the BC flow matching component during online fine-tuning.
            online_distill=True,  # Whether to train the distillation loss during online fine-tuning.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
        )
    )
    return config
