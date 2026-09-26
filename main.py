import os
import platform

import json
import math
import random
import time

import jax
import jax.numpy as jnp
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
import pickle
import flax
from utils.datasets import Dataset, ReplayBuffer
from utils.evaluation import evaluate, flatten
from utils.flax_utils import restore_agent, save_agent, transfer_iql_to_rlpd
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb


def is_robomimic_env(env_name):
    if "low_dim" not in env_name:
        return False
    parts = env_name.split("-")
    if len(parts) != 3:
        return False
    task, dataset_type, hdf5_type = parts
    return task in ("lift", "can", "square", "transport", "tool_hang") and dataset_type in ("mh", "ph")


FLAGS = flags.FLAGS

flags.DEFINE_string('wandb_entity', 'specify-this', 'Wandb entity name.')
flags.DEFINE_string('project_name', 'private-fql', 'Project name.')
flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-double-play-singletask-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', os.path.join(os.environ['SLURM_TMPDIR'], 'exp') if 'SLURM_TMPDIR' in os.environ else 'exp/', 'Save directory.')
flags.DEFINE_bool('exact_save_dir', False, 'If True, save_dir is used directly without appending project, group, or exp_name.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')
flags.DEFINE_string('restore_checkpoint_path', None, 'Direct path to a .pkl checkpoint file to restore.')
flags.DEFINE_bool('freeze_critic', False, 'Whether to freeze critic parameters and only update the actor.')

flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer('online_steps', 0, 'Number of online steps.')
flags.DEFINE_integer('buffer_size', 2000000, 'Replay buffer size.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 100000, 'Saving interval.')
flags.DEFINE_bool('save_to_wandb', True, 'Whether to upload saved checkpoints to WandB.')
flags.DEFINE_integer('transition_window_steps', 10000, 'Number of steps after offline-to-online transition for high-frequency logging.')
flags.DEFINE_integer('transition_log_interval', 25, 'Logging interval during the transition window.')
flags.DEFINE_integer('transition_eval_interval', 1000, 'Evaluation interval during the transition window (0 to disable).')

flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_integer('video_episodes', 0, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')

flags.DEFINE_float('p_aug', None, 'Probability of applying image augmentation.')
flags.DEFINE_integer('frame_stack', None, 'Number of frames to stack.')
flags.DEFINE_integer('balanced_sampling', 0, 'Whether to use balanced sampling for online fine-tuning.')
flags.DEFINE_bool('include_offline_data_online', True, 'Whether to include offline data in the replay buffer during online fine-tuning.')
flags.DEFINE_bool('online_bc', True, 'Whether to train the BC flow matching component during online fine-tuning.')
flags.DEFINE_bool('online_distill', True, 'Whether to train the distillation loss during online fine-tuning in FQL.')
flags.DEFINE_bool('online_cql', False, 'Whether to use CQL loss during online fine-tuning for CalQL.')
flags.DEFINE_integer('online_start_training', 0, 'Minimum replay buffer transitions before starting online agent gradient updates.')
flags.DEFINE_bool('reset_opt_on_transition', False, 'Whether to reset optimizer at offline-to-online transition.')
flags.DEFINE_bool('track_hessian', False, 'Whether to compute Hessian trace during evaluation intervals.')
flags.DEFINE_bool('track_gns', True, 'Whether to compute Gradient Noise Scale at log intervals.')
flags.DEFINE_bool('track_bc_diagnostics', True, 'Whether to track online BC diagnostic suite.')
flags.DEFINE_bool('actor_layer_norm', None, 'Whether to use layer normalization for the actor.')
flags.DEFINE_integer('horizon_length', 1, 'Action chunking length.')
flags.DEFINE_bool('sparse', False, 'Make the task sparse reward.')
flags.DEFINE_integer('utd_ratio', 1, 'Number of gradient update steps per environment step during online training.')
flags.DEFINE_integer('utd_ratio_critic', None, 'Critic update-to-data ratio. If None, defaults to utd_ratio.')
flags.DEFINE_integer('utd_ratio_actor', None, 'Actor update-to-data ratio. If None, defaults to 1 when utd_ratio > 1, else utd_ratio.')
flags.DEFINE_integer('num_qs', None, 'Number of critic ensemble members (e.g. 10 for REDQ/WSRL).')
flags.DEFINE_integer('critic_subsample_size', None, 'Number of target critics to subsample for Bellman target (e.g. 2 for REDQ/WSRL).')
flags.DEFINE_string('online_agent', None, 'Agent to transition to for online fine-tuning (e.g. rlpd or sac).')
flags.DEFINE_string('online_config', None, 'Comma-separated key=value overrides for online agent (e.g. "num_qs=10,lr=3e-4,rho=0.5").')

config_flags.DEFINE_config_file('agent', 'agents/fql.py', lock_config=False)


def main(_):
    # Set up logger.
    exp_name = get_exp_name(FLAGS.seed)
    setup_wandb(entity=FLAGS.wandb_entity, project=FLAGS.project_name, group=FLAGS.run_group, name=exp_name)

    if not FLAGS.exact_save_dir:
        FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Make environment and datasets.
    config = FLAGS.agent
    if FLAGS.actor_layer_norm is not None:
        config['actor_layer_norm'] = FLAGS.actor_layer_norm
    config['online_bc'] = FLAGS.online_bc
    config['online_distill'] = FLAGS.online_distill
    config['online_cql'] = FLAGS.online_cql
    config['horizon_length'] = FLAGS.horizon_length
    env, eval_env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, frame_stack=FLAGS.frame_stack)
    if FLAGS.video_episodes > 0:
        assert 'singletask' in FLAGS.env_name, 'Rendering is currently only supported for OGBench environments.'
    if FLAGS.online_steps > 0:
        assert 'visual' not in FLAGS.env_name, 'Online fine-tuning is currently not supported for visual environments.'

    # Handle sparse rewards if requested.
    if FLAGS.sparse:
        sparse_rewards = (train_dataset['rewards'] != 0.0) * -1.0
        train_dict = {k: v for k, v in train_dataset.items()}
        train_dict['rewards'] = sparse_rewards
        train_dataset = train_dict
        if val_dataset is not None:
            val_sparse_rewards = (val_dataset['rewards'] != 0.0) * -1.0
            val_dict = {k: v for k, v in val_dataset.items()}
            val_dict['rewards'] = val_sparse_rewards
            val_dataset = val_dict
    elif is_robomimic_env(FLAGS.env_name):
        penalty_rewards = train_dataset['rewards'] - 1.0
        train_dict = {k: v for k, v in train_dataset.items()}
        train_dict['rewards'] = penalty_rewards
        train_dataset = train_dict
        if val_dataset is not None:
            val_penalty_rewards = val_dataset['rewards'] - 1.0
            val_dict = {k: v for k, v in val_dataset.items()}
            val_dict['rewards'] = val_penalty_rewards
            val_dataset = val_dict

    # Conditionally compute Monte Carlo returns for Cal-QL.
    if config.get('agent_name') == 'calql' and config.get('use_calql', False):
        from agents.calql import compute_mc_returns
        mc = compute_mc_returns(train_dataset, discount=config['discount'], env_name=FLAGS.env_name, sparse=FLAGS.sparse)
        train_dict = {k: v for k, v in train_dataset.items()}
        train_dict['mc_returns'] = mc
        train_dataset = train_dict
        if val_dataset is not None:
            val_mc = compute_mc_returns(val_dataset, discount=config['discount'], env_name=FLAGS.env_name, sparse=FLAGS.sparse)
            val_dict = {k: v for k, v in val_dataset.items()}
            val_dict['mc_returns'] = val_mc
            val_dataset = val_dict

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    # Set up datasets.
    train_dataset = Dataset.create(**train_dataset)
    if val_dataset is not None and isinstance(val_dataset, dict):
        val_dataset = Dataset.create(**val_dataset)

    # Set up fixed quantile probe batches for BC diagnostics.
    probe_batch_top20 = None
    probe_batch_bottom20 = None
    if FLAGS.track_bc_diagnostics:
        from agents.calql import compute_mc_returns
        diag_ds = val_dataset if val_dataset is not None else train_dataset
        if diag_ds is not None:
            diag_mc = compute_mc_returns(diag_ds, discount=config.get('discount', 0.99), env_name=FLAGS.env_name, sparse=FLAGS.sparse)
            p20 = np.percentile(diag_mc, 20)
            p80 = np.percentile(diag_mc, 80)
            idx_bottom = np.where(diag_mc <= p20)[0]
            idx_top = np.where(diag_mc >= p80)[0]
            probe_size = min(512, len(idx_bottom), len(idx_top))
            if probe_size > 0:
                rng_probe = np.random.RandomState(FLAGS.seed)
                sel_bottom = rng_probe.choice(idx_bottom, probe_size, replace=False)
                sel_top = rng_probe.choice(idx_top, probe_size, replace=False)
                probe_batch_bottom20 = {
                    'observations': jnp.array(diag_ds['observations'][sel_bottom]),
                    'actions': jnp.array(diag_ds['actions'][sel_bottom]),
                }
                probe_batch_top20 = {
                    'observations': jnp.array(diag_ds['observations'][sel_top]),
                    'actions': jnp.array(diag_ds['actions'][sel_top]),
                }
    if not FLAGS.include_offline_data_online:
        assert not FLAGS.balanced_sampling, 'Cannot use balanced_sampling when include_offline_data_online is False.'
        example_transition = {k: v[0] for k, v in train_dataset.items()}
        replay_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size)
    elif FLAGS.balanced_sampling:
        # Create a separate replay buffer so that we can sample from both the training dataset and the replay buffer.
        example_transition = {k: v[0] for k, v in train_dataset.items()}
        replay_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size)
    else:
        # Use the training dataset as the replay buffer.
        train_dataset = ReplayBuffer.create_from_initial_dataset(
            dict(train_dataset), size=max(FLAGS.buffer_size, train_dataset.size + 1)
        )
        replay_buffer = train_dataset
    # Set p_aug and frame_stack.
    for dataset in [train_dataset, val_dataset, replay_buffer]:
        if dataset is not None:
            dataset.p_aug = FLAGS.p_aug
            dataset.frame_stack = FLAGS.frame_stack
            if config['agent_name'] == 'rebrac':
                dataset.return_next_actions = True

    # Create agent.
    if FLAGS.num_qs is not None:
        config['num_qs'] = FLAGS.num_qs
    if FLAGS.critic_subsample_size is not None:
        config['critic_subsample_size'] = FLAGS.critic_subsample_size

    example_batch = train_dataset.sample(1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    # Restore agent.
    if FLAGS.restore_checkpoint_path is not None:
        assert os.path.exists(FLAGS.restore_checkpoint_path), f'Checkpoint not found at {FLAGS.restore_checkpoint_path}'
        with open(FLAGS.restore_checkpoint_path, 'rb') as f:
            load_dict = pickle.load(f)
        init_leaves = jax.tree_util.tree_leaves(agent.network.params)
        init_norm = float(sum(jnp.sum(jnp.abs(x)) for x in init_leaves))

        agent = flax.serialization.from_state_dict(agent, load_dict['agent'])

        restored_leaves = jax.tree_util.tree_leaves(agent.network.params)
        restored_norm = float(sum(jnp.sum(jnp.abs(x)) for x in restored_leaves))
        ckpt_leaves = jax.tree_util.tree_leaves(load_dict['agent']['network']['params'])
        max_diff = float(max(jnp.max(jnp.abs(r - c)) for r, c in zip(restored_leaves, ckpt_leaves)))

        print(f'*** CHECKPOINT RESTORE VERIFICATION ***')
        print(f'  Checkpoint file: {FLAGS.restore_checkpoint_path}')
        print(f'  Random Init L1 Norm: {init_norm:.6f}')
        print(f'  Restored L1 Norm:    {restored_norm:.6f}')
        print(f'  Max abs difference (in-memory vs checkpoint): {max_diff}')
        assert max_diff == 0.0, f'Restored weights do not match checkpoint! max_diff={max_diff}'
        assert restored_norm != init_norm, f'Weights were not updated by restore!'
        print(f'  [CONFIRMED] Agent weights 100% match checkpoint and overwrote random init!')

        if 'opt_state' in load_dict['agent']['network'] and hasattr(agent.network, 'opt_state'):
            restored_opt = jax.tree_util.tree_leaves(agent.network.opt_state)
            ckpt_opt = jax.tree_util.tree_leaves(load_dict['agent']['network']['opt_state'])
            opt_max_diff = float(max(jnp.max(jnp.abs(r - c)) for r, c in zip(restored_opt, ckpt_opt)))
            assert opt_max_diff == 0.0, f'Restored optimizer state does not match checkpoint! opt_max_diff={opt_max_diff}'
            print(f'  Max abs difference (optimizer state vs checkpoint): {opt_max_diff}')
            print(f'  [CONFIRMED] Optimizer state (Adam moments) 100% matches checkpoint!')

        if hasattr(agent.network, "step"):
            print(f'  [CONFIRMED] Restored agent step: {agent.network.step}')
        print(f'***************************************')
    elif FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()

    step = 0
    done = True
    expl_metrics = dict()
    action_queue = []
    raw_action_dim = env.action_space.shape[-1]
    online_rng = jax.random.PRNGKey(FLAGS.seed)
    for i in tqdm.tqdm(range(1, FLAGS.offline_steps + FLAGS.online_steps + 1), smoothing=0.1, dynamic_ncols=True):
        if i <= FLAGS.offline_steps:
            # Offline RL.
            if config.get('action_chunking', False) and FLAGS.horizon_length > 1:
                batch = train_dataset.sample_sequence(config['batch_size'], sequence_length=FLAGS.horizon_length, discount=config['discount'])
            else:
                batch = train_dataset.sample(config['batch_size'])

            if config['agent_name'] == 'rebrac':
                agent, update_info = agent.update(batch, full_update=(i % config['actor_freq'] == 0), is_online=False)
            elif config['agent_name'] in ['fql', 'ifql', 'calql']:
                agent, update_info = agent.update(batch, is_online=False)
            else:
                agent, update_info = agent.update(batch)
        else:
            # Transition handling at the start of online training
            is_transition_step = (
                (FLAGS.offline_steps > 0 and i == FLAGS.offline_steps + 1)
                or (FLAGS.offline_steps == 0 and i == 1)
            )
            if is_transition_step:
                if FLAGS.offline_steps > 0 and FLAGS.online_agent is not None:
                    if config['agent_name'] in ['iql', 'calql'] and FLAGS.online_agent in ['rlpd', 'sac']:
                        online_agent_cls = agents[FLAGS.online_agent]
                        if FLAGS.online_agent == 'rlpd':
                            from agents.rlpd import get_config as get_target_config
                        else:
                            from agents.sac import get_config as get_target_config
                        target_config = get_target_config()
                        target_config['discount'] = config.get('discount', 0.99)
                        target_config['batch_size'] = config.get('batch_size', 256)
                        target_config['horizon_length'] = FLAGS.horizon_length
                        target_config['actor_hidden_dims'] = config.get('actor_hidden_dims', (512, 512, 512, 512))
                        target_config['value_hidden_dims'] = config.get('value_hidden_dims', (512, 512, 512, 512))
                        if FLAGS.num_qs is not None:
                            target_config['num_qs'] = FLAGS.num_qs
                        elif 'num_qs' in config:
                            target_config['num_qs'] = config['num_qs']
                        if FLAGS.critic_subsample_size is not None:
                            target_config['critic_subsample_size'] = FLAGS.critic_subsample_size
                        elif 'critic_subsample_size' in config:
                            target_config['critic_subsample_size'] = config['critic_subsample_size']
                        if FLAGS.actor_layer_norm is not None:
                            target_config['actor_layer_norm'] = FLAGS.actor_layer_norm
                        else:
                            target_config['actor_layer_norm'] = config.get('actor_layer_norm', False)
                        if 'value_layer_norm' in target_config:
                            target_config['value_layer_norm'] = config.get('layer_norm', True)
                        elif 'layer_norm' in target_config:
                            target_config['layer_norm'] = config.get('layer_norm', True)

                        if FLAGS.online_config:
                            for item in FLAGS.online_config.split(','):
                                item = item.strip()
                                if not item or '=' not in item:
                                    continue
                                k, v = item.split('=', 1)
                                k, v = k.strip(), v.strip()
                                try:
                                    parsed_v = eval(v)
                                except Exception:
                                    parsed_v = v
                                target_config[k] = parsed_v

                        agent = transfer_iql_to_rlpd(
                            iql_agent=agent,
                            seed=FLAGS.seed,
                            ex_observations=example_batch['observations'],
                            ex_actions=example_batch['actions'],
                            rlpd_config=target_config,
                            target_agent_cls=online_agent_cls,
                        )
                        config = target_config

                if hasattr(agent, 'set_online_start'):
                    agent = agent.set_online_start()
                if FLAGS.reset_opt_on_transition and hasattr(agent, 'reset_optimizers'):
                    agent = agent.reset_optimizers()

            # Online fine-tuning.
            online_rng, key = jax.random.split(online_rng)

            if done:
                step = 0
                ob, _ = env.reset()
                action_queue = []

            if len(action_queue) == 0:
                action = agent.sample_actions(observations=ob, temperature=1.0, seed=key)
                action_chunk = np.array(action).reshape(-1, raw_action_dim)
                for act in action_chunk:
                    action_queue.append(act)
            action = action_queue.pop(0)

            next_ob, reward, terminated, truncated, info = env.step(action.copy())
            done = terminated or truncated

            if FLAGS.sparse:
                reward = -1.0 if reward != 0.0 else 0.0
            elif 'antmaze' in FLAGS.env_name and (
                'diverse' in FLAGS.env_name or 'play' in FLAGS.env_name or 'umaze' in FLAGS.env_name
            ):
                # Adjust reward for D4RL antmaze.
                reward = reward - 1.0
            elif is_robomimic_env(FLAGS.env_name):
                # Adjust online (0, 1) reward for robomimic.
                reward = reward - 1.0

            transition = dict(
                observations=ob,
                actions=action,
                rewards=reward,
                terminals=float(done),
                masks=1.0 - terminated,
                next_observations=next_ob,
            )
            if 'mc_returns' in replay_buffer:
                transition['mc_returns'] = 0.0
            replay_buffer.add_transition(transition)
            ob = next_ob

            if done:
                action_queue = []
                expl_metrics = {f'exploration/{k}': np.mean(v) for k, v in flatten(info).items()}

            step += 1

            # Update agent.
            if replay_buffer.size >= FLAGS.online_start_training:
                utd_critic = FLAGS.utd_ratio_critic if FLAGS.utd_ratio_critic is not None else FLAGS.utd_ratio
                if FLAGS.utd_ratio_actor is not None:
                    utd_actor = FLAGS.utd_ratio_actor
                else:
                    utd_actor = 1 if FLAGS.utd_ratio > 1 else FLAGS.utd_ratio

                if utd_critic > 1 or utd_actor > 1:
                    lcm_utd = math.lcm(max(1, utd_critic), max(1, utd_actor))
                    scale = max(1, (config['batch_size'] * utd_critic + lcm_utd - 1) // lcm_utd)
                    total_batch_size = scale * lcm_utd

                    if FLAGS.include_offline_data_online and FLAGS.balanced_sampling:
                        half_batch = total_batch_size // 2
                        if config.get('action_chunking', False) and FLAGS.horizon_length > 1:
                            dataset_batch = train_dataset.sample_sequence(half_batch, sequence_length=FLAGS.horizon_length, discount=config['discount'])
                            replay_batch = replay_buffer.sample_sequence(half_batch, sequence_length=FLAGS.horizon_length, discount=config['discount'])
                        else:
                            dataset_batch = train_dataset.sample(half_batch)
                            replay_batch = replay_buffer.sample(half_batch)
                        batch = {k: np.concatenate([dataset_batch[k], replay_batch[k]], axis=0) for k in dataset_batch}
                    else:
                        if config.get('action_chunking', False) and FLAGS.horizon_length > 1:
                            batch = replay_buffer.sample_sequence(total_batch_size, sequence_length=FLAGS.horizon_length, discount=config['discount'])
                        else:
                            batch = replay_buffer.sample(total_batch_size)

                    curr_utd_critic = 0 if FLAGS.freeze_critic else utd_critic
                    curr_utd_actor = utd_actor
                    if config['agent_name'] == 'rebrac' and (i % config.get('actor_freq', 1) != 0):
                        curr_utd_actor = 0

                    agent, update_info = agent.update_high_utd(
                        batch,
                        utd_ratio_critic=curr_utd_critic,
                        utd_ratio_actor=curr_utd_actor,
                        is_online=True,
                    )
                else:
                    if FLAGS.include_offline_data_online and FLAGS.balanced_sampling:
                        # Half-and-half sampling from the training dataset and the replay buffer.
                        if config.get('action_chunking', False) and FLAGS.horizon_length > 1:
                            dataset_batch = train_dataset.sample_sequence(config['batch_size'] // 2, sequence_length=FLAGS.horizon_length, discount=config['discount'])
                            replay_batch = replay_buffer.sample_sequence(config['batch_size'] // 2, sequence_length=FLAGS.horizon_length, discount=config['discount'])
                        else:
                            dataset_batch = train_dataset.sample(config['batch_size'] // 2)
                            replay_batch = replay_buffer.sample(config['batch_size'] // 2)
                        batch = {k: np.concatenate([dataset_batch[k], replay_batch[k]], axis=0) for k in dataset_batch}
                    else:
                        if config.get('action_chunking', False) and FLAGS.horizon_length > 1:
                            batch = replay_buffer.sample_sequence(config['batch_size'], sequence_length=FLAGS.horizon_length, discount=config['discount'])
                        else:
                            batch = replay_buffer.sample(config['batch_size'])

                    if config['agent_name'] == 'rebrac':
                        agent, update_info = agent.update(batch, full_update=(i % config['actor_freq'] == 0), is_online=True)
                    elif config['agent_name'] in ['fql', 'ifql', 'calql']:
                        agent, update_info = agent.update(batch, is_online=True, update_critic=(not FLAGS.freeze_critic))
                    else:
                        agent, update_info = agent.update(batch)
            else:
                update_info = {}

        # Determine dynamic logging frequency for transition window.
        in_transition = (
            FLAGS.offline_steps > 0
            and FLAGS.offline_steps < i <= FLAGS.offline_steps + FLAGS.transition_window_steps
        )
        current_log_interval = FLAGS.transition_log_interval if in_transition else FLAGS.log_interval
        should_log = (i % current_log_interval == 0) or (i == FLAGS.offline_steps + 1)

        # Log metrics.
        if should_log:
            if FLAGS.track_gns and hasattr(agent, 'compute_gns') and 'batch' in locals():
                gns_info = agent.compute_gns(batch)
                update_info.update(gns_info)
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            if val_dataset is not None:
                if config.get('action_chunking', False) and FLAGS.horizon_length > 1:
                    val_batch = val_dataset.sample_sequence(config['batch_size'], sequence_length=FLAGS.horizon_length, discount=config['discount'])
                else:
                    val_batch = val_dataset.sample(config['batch_size'])
                _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            train_metrics['time/epoch_time'] = (time.time() - last_time) / current_log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics.update(expl_metrics)
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        current_eval_interval = (
            FLAGS.transition_eval_interval
            if (in_transition and FLAGS.transition_eval_interval > 0)
            else FLAGS.eval_interval
        )
        should_eval = (
            current_eval_interval != 0
            and (i == 1 or i % current_eval_interval == 0 or i == FLAGS.offline_steps + 1)
        )
        if should_eval:
            renders = []
            eval_metrics = {}

            if FLAGS.track_hessian and hasattr(agent, 'compute_hessian_traces'):
                target_ds = train_dataset if (train_dataset is not None and hasattr(train_dataset, 'sample')) else replay_buffer
                if config.get('action_chunking', False) and FLAGS.horizon_length > 1:
                    eval_batch = target_ds.sample_sequence(config['batch_size'], sequence_length=FLAGS.horizon_length, discount=config['discount'])
                else:
                    eval_batch = target_ds.sample(config['batch_size'])
                online_rng, eval_hessian_key = jax.random.split(online_rng)
                hessian_info = agent.compute_hessian_traces(eval_batch, eval_hessian_key)
                eval_metrics.update(hessian_info)

            eval_info, trajs, cur_renders = evaluate(
                agent=agent,
                env=eval_env,
                config=config,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
            )
            renders.extend(cur_renders)
            for k, v in eval_info.items():
                eval_metrics[f'evaluation/{k}'] = v

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders)
                eval_metrics['video'] = video

            if FLAGS.track_bc_diagnostics:
                if probe_batch_top20 is not None and probe_batch_bottom20 is not None:
                    if hasattr(agent, 'evaluate_critic_gap'):
                        eval_metrics['evaluation/critic_quantile_gap'] = agent.evaluate_critic_gap(
                            probe_batch_top20['observations'],
                            probe_batch_top20['actions'],
                            probe_batch_bottom20['observations'],
                            probe_batch_bottom20['actions'],
                        )
                    elif hasattr(agent, 'network') and hasattr(agent.network, 'select'):
                        q_top = agent.network.select('critic')(probe_batch_top20['observations'], actions=probe_batch_top20['actions']).min(axis=0)
                        q_bottom = agent.network.select('critic')(probe_batch_bottom20['observations'], actions=probe_batch_bottom20['actions']).min(axis=0)
                        eval_metrics['evaluation/critic_quantile_gap'] = jnp.mean(q_top) - jnp.mean(q_bottom)

                target_ds = train_dataset if (train_dataset is not None and hasattr(train_dataset, 'sample')) else None
                if target_ds is not None:
                    offline_eval_batch = target_ds.sample(config['batch_size'])
                    online_rng, eval_flow_offline_key = jax.random.split(online_rng)
                    if hasattr(agent, 'compute_flow_loss'):
                        loss_offline = agent.compute_flow_loss(offline_eval_batch, rng=eval_flow_offline_key)
                    elif hasattr(agent, 'actor_loss'):
                        loss_offline, _ = agent.actor_loss(offline_eval_batch, grad_params=None, rng=eval_flow_offline_key)
                    else:
                        loss_offline = None
                    if loss_offline is not None:
                        eval_metrics['evaluation/flow_loss_offline'] = loss_offline

                    # Online-specific diagnostics when in online phase and replay_buffer has collected transitions
                    if replay_buffer is not None and hasattr(replay_buffer, 'size') and replay_buffer.size >= config['batch_size']:
                        online_eval_batch = replay_buffer.sample(config['batch_size'])
                        online_rng, eval_flow_online_key, eval_cand_key = jax.random.split(online_rng, 3)
                        if hasattr(agent, 'compute_flow_loss'):
                            loss_online = agent.compute_flow_loss(online_eval_batch, rng=eval_flow_online_key)
                        elif hasattr(agent, 'actor_loss'):
                            loss_online, _ = agent.actor_loss(online_eval_batch, grad_params=None, rng=eval_flow_online_key)
                        else:
                            loss_online = None
                        if loss_online is not None:
                            eval_metrics['evaluation/flow_loss_online'] = loss_online

                        # State k-NN distance between online and offline observation batches
                        diff_s = np.expand_dims(np.array(online_eval_batch['observations']), 1) - np.expand_dims(np.array(offline_eval_batch['observations']), 0)
                        dist_s = np.linalg.norm(diff_s, axis=-1)
                        eval_metrics['evaluation/state_knn_distance'] = float(np.mean(np.min(dist_s, axis=1)))

                        # Candidate menu diagnostics
                        if hasattr(agent, 'compute_candidate_diagnostics'):
                            cand_diag = agent.compute_candidate_diagnostics(online_eval_batch['observations'], seed=eval_cand_key)
                            eval_metrics.update(cand_diag)

            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

        # Save agent (milestones: transition point, warmup end, final step, or periodic).
        is_transition_point = (i == FLAGS.offline_steps and FLAGS.offline_steps > 0)
        is_warmup_end = (
            FLAGS.online_start_training > 0
            and i == FLAGS.offline_steps + FLAGS.online_start_training
        )
        is_final_step = (i == FLAGS.offline_steps + FLAGS.online_steps)
        is_periodic = (FLAGS.save_interval > 0 and i % FLAGS.save_interval == 0)

        if is_transition_point or is_warmup_end or is_final_step or is_periodic:
            save_agent(agent, FLAGS.save_dir, i, upload_to_wandb=FLAGS.save_to_wandb)

    train_logger.close()
    eval_logger.close()


if __name__ == '__main__':
    app.run(main)
