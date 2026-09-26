import glob, tqdm, wandb, os, json, random, time, jax
import jax.numpy as jnp
from absl import app, flags
from ml_collections import config_flags
from log_utils import setup_wandb, get_exp_name, get_flag_dict, CsvLogger

from envs.env_utils import make_env_and_datasets
from envs.ogbench_utils import make_ogbench_env_and_datasets


def is_robomimic_env(env_name):
    if "low_dim" not in env_name:
        return False
    parts = env_name.split("-")
    if len(parts) != 3:
        return False
    task, dataset_type, hdf5_type = parts
    return task in ("lift", "can", "square", "transport", "tool_hang") and dataset_type in ("mh", "ph")


from utils.flax_utils import save_agent, restore_agent_with_file
from utils.datasets import Dataset, ReplayBuffer

from evaluation import evaluate
from agents import agents
import numpy as np

if 'CUDA_VISIBLE_DEVICES' in os.environ:
    os.environ['EGL_DEVICE_ID'] = os.environ['CUDA_VISIBLE_DEVICES']
    os.environ['MUJOCO_EGL_DEVICE_ID'] = os.environ['CUDA_VISIBLE_DEVICES']

FLAGS = flags.FLAGS

flags.DEFINE_string('wandb_entity', 'specify-this', 'Wandb entity name.')
flags.DEFINE_string('project_name', 'private-fql', 'Project name.')
flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-triple-play-singletask-task2-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', os.path.join(os.environ['SLURM_TMPDIR'], 'exp') if 'SLURM_TMPDIR' in os.environ else 'exp/', 'Save directory.')
flags.DEFINE_bool('exact_save_dir', False, 'If True, save_dir is used directly without appending project, group, env, or exp_name.')
flags.DEFINE_string('restore_checkpoint_path', None, 'Direct path to a .pkl checkpoint file to restore.')

flags.DEFINE_integer('offline_steps', 1000000, 'Number of online steps.')
flags.DEFINE_integer('online_steps', 1000000, 'Number of online steps.')
flags.DEFINE_integer('buffer_size', 2000000, 'Replay buffer size.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 100000, 'Save interval.')
flags.DEFINE_bool('save_to_wandb', True, 'Whether to upload saved checkpoints to WandB.')
flags.DEFINE_integer('start_training', 5000, 'when does training start')

flags.DEFINE_integer('utd_ratio', 1, "update to data ratio")

flags.DEFINE_float('discount', 0.99, 'discount factor')

flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_integer('video_episodes', 0, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')

config_flags.DEFINE_config_file('agent', 'agents/acfql.py', lock_config=False)

flags.DEFINE_float('dataset_proportion', 1.0, "Proportion of the dataset to use")
flags.DEFINE_integer('dataset_replace_interval', 1000, 'Dataset replace interval, used for large datasets because of memory constraints')
flags.DEFINE_string('ogbench_dataset_dir', None, 'OGBench dataset directory')

flags.DEFINE_integer('horizon_length', 5, 'action chunking length.')
flags.DEFINE_bool('sparse', False, "make the task sparse reward")

flags.DEFINE_bool('save_all_online_states', False, "save all trajectories to npy")
flags.DEFINE_bool('include_offline_data_online', True, 'Whether to include offline data in the replay buffer during online fine-tuning.')
flags.DEFINE_bool('online_bc', True, 'Whether to train the BC flow matching component during online fine-tuning.')
flags.DEFINE_bool('track_bc_diagnostics', True, 'Whether to track online BC diagnostic suite.')

class LoggingHelper:
    def __init__(self, csv_loggers, wandb_logger):
        self.csv_loggers = csv_loggers
        self.wandb_logger = wandb_logger
        self.first_time = time.time()
        self.last_time = time.time()

    def log(self, data, prefix, step):
        if prefix in self.csv_loggers:
            self.csv_loggers[prefix].log(data, step=step)
        self.wandb_logger.log({f'{prefix}/{k}': v for k, v in data.items()}, step=step)


def compute_mc_returns(dataset, discount=0.99, env_name='', sparse=False):
    """Compute Monte Carlo return-to-go for quantile probe batches."""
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


def evaluate_diagnostics(
    agent,
    eval_info,
    train_dataset,
    replay_buffer,
    probe_batch_top20,
    probe_batch_bottom20,
    config,
    online_rng,
    discount,
):
    """Compute and append the online BC diagnostic metrics into eval_info."""
    if not FLAGS.track_bc_diagnostics:
        return online_rng

    # 1. Critic quantile gap on fixed probe batches
    if probe_batch_top20 is not None and probe_batch_bottom20 is not None:
        if hasattr(agent, 'evaluate_critic_gap'):
            eval_info['critic_quantile_gap'] = float(agent.evaluate_critic_gap(
                probe_batch_top20['observations'],
                probe_batch_top20['actions'],
                probe_batch_bottom20['observations'],
                probe_batch_bottom20['actions'],
            ))
        elif hasattr(agent, 'network') and hasattr(agent.network, 'select'):
            q_top = agent.network.select('critic')(probe_batch_top20['observations'], actions=probe_batch_top20['actions']).min(axis=0)
            q_bottom = agent.network.select('critic')(probe_batch_bottom20['observations'], actions=probe_batch_bottom20['actions']).min(axis=0)
            eval_info['critic_quantile_gap'] = float(jnp.mean(q_top) - jnp.mean(q_bottom))

    # 2. Flow loss on offline dataset
    target_ds = train_dataset if (train_dataset is not None and hasattr(train_dataset, 'sample_sequence')) else None
    if target_ds is not None:
        offline_eval_batch = target_ds.sample_sequence(
            config['batch_size'], sequence_length=FLAGS.horizon_length, discount=discount
        )
        online_rng, eval_flow_offline_key = jax.random.split(online_rng)
        if hasattr(agent, 'compute_flow_loss'):
            loss_offline = agent.compute_flow_loss(offline_eval_batch, rng=eval_flow_offline_key)
            eval_info['flow_loss_offline'] = float(loss_offline)
        elif hasattr(agent, 'actor_loss'):
            loss_offline, offline_loss_info = agent.actor_loss(
                offline_eval_batch, grad_params=None, rng=eval_flow_offline_key, is_online=False
            )
            eval_info['flow_loss_offline'] = float(offline_loss_info.get('bc_flow_loss', offline_loss_info.get('flow_loss', loss_offline)))

        # 3. Online-specific diagnostics (flow loss online, state kNN, candidate menu)
        min_buffer_size = max(config['batch_size'], FLAGS.horizon_length + 1)
        if replay_buffer is not None and hasattr(replay_buffer, 'size') and replay_buffer.size >= min_buffer_size:
            online_eval_batch = replay_buffer.sample_sequence(
                config['batch_size'], sequence_length=FLAGS.horizon_length, discount=discount
            )
            online_rng, eval_flow_online_key, eval_cand_key = jax.random.split(online_rng, 3)
            if hasattr(agent, 'compute_flow_loss'):
                loss_online = agent.compute_flow_loss(online_eval_batch, rng=eval_flow_online_key)
                eval_info['flow_loss_online'] = float(loss_online)
            elif hasattr(agent, 'actor_loss'):
                loss_online, online_loss_info = agent.actor_loss(
                    online_eval_batch, grad_params=None, rng=eval_flow_online_key, is_online=False
                )
                eval_info['flow_loss_online'] = float(online_loss_info.get('bc_flow_loss', online_loss_info.get('flow_loss', loss_online)))

            # State k-NN distance between online and offline observation batches
            obs_online = np.array(online_eval_batch['observations'])
            obs_offline = np.array(offline_eval_batch['observations'])
            if obs_online.ndim > 2:
                obs_online = obs_online.reshape(obs_online.shape[0], -1)
            if obs_offline.ndim > 2:
                obs_offline = obs_offline.reshape(obs_offline.shape[0], -1)
            diff_s = np.expand_dims(obs_online, 1) - np.expand_dims(obs_offline, 0)
            dist_s = np.linalg.norm(diff_s, axis=-1)
            eval_info['state_knn_distance'] = float(np.mean(np.min(dist_s, axis=1)))

            # Candidate menu diagnostics on online observations
            if hasattr(agent, 'compute_candidate_diagnostics'):
                cand_diag = agent.compute_candidate_diagnostics(online_eval_batch['observations'], seed=eval_cand_key)
                for k, v in cand_diag.items():
                    clean_k = k.replace('evaluation/', '')
                    eval_info[clean_k] = float(v)
        elif hasattr(agent, 'compute_candidate_diagnostics'):
            # Fallback to offline observations before replay buffer is sufficiently populated
            online_rng, eval_cand_key = jax.random.split(online_rng)
            cand_diag = agent.compute_candidate_diagnostics(offline_eval_batch['observations'], seed=eval_cand_key)
            for k, v in cand_diag.items():
                clean_k = k.replace('evaluation/', '')
                eval_info[clean_k] = float(v)

    return online_rng


def main(_):
    exp_name = get_exp_name(FLAGS.seed)
    run = setup_wandb(entity=FLAGS.wandb_entity, project=FLAGS.project_name, group=FLAGS.run_group, name=exp_name)
    
    if not FLAGS.exact_save_dir:
        FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, FLAGS.env_name, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()

    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    config = FLAGS.agent
    config['online_bc'] = FLAGS.online_bc
    
    # data loading
    if FLAGS.ogbench_dataset_dir is not None:
        # custom ogbench dataset
        assert FLAGS.dataset_replace_interval != 0
        assert FLAGS.dataset_proportion == 1.0
        dataset_idx = 0
        dataset_paths = [
            file for file in sorted(glob.glob(f"{FLAGS.ogbench_dataset_dir}/*.npz")) if '-val.npz' not in file
        ]
        env, eval_env, train_dataset, val_dataset = make_ogbench_env_and_datasets(
            FLAGS.env_name,
            dataset_path=dataset_paths[dataset_idx],
            compact_dataset=False,
        )
    else:
        env, eval_env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name)

    # house keeping
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    online_rng, rng = jax.random.split(jax.random.PRNGKey(FLAGS.seed), 2)
    log_step = 0
    
    discount = FLAGS.discount
    config["horizon_length"] = FLAGS.horizon_length

    # handle dataset
    def process_train_dataset(ds):
        """
        Process the train dataset to 
            - handle dataset proportion
            - handle sparse reward
            - convert to action chunked dataset
        """

        ds = Dataset.create(**ds)
        if FLAGS.dataset_proportion < 1.0:
            new_size = int(len(ds['masks']) * FLAGS.dataset_proportion)
            ds = Dataset.create(
                **{k: v[:new_size] for k, v in ds.items()}
            )
        
        if is_robomimic_env(FLAGS.env_name):
            penalty_rewards = ds["rewards"] - 1.0
            ds_dict = {k: v for k, v in ds.items()}
            ds_dict["rewards"] = penalty_rewards
            ds = Dataset.create(**ds_dict)
        
        if FLAGS.sparse:
            # Create a new dataset with modified rewards instead of trying to modify the frozen one
            sparse_rewards = (ds["rewards"] != 0.0) * -1.0
            ds_dict = {k: v for k, v in ds.items()}
            ds_dict["rewards"] = sparse_rewards
            ds = Dataset.create(**ds_dict)

        return ds
    
    train_dataset = process_train_dataset(train_dataset)
    example_batch = train_dataset.sample(())

    # Set up fixed quantile probe batches for BC diagnostics.
    probe_batch_top20 = None
    probe_batch_bottom20 = None
    if FLAGS.track_bc_diagnostics:
        diag_ds = train_dataset
        if diag_ds is not None:
            diag_mc = compute_mc_returns(diag_ds, discount=discount, env_name=FLAGS.env_name, sparse=FLAGS.sparse)
            p20 = np.percentile(diag_mc, 20)
            p80 = np.percentile(diag_mc, 80)
            H = FLAGS.horizon_length if config.get('action_chunking', True) else 1
            idx_bottom = np.where(diag_mc <= p20)[0]
            idx_top = np.where(diag_mc >= p80)[0]
            idx_bottom = idx_bottom[idx_bottom <= len(diag_ds['observations']) - H]
            idx_top = idx_top[idx_top <= len(diag_ds['observations']) - H]
            probe_size = min(512, len(idx_bottom), len(idx_top))
            if probe_size > 0:
                rng_probe = np.random.RandomState(FLAGS.seed)
                sel_bottom = rng_probe.choice(idx_bottom, probe_size, replace=False)
                sel_top = rng_probe.choice(idx_top, probe_size, replace=False)
                if H > 1:
                    actions_bottom = np.stack([diag_ds['actions'][idx : idx + H].reshape(-1) for idx in sel_bottom])
                    actions_top = np.stack([diag_ds['actions'][idx : idx + H].reshape(-1) for idx in sel_top])
                else:
                    actions_bottom = diag_ds['actions'][sel_bottom]
                    actions_top = diag_ds['actions'][sel_top]
                probe_batch_bottom20 = {
                    'observations': jnp.array(diag_ds['observations'][sel_bottom]),
                    'actions': jnp.array(actions_bottom),
                }
                probe_batch_top20 = {
                    'observations': jnp.array(diag_ds['observations'][sel_top]),
                    'actions': jnp.array(actions_top),
                }

    replay_buffer = None
    
    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    if FLAGS.restore_checkpoint_path is not None:
        agent = restore_agent_with_file(agent, FLAGS.restore_checkpoint_path)

    # Setup logging.
    prefixes = ["eval", "env"]
    if FLAGS.offline_steps > 0:
        prefixes.append("offline_agent")
    if FLAGS.online_steps > 0:
        prefixes.append("online_agent")

    logger = LoggingHelper(
        csv_loggers={prefix: CsvLogger(os.path.join(FLAGS.save_dir, f"{prefix}.csv")) 
                    for prefix in prefixes},
        wandb_logger=wandb,
    )

    offline_init_time = time.time()
    # Offline RL
    for i in tqdm.tqdm(range(1, FLAGS.offline_steps + 1)):
        log_step += 1

        if FLAGS.ogbench_dataset_dir is not None and FLAGS.dataset_replace_interval != 0 and i % FLAGS.dataset_replace_interval == 0:
            dataset_idx = (dataset_idx + 1) % len(dataset_paths)
            print(f"Using new dataset: {dataset_paths[dataset_idx]}", flush=True)
            train_dataset, val_dataset = make_ogbench_env_and_datasets(
                FLAGS.env_name,
                dataset_path=dataset_paths[dataset_idx],
                compact_dataset=False,
                dataset_only=True,
                cur_env=env,
            )
            train_dataset = process_train_dataset(train_dataset)

        batch = train_dataset.sample_sequence(config['batch_size'], sequence_length=FLAGS.horizon_length, discount=discount)

        agent, offline_info = agent.update(batch)

        if i % FLAGS.log_interval == 0:
            logger.log(offline_info, "offline_agent", step=log_step)
        
        # saving
        is_transition_point = (i == FLAGS.offline_steps and FLAGS.offline_steps > 0)
        is_periodic = (FLAGS.save_interval > 0 and i % FLAGS.save_interval == 0)
        if is_transition_point or is_periodic:
            save_agent(agent, FLAGS.save_dir, log_step, upload_to_wandb=FLAGS.save_to_wandb)

        # eval
        if i == FLAGS.offline_steps - 1 or i == FLAGS.offline_steps or \
            (FLAGS.eval_interval != 0 and (i == 1 or i % FLAGS.eval_interval == 0)):
            # during eval, the action chunk is executed fully
            eval_info, _, _ = evaluate(
                agent=agent,
                env=eval_env,
                action_dim=example_batch["actions"].shape[-1],
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
            )
            online_rng = evaluate_diagnostics(
                agent=agent,
                eval_info=eval_info,
                train_dataset=train_dataset,
                replay_buffer=replay_buffer,
                probe_batch_top20=probe_batch_top20,
                probe_batch_bottom20=probe_batch_bottom20,
                config=config,
                online_rng=online_rng,
                discount=discount,
            )
            logger.log(eval_info, "evaluation", step=log_step)
            logger.log(eval_info, "eval", step=log_step)

    # transition from offline to online
    if FLAGS.include_offline_data_online:
        replay_buffer = ReplayBuffer.create_from_initial_dataset(
            dict(train_dataset), size=max(FLAGS.buffer_size, train_dataset.size + 1)
        )
        print(f"\n[VERIFY BUFFER] >>> include_offline_data_online = True | ReplayBuffer created from train_dataset | Initial size = {replay_buffer.size}")
    else:
        replay_buffer = ReplayBuffer.create(
            example_batch, size=FLAGS.buffer_size
        )
        print(f"\n[VERIFY BUFFER] >>> include_offline_data_online = False | Fresh empty ReplayBuffer created | Initial size = {replay_buffer.size}")

        
    ob, _ = env.reset()
    
    action_queue = []
    action_dim = example_batch["actions"].shape[-1]

    # Online RL
    update_info = {}

    from collections import defaultdict
    data = defaultdict(list)
    online_init_time = time.time()
    for i in tqdm.tqdm(range(1, FLAGS.online_steps + 1)):
        log_step += 1
        online_rng, key = jax.random.split(online_rng)
        
        # during online rl, the action chunk is executed fully
        if len(action_queue) == 0:
            action = agent.sample_actions(observations=ob, rng=key)

            action_chunk = np.array(action).reshape(-1, action_dim)
            for action in action_chunk:
                action_queue.append(action)
        action = action_queue.pop(0)
        
        next_ob, int_reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        if FLAGS.save_all_online_states:
            state = env.get_state()
            data["steps"].append(i)
            data["obs"].append(np.copy(next_ob))
            data["qpos"].append(np.copy(state["qpos"]))
            data["qvel"].append(np.copy(state["qvel"]))
            if "button_states" in state:
                data["button_states"].append(np.copy(state["button_states"]))
        
        # logging useful metrics from info dict
        env_info = {}
        for key, value in info.items():
            if key.startswith("distance"):
                env_info[key] = value
        # always log this at every step
        logger.log(env_info, "env", step=log_step)

        if 'antmaze' in FLAGS.env_name and (
            'diverse' in FLAGS.env_name or 'play' in FLAGS.env_name or 'umaze' in FLAGS.env_name
        ):
            # Adjust reward for D4RL antmaze.
            int_reward = int_reward - 1.0
        elif is_robomimic_env(FLAGS.env_name):
            # Adjust online (0, 1) reward for robomimic
            int_reward = int_reward - 1.0

        if FLAGS.sparse:
            assert int_reward <= 0.0
            int_reward = (int_reward != 0.0) * -1.0

        transition = dict(
            observations=ob,
            actions=action,
            rewards=int_reward,
            terminals=float(done),
            masks=1.0 - terminated,
            next_observations=next_ob,
        )
        replay_buffer.add_transition(transition)
        
        # done
        if done:
            ob, _ = env.reset()
            action_queue = []  # reset the action queue
        else:
            ob = next_ob

        if i >= FLAGS.start_training and replay_buffer.size >= FLAGS.horizon_length:
            batch = replay_buffer.sample_sequence(config['batch_size'] * FLAGS.utd_ratio, 
                        sequence_length=FLAGS.horizon_length, discount=discount)
            batch = jax.tree.map(lambda x: x.reshape((
                FLAGS.utd_ratio, config["batch_size"]) + x.shape[1:]), batch)

            agent, update_info["online_agent"] = agent.batch_update(batch, is_online=True)
            if i < FLAGS.start_training + 3:
                bc_loss_val = float(update_info["online_agent"].get("actor/bc_flow_loss", 0.0))
                actor_loss_val = float(update_info["online_agent"].get("actor/actor_loss", 0.0))
                critic_loss_val = float(update_info["online_agent"].get("critic/critic_loss", 0.0))
                print(f"[VERIFY STEP {i}] online_bc={config.get('online_bc', True)} | actor/bc_flow_loss={bc_loss_val:.6f} | actor/actor_loss={actor_loss_val:.6f} | critic/critic_loss={critic_loss_val:.6f}")


            
        if i % FLAGS.log_interval == 0:
            for key, info in update_info.items():
                logger.log(info, key, step=log_step)
            update_info = {}

        if i == FLAGS.online_steps - 1 or i == FLAGS.online_steps or \
            (FLAGS.eval_interval != 0 and (i == 1 or i % FLAGS.eval_interval == 0)):
            eval_info, _, _ = evaluate(
                agent=agent,
                env=eval_env,
                action_dim=action_dim,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
            )
            online_rng = evaluate_diagnostics(
                agent=agent,
                eval_info=eval_info,
                train_dataset=train_dataset,
                replay_buffer=replay_buffer,
                probe_batch_top20=probe_batch_top20,
                probe_batch_bottom20=probe_batch_bottom20,
                config=config,
                online_rng=online_rng,
                discount=discount,
            )
            logger.log(eval_info, "evaluation", step=log_step)
            logger.log(eval_info, "eval", step=log_step)

        # saving
        is_warmup_end = (FLAGS.start_training > 0 and i == FLAGS.start_training)
        is_final_step = (i == FLAGS.online_steps)
        is_periodic = (FLAGS.save_interval > 0 and i % FLAGS.save_interval == 0)
        if is_warmup_end or is_final_step or is_periodic:
            save_agent(agent, FLAGS.save_dir, log_step, upload_to_wandb=FLAGS.save_to_wandb)

    end_time = time.time()

    for key, csv_logger in logger.csv_loggers.items():
        csv_logger.close()

    if FLAGS.save_all_online_states:
        c_data = {"steps": np.array(data["steps"]),
                 "qpos": np.stack(data["qpos"], axis=0), 
                 "qvel": np.stack(data["qvel"], axis=0), 
                 "obs": np.stack(data["obs"], axis=0), 
                 "offline_time": online_init_time - offline_init_time,
                 "online_time": end_time - online_init_time,
        }
        if len(data["button_states"]) != 0:
            c_data["button_states"] = np.stack(data["button_states"], axis=0)
        np.savez(os.path.join(FLAGS.save_dir, "data.npz"), **c_data)

    with open(os.path.join(FLAGS.save_dir, 'token.tk'), 'w') as f:
        f.write(str(run.url or 'offline'))

if __name__ == '__main__':
    app.run(main)
