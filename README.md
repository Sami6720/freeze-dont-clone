# Offline-to-Online Reinforcement Learning: Benchmark & Ablation Suite

Official implementation for [*Freeze, Don't Clone: Fine-Tuning with Expressive Policies Without Retaining Offline Data*](https://arxiv.org/abs/2610.36247), featuring offline-to-online reinforcement learning experiments on OGBench.

> [!NOTE]
> Example commands below are provided specifically for the **Cube Double** domain (`cube-double-play-singletask-task2-v0`). The same ablation setups can be applied to other benchmark domains and tasks by adjusting `--env_name` and the corresponding domain hyperparameters.

Below are the **9 example benchmark commands**:
- **IFQL** (Implicit Flow Q-Learning)
- **FQL** (Flow Q-Learning)
- **QC** (Q-Chunking)

For each algorithm, we present the three key offline-to-online interaction setups:
1. **BC ON (retention)**: Full baseline retaining the offline buffer during online interaction with behavior cloning regularization enabled (`--include_offline_data_online=True --online_bc=True`).
2. **BC OFF (no retention)**: Discards the offline buffer and disables behavior cloning regularization (`--include_offline_data_online=False --online_bc=False`).
3. **BC ON (no retention)**: Discards the offline buffer but retains behavior cloning regularization (`--include_offline_data_online=False --online_bc=True`).

---

## Installation & Environment Setup

### 1. Requirements
- Python 3.9+
- CUDA-enabled GPU & MuJoCo dependencies
- JAX with GPU support

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

> [!TIP]
> If running on a headless GPU server or cluster node, set the MuJoCo rendering backend and offline logging:
> ```bash
> export MUJOCO_GL=egl
> export WANDB_MODE=offline
> ```

---

## Benchmark Commands on Cube Double

All runs execute 1,000,000 offline steps followed by 1,000,000 online fine-tuning steps (seed 0).

> [!TIP]
> To fine-tune directly from a pre-trained offline checkpoint rather than running end-to-end, append `--restore_checkpoint_path=/path/to/params_1000000.pkl --offline_steps=0`.

---

### 1. Implicit Flow Q-Learning (IFQL)

#### BC ON (retention)
```bash
python main.py --agent=agents/ifql.py --agent.discount=0.99 --agent.num_samples=32 --env_name=cube-double-play-singletask-task2-v0 --offline_steps=1000000 --online_steps=1000000 --include_offline_data_online=True --online_bc=True --seed=0
```

#### BC OFF (no retention)
```bash
python main.py --agent=agents/ifql.py --agent.discount=0.99 --agent.num_samples=32 --env_name=cube-double-play-singletask-task2-v0 --offline_steps=1000000 --online_steps=1000000 --include_offline_data_online=False --online_bc=False --seed=0
```

#### BC ON (no retention)
```bash
python main.py --agent=agents/ifql.py --agent.discount=0.99 --agent.num_samples=32 --env_name=cube-double-play-singletask-task2-v0 --offline_steps=1000000 --online_steps=1000000 --include_offline_data_online=False --online_bc=True --seed=0
```

---

### 2. Flow Q-Learning (FQL)

#### BC ON (retention)
```bash
python main.py --agent=agents/fql.py --agent.discount=0.99 --agent.alpha=300 --env_name=cube-double-play-singletask-task2-v0 --offline_steps=1000000 --online_steps=1000000 --include_offline_data_online=True --online_bc=True --seed=0
```

#### BC OFF (no retention)
```bash
python main.py --agent=agents/fql.py --agent.discount=0.99 --agent.alpha=300 --env_name=cube-double-play-singletask-task2-v0 --offline_steps=1000000 --online_steps=1000000 --include_offline_data_online=False --online_bc=False --seed=0
```

#### BC ON (no retention)
```bash
python main.py --agent=agents/fql.py --agent.discount=0.99 --agent.alpha=300 --env_name=cube-double-play-singletask-task2-v0 --offline_steps=1000000 --online_steps=1000000 --include_offline_data_online=False --online_bc=True --seed=0
```

---

### 3. Q-Chunking (QC)

#### BC ON (retention)
```bash
cd qc && python main.py --env_name=cube-double-play-singletask-task2-v0 --offline_steps=1000000 --online_steps=1000000 --discount=0.99 --horizon_length=5 --agent.actor_type=best-of-n --agent.actor_num_samples=32 --include_offline_data_online=True --online_bc=True --seed=0
```

#### BC OFF (no retention)
```bash
cd qc && python main.py --env_name=cube-double-play-singletask-task2-v0 --offline_steps=1000000 --online_steps=1000000 --discount=0.99 --horizon_length=5 --agent.actor_type=best-of-n --agent.actor_num_samples=32 --include_offline_data_online=False --online_bc=False --seed=0
```

#### BC ON (no retention)
```bash
cd qc && python main.py --env_name=cube-double-play-singletask-task2-v0 --offline_steps=1000000 --online_steps=1000000 --discount=0.99 --horizon_length=5 --agent.actor_type=best-of-n --agent.actor_num_samples=32 --include_offline_data_online=False --online_bc=True --seed=0
```

---

## Repository Structure

```
├── agents/             # Implementations of IFQL, FQL, ReBRAC, and baseline agents
├── envs/               # Environment wrappers and OGBench interface utilities
├── qc/                 # Q-Chunking (QC) implementation and entry point (qc/main.py)
├── utils/              # Dataset loading, Flax network definitions, and evaluation helpers
├── main.py             # Main entry point for IFQL and FQL training
├── download_dataset.py # Helper script for downloading OGBench datasets
└── requirements.txt    # Project dependencies
```

---

## Acknowledgments

This codebase was adapted from the official implementations of [Flow Q-Learning (FQL)](https://github.com/seohongpark/fql) and [Q-Chunking (QC)](https://github.com/colinqiyangli/qc).
