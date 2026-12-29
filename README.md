<div align="center">

<h1>PPO Deep Dive</h1>

<p><strong>From-Scratch Proximal Policy Optimization in PyTorch — CartPole &amp; LunarLander</strong></p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#visual-results">Visual Results</a> ·
  <a href="#notes">Notes</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="#repository-structure">Repository Structure</a> ·
  <a href="#future-roadmap">Roadmap</a>
</p>

<p>
  <img alt="Python 3.10-3.12" src="https://img.shields.io/badge/Python-3.10--3.12-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="uv" src="https://img.shields.io/badge/uv-managed-261230?style=flat-square">
  <img alt="PyTorch 2.5" src="https://img.shields.io/badge/PyTorch-2.5-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="Gymnasium 1.4" src="https://img.shields.io/badge/Gymnasium-1.4-0B6E4F?style=flat-square">
  <img alt="Environments" src="https://img.shields.io/badge/Environments-CartPole--v1%20%7C%20LunarLander--v3-D55E00?style=flat-square">
  <img alt="Algorithm" src="https://img.shields.io/badge/Algorithm-PPO--clip%20%2B%20GAE-AA4499?style=flat-square">
  <img alt="MIT License" src="https://img.shields.io/badge/License-MIT-green?style=flat-square">
</p>

</div>

## Overview

This repository contains from-scratch implementations of **Proximal Policy Optimization (PPO)**, written to make every part of the algorithm readable and reproducible. It currently includes a single-file PPO implementation on **CartPole-v1**—with rollout collection, generalized advantage estimation (GAE), the PPO-clip objective, value learning, evaluation utilities, and multi-seed ablation scripts—and a modular, vectorized PPO implementation on **LunarLander-v3** built on top of reusable `ppo/core/` components.

The code is intentionally small and dependency-light. It does not rely on an RL framework: PyTorch handles the networks and optimization, while Gymnasium provides the environment and its API semantics. The accompanying Chinese notes connect the equations to the implementation and to observed Agent behavior.

**Why this repository**

- **From scratch, no RL framework.** PPO-clip, GAE, rollout buffers, advantage normalization, evaluation and checkpointing are implemented directly in PyTorch.
- **Progressive codebase.** Start with the single-file CartPole implementation to read the whole algorithm end-to-end, then move to the modular and vectorized LunarLander implementation.
- **Reproducible evidence.** Every main claim is backed by 3-seed experiments, controlled ablations, learning curves, behavior statistics and rendered rollouts.

> **Scope:** CartPole-v1 and LunarLander-v3 are implemented. Super Mario Bros. is a possible future addition; no compatibility promise is implied yet.

### PPO Framework

<p align="center">
  <img src="assets/ppo_algorithm_flow.png" alt="PPO algorithm framework: rollout sampling, GAE, PPO-clip loss and policy update" width="78%">
</p>
<p align="center"><em>Figure 1. PPO algorithm framework: rollout sampling, advantage estimation, PPO-clip loss, optimizer update and policy synchronization.</em></p>

## Visual Results

The side-by-side GIFs compare a uniform random policy (left) with the trained PPO baseline (right) on the same evaluation seed.

### CartPole-v1

<p align="center">
  <img src="assets/cartpole_compare.gif" alt="Left: random policy on CartPole-v1; right: trained PPO baseline" width="88%">
</p>
<p align="center"><em>Figure 2. CartPole-v1 on evaluation seed 0: uniform random policy (left; 18 steps, return 18.00) vs. trained PPO baseline (right; 500 steps, return 500.00).</em></p>

### LunarLander-v3

<p align="center">
  <img src="assets/lunarlander_compare.gif" alt="Left: random policy on LunarLander-v3; right: trained PPO baseline" width="88%">
</p>
<p align="center"><em>Figure 3. LunarLander-v3 on evaluation seed 0: uniform random policy (left; 66 steps, return -189.96) vs. trained PPO baseline (right; 361 steps, return 283.57).</em></p>

## Notes

The Chinese notes are published on my WeChat official account and CSDN. The links below point to the WeChat versions and will be updated once the posts are available.

| # | Note | Content | Link |
|:---:|------|---------|:----:|
| 1 | 零基础学习 PPO 强化学习算法（一）：算法原理（以超级玛丽游戏为例） | Policy gradient, return-to-go, baseline, Actor-Critic, GAE, importance sampling, PPO-clip | Coming soon |
| 2 | 零基础学习 PPO 强化学习算法（二）：代码实现（CartPole 篇） | Code walkthrough, experiments, and Agent behavior analysis | Coming soon |
| 3 | 零基础学习 PPO 强化学习算法（三）：代码实现（LunarLander 篇） | Vectorized PPO, auto-reset and final_obs, modular training | Coming soon |

## Setup

[uv](https://docs.astral.sh/uv/) manages the Python environment and dependencies declared in [`pyproject.toml`](./pyproject.toml).

Prerequisites:

- Python 3.10–3.12 (uv can provide or select a compatible interpreter)
- [uv](https://docs.astral.sh/uv/)
- CartPole and LunarLander are CPU-friendly; a CUDA GPU is optional

```bash
git clone https://github.com/Melody-Zhou/ppo-deep-dive.git
cd ppo-deep-dive
uv sync --locked
```

Run the environment smoke test:

```bash
uv run python scripts/smoke_env.py
```

The smoke test checks PyTorch/Gymnasium versions, CartPole and LunarLander spaces, random-policy CartPole return, `terminated` vs `truncated`, and Gymnasium vector-environment behavior. Box2D support for LunarLander is included in the project dependencies.

## Usage

### Quick checks

```bash
# Inspect a rollout without training
uv run python ppo/ppo_cartpole.py --dry-run

# Run the test suite
uv run pytest -q
```

### Train a CartPole policy

```bash
uv run python ppo/ppo_cartpole.py \
  --total-timesteps 100000 \
  --out-dir experiments/baseline
```

The run writes `config.json`, `history.json`, and `checkpoint.pt` to the output directory. Small smoke runs are useful for checking the pipeline:

```bash
uv run python ppo/ppo_cartpole.py \
  --total-timesteps 1024 --steps 512 --max-episode-steps 50 \
  --out-dir runs/smoke --quiet
```

### Train a LunarLander policy

```bash
uv run python ppo/lunarlander/train.py \
  --seed 1 \
  --total-timesteps 2000000 \
  --eval-every 200 \
  --eval-episodes 50 \
  --out-dir runs/lunarlander_seed1
```

The LunarLander entry point uses `SyncVectorEnv` with same-step auto-reset, a `(T, N)` `RolloutBuffer`, and the reusable modules in `ppo/core/`. Its default configuration matches the baseline used for the visual comparison above.

### Render a trained policy

```bash
uv run python scripts/visualize_cartpole.py \
  --checkpoint experiments/final/baseline/seed_1/checkpoint.pt \
  --output baseline_eval.gif

uv run python scripts/visualize_lunarlander.py \
  --checkpoint runs/lunarlander_seed1/checkpoint.pt \
  --output lunarlander_eval.gif

# Side-by-side comparisons: random policy vs. checkpoint policy
uv run python scripts/compare_cartpole.py \
  --checkpoint experiments/final/baseline/seed_1/checkpoint.pt \
  --output cartpole_compare.gif

uv run python scripts/compare_lunarlander.py \
  --checkpoint experiments/lunarlander_final/baseline/seed_1/checkpoint.pt \
  --output lunarlander_compare.gif
```

The renderers support deterministic (argmax) and sampled actions (`--sample`), as well as random-policy rendering (`--random`). Training, evaluation, and rendering are deliberately separated.

## Experiments

Experiment runners, evaluators and plotting scripts are included for reproducibility. The full experiment settings, ablation tables, learning curves and behavior analysis are documented in the accompanying Chinese notes.

### CartPole

```bash
uv run python scripts/run_experiments.py \
  --experiments random,baseline,no_clip,entropy_0,epochs_1,epochs_10,adv_mode_return,raw_return,gae_lambda_0,gae_lambda_1,value_target_mc \
  --seeds 1,2,3 \
  --total-timesteps 100000 \
  --eval-episodes 100 \
  --out-dir experiments/final \
  --jobs 6

uv run python scripts/plot_experiments.py \
  --data-dir experiments/final \
  --out-dir experiments/final/figures
```

### LunarLander

```bash
uv run python scripts/run_lunarlander_experiments.py \
  --experiments baseline,single_env,wrong_final_obs,no_norm_adv,no_anneal_lr \
  --seeds 1,2,3 --out-dir experiments/lunarlander_final --jobs 3

uv run python scripts/evaluate_lunarlander_experiments.py \
  --data-dir experiments/lunarlander_final --episodes 100

uv run python scripts/plot_lunarlander.py \
  --data-dir experiments/lunarlander_final \
  --out-dir experiments/lunarlander_final/figures
```

Generated artifacts (`experiments/`, `runs/`, `figures/`, checkpoints, and GIFs) are ignored by git and are not required to read or run the code. The curated static figures used by this README live in [`assets/`](./assets).

## Repository Structure

```text
ppo-deep-dive/
├── assets/                              # Static figures for the README
│   ├── ppo_algorithm_flow.png
│   ├── cartpole_compare.gif
│   └── lunarlander_compare.gif
├── ppo/
│   ├── __init__.py
│   ├── ppo_cartpole.py                  # Single-file PPO on CartPole-v1
│   ├── core/                            # Reusable vectorized PPO components
│   │   ├── config.py
│   │   ├── models.py
│   │   ├── envs.py
│   │   ├── rollout.py
│   │   ├── buffer.py
│   │   ├── gae.py
│   │   ├── losses.py
│   │   ├── evaluate.py
│   │   └── utils.py
│   └── lunarlander/
│       ├── __init__.py
│       └── train.py                     # Vectorized LunarLander-v3 training entry
├── scripts/
│   ├── smoke_env.py                     # Environment/API smoke checks
│   ├── run_experiments.py               # CartPole multi-seed baseline/ablation runner
│   ├── plot_experiments.py              # Generic CartPole experiment figures
│   ├── run_lunarlander_experiments.py   # LunarLander multi-seed runner
│   ├── evaluate_lunarlander_experiments.py  # LunarLander 100-episode evaluation
│   ├── plot_lunarlander.py              # LunarLander figures
│   ├── visualize_cartpole.py            # CartPole checkpoint/random GIF renderer
│   ├── visualize_lunarlander.py         # LunarLander checkpoint/random GIF renderer
│   ├── compare_cartpole.py              # CartPole random vs. checkpoint side-by-side GIF
│   └── compare_lunarlander.py           # LunarLander random vs. checkpoint side-by-side GIF
├── tests/
│   ├── conftest.py
│   ├── test_rollout.py
│   ├── test_gae.py
│   ├── test_ppo_loss.py
│   ├── test_infrastructure.py
│   └── test_lunarlander_core.py
├── CLAUDE.md                            # Repository guidance for Claude Code
├── LICENSE
├── pyproject.toml                       # Project metadata, dependencies, pytest config
├── uv.lock
└── README.md
```

Local notes, generated artifacts (`experiments/`, `runs/`, `figures/`), virtual environments, checkpoints, and rendered GIFs are intentionally excluded from version control. The curated static figures in `assets/` are tracked so the README renders on a fresh clone.

## Future Roadmap

The published CartPole article links to [`ppo/ppo_cartpole.py`](./ppo/ppo_cartpole.py), so that file and its public interface will remain stable. The LunarLander implementation lives alongside it in `ppo/core/` and `ppo/lunarlander/` rather than replacing the single-file CartPole entry point.

- **Completed:** single-file CartPole PPO, modular/vectorized LunarLander PPO.
- **Possible next step:** pixel-based PPO on Super Mario Bros. with frame stacking, reward handling, and a CNN actor-critic.

Further environments, if added, will follow the same pattern: stable existing entry points stay intact while new modules are introduced alongside them.

## References

- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) — Schulman et al., 2017
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) — Schulman et al., 2016
- [CleanRL PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py)
- [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- [Gymnasium documentation](https://gymnasium.farama.org/)
- [Spinning Up in Deep RL: PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)

## License

This project is released under the [MIT License](./LICENSE).
