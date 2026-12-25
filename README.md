<div align="center">

<h1>PPO Deep Dive</h1>

<p><strong>From-scratch Proximal Policy Optimization in PyTorch</strong></p>

<p>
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
  <img alt="MIT License" src="https://img.shields.io/badge/License-MIT-green?style=flat-square">
</p>

</div>

## Introduction

This repository contains a from-scratch implementation of **Proximal Policy Optimization (PPO)**, written to make every part of the algorithm readable and reproducible. The current release focuses on **CartPole-v1**: a single-file PPO implementation with rollout collection, generalized advantage estimation (GAE), the PPO-clip objective, value learning, evaluation utilities, and multi-seed ablation scripts.

The code is intentionally small and dependency-light. It does not rely on an RL framework: PyTorch handles the networks and optimization, while Gymnasium provides the environment and its API semantics. The accompanying Chinese notes connect the equations to the implementation and to observed Agent behavior.

> **Scope:** CartPole-v1 is the only environment implemented so far. LunarLander and Super Mario Bros. are listed as possible future additions; no compatibility promise is implied yet.

## Notes

The Chinese notes are published on my WeChat official account and CSDN. The links below point to the WeChat versions and will be updated once the posts are available.

| # | Note | Content | Link |
|:---:|------|---------|:----:|
| 1 | 零基础学习 PPO 强化学习算法（一）：算法原理（以超级玛丽游戏为例） | Policy gradient, return-to-go, baseline, Actor-Critic, GAE, importance sampling, PPO-clip | Coming soon |
| 2 | 零基础学习 PPO 强化学习算法（二）：代码实现（CartPole 篇） | Code walkthrough, experiments, and Agent behavior analysis | Coming soon |

## Setup

[uv](https://docs.astral.sh/uv/) manages the Python environment and dependencies declared in [`pyproject.toml`](./pyproject.toml).

Prerequisites:

- Python 3.10–3.12 (uv can provide or select a compatible interpreter)
- [uv](https://docs.astral.sh/uv/)
- CartPole is CPU-friendly; a CUDA GPU is optional

```bash
git clone https://github.com/Melody-Zhou/ppo-deep-dive.git
cd ppo-deep-dive
uv sync --locked
```

Run the environment smoke test:

```bash
uv run python scripts/smoke_env.py
```

The smoke test checks PyTorch/Gymnasium versions, CartPole and LunarLander spaces, CartPole random-policy return, `terminated` vs `truncated`, and Gymnasium vector-environment behavior. LunarLander is optional for this release; without `gymnasium[box2d]` its probe prints an error while the CartPole checks still run.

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

### Render a trained policy

```bash
uv run python scripts/visualize_cartpole.py \
  --checkpoint experiments/final/baseline/seed_1/checkpoint.pt \
  --output baseline_eval.gif
```

The renderer supports both deterministic (argmax) and sampled actions (`--sample`), as well as a random-policy baseline (`--random`). Training, evaluation, and rendering are deliberately separated.

## Experiments

`scripts/run_experiments.py` runs the CartPole PPO baseline, the random-policy baseline, and the ablation configurations used in the notes. Every run gets its own `seed_<seed>` directory and the top-level `summary.json` aggregates the results.

| Configuration | Change from default PPO |
|---------------|--------------------------|
| `random` | Uniform random policy baseline (no training) |
| `baseline` | Default PPO configuration |
| `no_clip` | `use_clip=False`: unclipped `ratio * advantages` objective |
| `entropy_0` | `ent_coef=0.0` |
| `epochs_1` / `epochs_10` | `update_epochs=1` / `10` |
| `adv_mode_return` | Policy advantage uses $G_t^{\text{MC}} - V_\phi(s_t)$ |
| `raw_return` | `adv_mode="raw_return"` and `norm_adv=False`: raw $G_t^{\text{MC}}$ advantage |
| `gae_lambda_0` / `gae_lambda_1` | `gae_lambda=0.0` / `1.0` |
| `value_target_mc` | Value network regresses toward $G_t^{\text{MC}}$ |

Reproduce the full multi-seed experiment set:

```bash
uv run python scripts/run_experiments.py \
  --experiments random,baseline,no_clip,entropy_0,epochs_1,epochs_10,adv_mode_return,raw_return,gae_lambda_0,gae_lambda_1,value_target_mc \
  --seeds 1,2,3 \
  --total-timesteps 100000 \
  --eval-episodes 100 \
  --out-dir experiments/final \
  --jobs 6
```

Generate the figures:

```bash
uv run python scripts/plot_experiments.py \
  --data-dir experiments/final \
  --out-dir experiments/final/figures
```

The plotter writes four generic outputs to the output directory: `return_curves.png`, `training_diagnostics.png`, `final_behavior.png`, and `evaluation_trajectories.png`. Use `--seeds 1,2,3` to select a subset explicitly; when omitted, the script discovers the seeds shared by all required experiments.

Generated artifacts (`experiments/`, `runs/`, `figures/`, checkpoints, and GIFs) are ignored by git and are not required to read or run the code.

### Reference results

With 3 seeds, 100k environment steps, and 100 evaluation episodes per evaluation point, the baseline reached `500.0 ± 0.0` mean evaluation return. The `raw_return` configuration collapsed to `208.1 ± 65.0`, while `no_clip` reached `311.5 ± 133.3` with two seeds regressing late in training. The full table and behavior analysis are discussed in the CartPole code note.

## Repository Structure

```text
ppo-deep-dive/
├── ppo/
│   ├── __init__.py
│   └── ppo_cartpole.py          # Single-file PPO implementation on CartPole-v1
├── scripts/
│   ├── smoke_env.py             # Environment/API smoke checks
│   ├── run_experiments.py       # Multi-seed baseline and ablation runner
│   ├── plot_experiments.py      # Generic experiment figures
│   └── visualize_cartpole.py    # Checkpoint/random-policy GIF renderer
├── tests/
│   ├── conftest.py
│   ├── test_rollout.py
│   ├── test_gae.py
│   ├── test_ppo_loss.py
│   └── test_infrastructure.py
├── CLAUDE.md                    # Repository guidance for Claude Code
├── LICENSE
├── pyproject.toml               # Project metadata, dependencies, pytest config
├── uv.lock
└── README.md
```

Local notes, generated artifacts (`experiments/`, `runs/`, `figures/`), virtual environments, checkpoints, and rendered GIFs are intentionally excluded from version control.

## Future Roadmap

The published CartPole article links to [`ppo/ppo_cartpole.py`](./ppo/ppo_cartpole.py), so that file and its public interface will remain stable. Possible follow-up work will be added alongside it rather than by moving or rewriting the article's entry point:

- **LunarLander-v3:** a modular/vectorized continuation with advantage normalization and configuration tooling.
- **Super Mario Bros.:** pixel-based PPO with frame stacking, reward handling, and a CNN actor-critic.

These are possibilities, not committed API milestones. The public surface of this repository is deliberately kept small until an environment is actually implemented and verified.

## References

- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) — Schulman et al., 2017
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) — Schulman et al., 2016
- [CleanRL PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py)
- [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- [Gymnasium documentation](https://gymnasium.farama.org/)
- [Spinning Up in Deep RL: PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)

## License

This project is released under the [MIT License](./LICENSE).
