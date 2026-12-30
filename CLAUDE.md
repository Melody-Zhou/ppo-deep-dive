# Repository Guidance for Claude Code

## Project overview

`ppo-deep-dive` is an educational, from-scratch PPO repository. It includes a minimal single-file PPO on `CartPole-v1` in `ppo/ppo_cartpole.py`, a modular, vectorized PPO on `LunarLander-v3` in `ppo/core/` + `ppo/lunarlander/`, and a pixel PPO implementation on Super Mario Bros. World 1-1 in `ppo/core/` + `ppo/mario/`, with tests in `tests/` and reproducible experimentation/plotting/rendering helpers in `scripts/`.

The Chinese companion notes live outside version control in the local workspace and are published on the WeChat official account and CSDN. The CartPole code note links directly to `ppo/ppo_cartpole.py`.

## Stable public surface

Treat `ppo/ppo_cartpole.py` as a published teaching artifact:

- Do **not** rename or move it without explicit approval; the published note links to this path.
- Do not silently change `Config` defaults, CLI flags, public function names/signatures, checkpoint keys, experiment names, or output schemas (`history.json`, `summary.json`, `eval.json`).
- Preserve algorithm semantics and RNG behavior unless a change is explicitly requested and verified: fresh-reset rollout collection, `terminated` vs `truncated` bootstrap rules, GAE/MC returns, PPO-clip loss, and evaluation conventions.
- Future environments or refactors should add new modules alongside this file rather than breaking or replacing the CartPole entry point. LunarLander code lives in `ppo/core/` and `ppo/lunarlander/train.py`.

## Environment and commands

Use `uv`; dependencies and pytest configuration are declared in `pyproject.toml` and locked in `uv.lock`.

```bash
uv sync --locked
uv run python scripts/smoke_env.py
uv run pytest -q

# Quick algorithm checks
uv run python ppo/ppo_cartpole.py --dry-run
uv run python ppo/ppo_cartpole.py --total-timesteps 1024 --steps 512 \
  --max-episode-steps 50 --out-dir runs/smoke --quiet

# LunarLander vectorized baseline (2M steps per seed)
uv run python ppo/lunarlander/train.py --seed 1 --total-timesteps 2000000 \
  --eval-every 200 --eval-episodes 50 --out-dir runs/lunarlander_seed1
uv run python scripts/visualize_lunarlander.py \
  --checkpoint runs/lunarlander_seed1/checkpoint.pt --output lunarlander_eval.gif
uv run python scripts/compare_cartpole.py \
  --checkpoint experiments/final/baseline/seed_1/checkpoint.pt \
  --output cartpole_compare.gif
uv run python scripts/compare_lunarlander.py \
  --checkpoint experiments/lunarlander_final/baseline/seed_1/checkpoint.pt \
  --output lunarlander_compare.gif

# LunarLander multi-seed baseline and ablation workflow
uv run python scripts/run_lunarlander_experiments.py \
  --experiments baseline,single_env,wrong_final_obs,no_norm_adv,no_anneal_lr \
  --seeds 1,2,3 --out-dir experiments/lunarlander_final --jobs 3
uv run python scripts/evaluate_lunarlander_experiments.py \
  --data-dir experiments/lunarlander_final --episodes 100
uv run python scripts/plot_lunarlander.py \
  --data-dir experiments/lunarlander_final --out-dir experiments/lunarlander_final/figures

# Super Mario Bros. World 1-1 pixel PPO (dedicated Python 3.13 environment)
UV_PROJECT_ENVIRONMENT=.venv-mario uv sync --locked --extra mario --python 3.13
UV_PROJECT_ENVIRONMENT=.venv-mario uv run --locked --no-sync python ppo/mario/train.py \
  --seed 1 --total-timesteps 1000000 --device cuda --out-dir runs/mario_seed1
UV_PROJECT_ENVIRONMENT=.venv-mario uv run --locked --no-sync python scripts/run_mario_experiments.py \
  --experiments baseline --seeds 1,2,3 --total-timesteps 1000000 \
  --out-dir experiments/mario_final --jobs 3 --device cuda
UV_PROJECT_ENVIRONMENT=.venv-mario uv run --locked --no-sync python scripts/evaluate_mario_experiments.py \
  --data-dir experiments/mario_final \
  --experiments baseline,no_frame_stack,no_reward_shaping --seeds 1,2,3 \
  --deterministic-episodes 1 --sampled-episodes 20
UV_PROJECT_ENVIRONMENT=.venv-mario uv run --locked --no-sync python scripts/plot_mario.py \
  --data-dir experiments/mario_final \
  --experiments baseline,no_frame_stack,no_reward_shaping --seeds 1,2,3 \
  --out-dir experiments/mario_final/figures
UV_PROJECT_ENVIRONMENT=.venv-mario uv run --locked --no-sync python scripts/visualize_mario.py \
  --checkpoint experiments/mario_final/baseline/seed_1/checkpoint.pt \
  --output mario_eval.gif
UV_PROJECT_ENVIRONMENT=.venv-mario uv run --locked --no-sync python scripts/compare_mario.py \
  --checkpoint experiments/mario_final/baseline/seed_1/checkpoint.pt \
  --output mario_compare.gif

# Full CartPole experiment workflow
uv run python scripts/run_experiments.py \
  --experiments random,baseline,no_clip,entropy_0,epochs_1,epochs_10,adv_mode_return,raw_return,gae_lambda_0,gae_lambda_1,value_target_mc \
  --seeds 1,2,3 --total-timesteps 100000 --eval-episodes 100 \
  --out-dir experiments/final --jobs 6
uv run python scripts/plot_experiments.py \
  --data-dir experiments/final --out-dir experiments/final/figures
uv run python scripts/visualize_cartpole.py \
  --checkpoint experiments/final/baseline/seed_1/checkpoint.pt \
  --output baseline_eval.gif
```

- Do not hand-edit `uv.lock`; regenerate with `uv lock` when dependencies change.
- If `uv sync` is unavailable, clearly report that verification used the existing Python environment instead.
- The `mario` extra is installed only on Python 3.13 (validated on Linux x86_64); keep the default `uv sync --locked` environment aligned with the Python 3.10–3.12 CartPole/LunarLander workflow and use `--extra mario --python 3.13` with `UV_PROJECT_ENVIRONMENT=.venv-mario` for Mario. `uv sync --extra mario` on Python <3.13 intentionally skips the gated Mario packages.
- `MarioPPOConfig` defaults to `SIMPLE_MOVEMENT`, frame skip/stack 4, score-based reward shaping (`reward_mode="score"`), AsyncVectorEnv (`--no-async-env` switches to SyncVectorEnv), and best deterministic-eval checkpoint selection (`checkpoint.pt` keeps the best `(flag_get, max_x_pos, mean_return)` evaluation).

## Code conventions

- Imports use `ppo.ppo_cartpole` for CartPole and `ppo.core.*` / `ppo.lunarlander.*` for the modular implementation.
- Keep experiment scripts CartPole-specific only where required; artifact paths, plot filenames, and CLI inputs must stay generic and configurable.
- Do not hard-code note-specific paths (`tmp_ppo_notes/...`) or numbered figure filenames into public code.
- Add or update tests for behavioral changes; run `uv run pytest -q` (or `python -m pytest -q` in the active environment) before reporting completion.
- Prefer clear, concise docstrings that describe contracts rather than learning scaffolds or internal planning terms.

## Local-only and ignored paths

The following are local workspace material and are ignored by git; do not stage or commit them:

- `docs/` (including the archived development plan and experiment/debug notes)
- `tmp_ppo_notes/` (Chinese notes, images, and cover assets)
- `experiments/`, `runs/`, `figures/`, checkpoints (`*.pt`), rendered GIFs (`*.gif`, except the curated README assets tracked under `assets/`), `.venv/`, caches

## Git workflow

- Do not commit, push, amend, or rewrite history unless the user explicitly asks.
- Before reporting changes, inspect `git status --short` and `git diff --check`; summarize changed files and verification results.
