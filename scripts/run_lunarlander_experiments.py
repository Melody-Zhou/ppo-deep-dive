"""Run reproducible multi-seed LunarLander PPO experiments.

用法：
    python scripts/run_lunarlander_experiments.py \
        --experiments baseline,single_env,wrong_final_obs,no_norm_adv,no_anneal_lr \
        --seeds 1,2,3 --out-dir experiments/lunarlander_final --jobs 3

每个实验、每个 seed 对应一个目录：
    <out-dir>/<experiment>/seed_<seed>/
里面包含 config.json、history.json、checkpoint.pt 和训练日志 train.log。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "ppo" / "lunarlander" / "train.py"

# Each entry contains CLI overrides relative to the baseline configuration.
EXPERIMENTS: dict[str, list[str]] = {
    "baseline": [],
    "single_env": ["--num-envs", "1", "--steps", "1024", "--eval-every", "200"],
    "single_env_small_batch": ["--num-envs", "1", "--eval-every", "1600"],
    "wrong_final_obs": ["--bootstrap-mode", "reset_obs"],
    "no_norm_adv": ["--no-norm-adv"],
    "no_anneal_lr": ["--no-anneal-lr"],
    "target_kl": ["--target-kl", "0.02"],
}


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_seeds(raw: str) -> list[int]:
    try:
        seeds = [int(item) for item in parse_csv(raw)]
    except ValueError as exc:
        raise SystemExit(f"--seeds must be comma-separated integers: {raw!r}") from exc
    if not seeds:
        raise SystemExit("No seeds provided")
    return seeds


def build_command(
    experiment: str,
    seed: int,
    total_timesteps: int,
    eval_episodes: int,
    out_dir: Path,
) -> list[str]:
    run_dir = out_dir / experiment / f"seed_{seed}"
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--seed",
        str(seed),
        "--total-timesteps",
        str(total_timesteps),
        "--eval-episodes",
        str(eval_episodes),
        "--out-dir",
        str(run_dir),
    ]
    cmd.extend(EXPERIMENTS[experiment])
    return cmd


def run_one(cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> tuple[int, Path]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=log_file, stderr=subprocess.STDOUT)
    return proc.returncode, log_path


def run_experiments(
    experiments: Iterable[str],
    seeds: list[int],
    out_dir: Path,
    total_timesteps: int,
    eval_episodes: int,
    jobs: int,
    threads_per_job: int,
    overwrite: bool,
) -> None:
    jobs_to_run: list[tuple[str, int, Path, list[str], Path]] = []
    for experiment in experiments:
        if experiment not in EXPERIMENTS:
            raise SystemExit(
                f"Unknown experiment {experiment!r}; available: {', '.join(EXPERIMENTS)}"
            )
        for seed in seeds:
            run_dir = out_dir / experiment / f"seed_{seed}"
            history_path = run_dir / "history.json"
            if history_path.is_file() and not overwrite:
                print(f"[skip] {experiment} seed {seed} (history.json exists)")
                continue
            cmd = build_command(experiment, seed, total_timesteps, eval_episodes, out_dir)
            log_path = run_dir / "train.log"
            jobs_to_run.append((experiment, seed, run_dir, cmd, log_path))

    if not jobs_to_run:
        print("Nothing to run.")
        return

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", str(threads_per_job))
    env.setdefault("MKL_NUM_THREADS", str(threads_per_job))
    env.setdefault("OPENBLAS_NUM_THREADS", str(threads_per_job))

    print(f"Launching {len(jobs_to_run)} run(s) with {jobs} worker(s)...")
    failures: list[tuple[str, int, int, Path]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as executor:
        future_map = {}
        for experiment, seed, run_dir, cmd, log_path in jobs_to_run:
            future = executor.submit(run_one, cmd, ROOT, env, log_path)
            future_map[future] = (experiment, seed, log_path)
        for future in concurrent.futures.as_completed(future_map):
            experiment, seed, log_path = future_map[future]
            returncode, log_path = future.result()
            status = "done" if returncode == 0 else f"FAILED ({returncode})"
            print(f"[{status}] {experiment} seed {seed} -> {log_path}")
            if returncode != 0:
                failures.append((experiment, seed, returncode, log_path))

    if failures:
        details = "\n".join(
            f"  {exp} seed {seed} (exit {code}): {path}"
            for exp, seed, code, path in failures
        )
        raise SystemExit(f"{len(failures)} run(s) failed:\n{details}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-seed LunarLander PPO baseline and ablation experiments"
    )
    parser.add_argument(
        "--experiments",
        type=str,
        default="baseline,single_env,wrong_final_obs,no_norm_adv,no_anneal_lr",
        help="Comma-separated experiment names",
    )
    parser.add_argument("--seeds", type=str, default="1,2,3")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "experiments" / "lunarlander_final"),
    )
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--threads-per-job", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    experiments = parse_csv(args.experiments)
    if not experiments:
        raise SystemExit("No experiments provided")
    seeds = parse_seeds(args.seeds)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    run_experiments(
        experiments=experiments,
        seeds=seeds,
        out_dir=out_dir,
        total_timesteps=args.total_timesteps,
        eval_episodes=args.eval_episodes,
        jobs=max(args.jobs, 1),
        threads_per_job=max(args.threads_per_job, 1),
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
