"""Run reproducible multi-seed Super Mario Bros. PPO experiments.

Usage:
    python scripts/run_mario_experiments.py \
        --experiments baseline --seeds 1,2,3 \
        --out-dir experiments/mario_final --jobs 3 --device cuda

Each experiment/seed directory contains config.json, history.json,
checkpoint.pt and train.log.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "ppo" / "mario" / "train.py"

# CLI overrides relative to the baseline configuration.
EXPERIMENTS: dict[str, list[str]] = {
    "baseline": [],
    "no_frame_stack": ["--frame-stack", "1"],
    "no_reward_shaping": ["--no-reward-shaping"],
    "no_norm_adv": ["--no-norm-adv"],
}

# Config values expected in config.json for each experiment, on top of the
# shared seed/total_timesteps/eval_episodes/device fields.
EXPERIMENT_EXPECTED_CONFIG: dict[str, dict[str, object]] = {
    "baseline": {
        "frame_stack": 4,
        "reward_shaping": True,
        "reward_mode": "score",
        "norm_adv": True,
        "async_env": True,
    },
    "no_frame_stack": {
        "frame_stack": 1,
        "reward_shaping": True,
        "reward_mode": "score",
        "norm_adv": True,
        "async_env": True,
    },
    "no_reward_shaping": {
        "frame_stack": 4,
        "reward_shaping": False,
        "reward_mode": "score",
        "norm_adv": True,
        "async_env": True,
    },
    "no_norm_adv": {
        "frame_stack": 4,
        "reward_shaping": True,
        "reward_mode": "score",
        "norm_adv": False,
        "async_env": True,
    },
}


def check_experiment_registry() -> None:
    """Ensure EXPERIMENTS and EXPERIMENT_EXPECTED_CONFIG stay in sync."""
    missing = sorted(set(EXPERIMENTS) - set(EXPERIMENT_EXPECTED_CONFIG))
    extra = sorted(set(EXPERIMENT_EXPECTED_CONFIG) - set(EXPERIMENTS))
    if missing or extra:
        details = []
        if missing:
            details.append(
                f"missing from EXPERIMENT_EXPECTED_CONFIG: {', '.join(missing)}"
            )
        if extra:
            details.append(
                f"extra in EXPERIMENT_EXPECTED_CONFIG: {', '.join(extra)}"
            )
        raise SystemExit(
            "EXPERIMENTS and EXPERIMENT_EXPECTED_CONFIG are out of sync "
            f"({'; '.join(details)})"
        )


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


def expected_config(
    experiment: str,
    seed: int,
    total_timesteps: int,
    eval_episodes: int,
    device: str,
) -> dict[str, object]:
    expected: dict[str, object] = {
        "seed": seed,
        "total_timesteps": total_timesteps,
        "eval_episodes": eval_episodes,
        "device": device,
    }
    expected.update(EXPERIMENT_EXPECTED_CONFIG.get(experiment, {}))
    return expected


def config_matches(
    config: dict,
    experiment: str,
    seed: int,
    total_timesteps: int,
    eval_episodes: int,
    device: str,
) -> bool:
    expected = expected_config(
        experiment, seed, total_timesteps, eval_episodes, device
    )
    return all(config.get(key) == value for key, value in expected.items())


def load_json_dict(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def config_mismatch_message(
    experiment: str,
    seed: int,
    run_dir: Path,
    config: dict,
    total_timesteps: int,
    eval_episodes: int,
    device: str,
) -> str:
    expected = expected_config(
        experiment, seed, total_timesteps, eval_episodes, device
    )
    diffs = ", ".join(
        f"{key}: expected {value!r}, found {config.get(key)!r}"
        for key, value in expected.items()
        if config.get(key) != value
    )
    return (
        f"Existing artifacts for {experiment} seed {seed} do not match the "
        f"requested configuration ({diffs}) in {run_dir}. "
        "Use --overwrite to rerun or choose a different --out-dir."
    )


def remove_stale_artifacts(run_dir: Path, overwrite: bool) -> None:
    """Delete stale markers so a failed rerun cannot look complete."""
    names = ["history.json", "checkpoint.pt"]
    if overwrite:
        names.extend(["config.json", "train.log", "eval.json"])
    for name in names:
        (run_dir / name).unlink(missing_ok=True)


def build_command(
    experiment: str,
    seed: int,
    total_timesteps: int,
    eval_episodes: int,
    device: str,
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
        "--device",
        device,
        "--out-dir",
        str(run_dir),
    ]
    cmd.extend(EXPERIMENTS[experiment])
    return cmd


def run_one(
    cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path
) -> tuple[int, Path]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    return proc.returncode, log_path


def run_experiments(
    experiments: Iterable[str],
    seeds: list[int],
    out_dir: Path,
    total_timesteps: int,
    eval_episodes: int,
    jobs: int,
    threads_per_job: int,
    device: str,
    overwrite: bool,
) -> None:
    check_experiment_registry()
    out_dir = Path(out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    # Deduplicate while preserving order so duplicate requests cannot race on
    # the same output directory.
    unique_experiments = list(dict.fromkeys(experiments))
    unique_seeds = list(dict.fromkeys(seeds))

    jobs_to_run: list[tuple[str, int, Path, list[str], Path]] = []
    for experiment in unique_experiments:
        if experiment not in EXPERIMENTS:
            raise SystemExit(
                f"Unknown experiment {experiment!r}; available: "
                f"{', '.join(EXPERIMENTS)}"
            )
        for seed in unique_seeds:
            run_dir = out_dir / experiment / f"seed_{seed}"
            history_path = run_dir / "history.json"
            checkpoint_path = run_dir / "checkpoint.pt"
            config_path = run_dir / "config.json"
            complete = history_path.is_file() and checkpoint_path.is_file()
            config = load_json_dict(config_path)

            if not overwrite:
                if config is not None:
                    if not config_matches(
                        config,
                        experiment,
                        seed,
                        total_timesteps,
                        eval_episodes,
                        device,
                    ):
                        raise SystemExit(
                            config_mismatch_message(
                                experiment,
                                seed,
                                run_dir,
                                config,
                                total_timesteps,
                                eval_episodes,
                                device,
                            )
                        )
                elif complete:
                    raise SystemExit(
                        f"Existing artifacts for {experiment} seed {seed} are "
                        f"missing a valid config.json in {run_dir}. "
                        "Use --overwrite to rerun or choose a different --out-dir."
                    )
                if complete and config is not None:
                    print(
                        f"[skip] {experiment} seed {seed} "
                        "(artifacts match config)"
                    )
                    continue

            cmd = build_command(
                experiment, seed, total_timesteps, eval_episodes, device, out_dir
            )
            log_path = run_dir / "train.log"
            jobs_to_run.append((experiment, seed, run_dir, cmd, log_path))

    if not jobs_to_run:
        print("Nothing to run.")
        return

    # Delete stale markers before spawning so a failed rerun cannot leave old
    # artifacts that a later invocation would treat as complete.
    for _, _, run_dir, _, _ in jobs_to_run:
        remove_stale_artifacts(run_dir, overwrite=overwrite)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads_per_job)
    env["MKL_NUM_THREADS"] = str(threads_per_job)
    env["OPENBLAS_NUM_THREADS"] = str(threads_per_job)
    env["PYTHONUNBUFFERED"] = "1"

    print(f"Launching {len(jobs_to_run)} run(s) with {jobs} worker(s)...")
    failures: list[tuple[str, int, int | None, Path, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as executor:
        future_map = {}
        for experiment, seed, run_dir, cmd, log_path in jobs_to_run:
            future = executor.submit(run_one, cmd, ROOT, env, log_path)
            future_map[future] = (experiment, seed, log_path)
        for future in concurrent.futures.as_completed(future_map):
            experiment, seed, log_path = future_map[future]
            try:
                returncode, log_path = future.result()
            except Exception as exc:  # noqa: BLE001 - report and keep going
                print(f"[FAILED] {experiment} seed {seed}: {exc}")
                failures.append(
                    (
                        experiment,
                        seed,
                        None,
                        log_path,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                continue
            status = "done" if returncode == 0 else f"FAILED ({returncode})"
            print(f"[{status}] {experiment} seed {seed} -> {log_path}")
            if returncode != 0:
                failures.append((experiment, seed, returncode, log_path, ""))

    if failures:
        lines = []
        for exp, seed, code, path, error in failures:
            reason = f"exception: {error}" if code is None else f"exit {code}"
            lines.append(f"  {exp} seed {seed} ({reason}): {path}")
        details = "\n".join(lines)
        raise SystemExit(f"{len(failures)} run(s) failed:\n{details}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-seed Super Mario Bros. PPO experiments"
    )
    parser.add_argument(
        "--experiments",
        type=str,
        default="baseline,no_frame_stack,no_reward_shaping",
        help=(
            "Comma-separated experiment names "
            f"(available: {', '.join(EXPERIMENTS)})"
        ),
    )
    parser.add_argument("--seeds", type=str, default="1,2,3")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "experiments" / "mario_final"),
    )
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--threads-per-job", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.total_timesteps <= 0:
        raise SystemExit("--total-timesteps must be a positive integer")
    if args.eval_episodes <= 0:
        raise SystemExit("--eval-episodes must be a positive integer")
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
        device=args.device,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
