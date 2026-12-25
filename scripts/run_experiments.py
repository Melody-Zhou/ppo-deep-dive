"""Run CartPole PPO experiments with fixed seeds and save logs/checkpoints.

每个实验运行在 experiments/<name>/seed_<seed>/ 下，包含：
- config.json
- history.json（每次 update 的指标、每次 eval 的行为统计）
- checkpoint.pt

随机策略基线只保存 eval 行为统计，不训练模型。
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ppo.ppo_cartpole import Config, evaluate_detailed, train  # noqa: E402


EXPERIMENTS = {
    "random": None,
    "baseline": {},
    "no_clip": {"use_clip": False},
    "entropy_0": {"ent_coef": 0.0},
    "epochs_1": {"update_epochs": 1},
    "epochs_10": {"update_epochs": 10},
    "gae_lambda_0": {"gae_lambda": 0.0},
    "gae_lambda_1": {"gae_lambda": 1.0},
    "value_target_mc": {"value_target": "mc"},
    "adv_mode_return": {"adv_mode": "return"},
    "raw_return": {"adv_mode": "raw_return", "norm_adv": False},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CartPole PPO experiments")
    parser.add_argument(
        "--experiments",
        type=str,
        default="baseline",
        help="逗号分隔的实验名，或 all；可选：" + ", ".join(EXPERIMENTS),
    )
    parser.add_argument("--seeds", type=str, default="1", help="逗号分隔的 seed 列表")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default="experiments")
    parser.add_argument("--jobs", type=int, default=1, help="并行运行的任务数")
    parser.add_argument("--list", action="store_true", help="只列出可用实验")
    return parser.parse_args()


def parse_experiment_names(raw: str) -> list[str]:
    if raw == "all":
        return list(EXPERIMENTS)
    names = [name.strip() for name in raw.split(",") if name.strip()]
    if not names:
        raise SystemExit("没有指定实验名；可用 --list 查看可选实验")
    unknown = [name for name in names if name not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"未知实验: {unknown}；可选: {list(EXPERIMENTS)}")
    return names


def parse_seeds(raw: str) -> list[int]:
    try:
        seeds = [int(item) for item in raw.split(",") if item.strip()]
    except ValueError as exc:
        raise SystemExit(f"seeds 必须是逗号分隔的整数: {raw!r}") from exc
    if not seeds:
        raise SystemExit("没有指定 seed")
    return seeds


def load_summary_entries(path: Path) -> dict[tuple[str, int], dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)
    return {(item["experiment"], int(item["seed"])): item for item in entries}


def run_random_baseline(seed: int, eval_episodes: int, run_dir: Path) -> dict:
    cfg = Config()
    stats = evaluate_detailed(
        None,
        cfg.env_id,
        seed,
        episodes=eval_episodes,
        device=cfg.device,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "eval.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    return {
        "experiment": "random",
        "seed": seed,
        "config": {"seed": seed, "eval_episodes": eval_episodes},
        "run_dir": str(run_dir),
        "history_path": None,
        "checkpoint_path": None,
        "final_eval": stats,
        "best_eval": stats,
    }


def run_training_experiment(
    name: str,
    overrides: dict,
    seed: int,
    total_timesteps: int | None,
    eval_episodes: int | None,
    run_dir: Path,
) -> dict:
    cfg = Config()
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"Config 中没有字段: {key}")
        setattr(cfg, key, value)
    cfg.seed = seed
    if total_timesteps is not None:
        cfg.total_timesteps = total_timesteps
    if eval_episodes is not None:
        cfg.eval_episodes = eval_episodes

    history = train(cfg, out_dir=str(run_dir), verbose=False)
    evals = history["evals"]
    final_eval = evals[-1] if evals else {}
    best_eval = max(evals, key=lambda item: item["mean_return"]) if evals else {}

    return {
        "experiment": name,
        "seed": seed,
        "config": asdict(cfg),
        "run_dir": str(run_dir),
        "history_path": str(run_dir / "history.json"),
        "checkpoint_path": str(run_dir / "checkpoint.pt"),
        "final_eval": final_eval,
        "best_eval": best_eval,
    }


def run_task(task: tuple[str, int, str, int | None, int]) -> dict:
    name, seed, out_root, total_timesteps, eval_episodes = task
    run_dir = Path(out_root) / name / f"seed_{seed}"
    overrides = EXPERIMENTS[name]
    if overrides is None:
        return run_random_baseline(seed, eval_episodes, run_dir)
    return run_training_experiment(
        name,
        overrides,
        seed,
        total_timesteps,
        eval_episodes,
        run_dir,
    )


def _run_task_worker(task: tuple[str, int, str, int | None, int]) -> dict:
    import torch

    torch.set_num_threads(1)
    return run_task(task)


def main() -> None:
    args = parse_args()
    if args.list:
        print("\n".join(EXPERIMENTS))
        return

    names = parse_experiment_names(args.experiments)
    seeds = parse_seeds(args.seeds)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "summary.json"
    entries = load_summary_entries(summary_path)

    eval_episodes = args.eval_episodes if args.eval_episodes is not None else Config().eval_episodes
    tasks = [
        (name, seed, str(out_root), args.total_timesteps, eval_episodes)
        for name in names
        for seed in seeds
    ]

    if args.jobs <= 1:
        results = [run_task(task) for task in tasks]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(_run_task_worker, task) for task in tasks]
            for future in as_completed(futures):
                results.append(future.result())

    for summary in results:
        name = summary["experiment"]
        seed = int(summary["seed"])
        entries[(name, seed)] = summary
        final_eval = summary["final_eval"]
        print(
            f"[{name} seed={seed}] "
            f"return={final_eval.get('mean_return', 0.0):.2f} "
            f"len={final_eval.get('mean_episode_length', 0.0):.1f} "
            f"actions={final_eval.get('action_proportions', [])} "
            f"-> {summary['run_dir']}"
        )

    ordered = [entries[key] for key in sorted(entries, key=lambda item: (item[0], item[1]))]
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(ordered, f, indent=2, ensure_ascii=False)
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
