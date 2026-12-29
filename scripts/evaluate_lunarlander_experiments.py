"""Evaluate LunarLander experiment checkpoints and summarize behavior.

读取 experiments/lunarlander_final 下各实验、各 seed 的 checkpoint，
用 100 个确定性（argmax）回合评估，保存每个 seed 的 eval.json，并生成
summary.json 供笔记表格和绘图使用。

用法：
    python scripts/evaluate_lunarlander_experiments.py \
        --data-dir experiments/lunarlander_final --episodes 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ppo.core.evaluate import evaluate_detailed  # noqa: E402
from ppo.core.models import PolicyNet  # noqa: E402

DEFAULT_EXPERIMENTS = [
    "baseline",
    "single_env",
    "wrong_final_obs",
    "no_norm_adv",
    "no_anneal_lr",
]
ENV_ID = "LunarLander-v3"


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


def evaluate_checkpoint(checkpoint_path: Path, seed: int, episodes: int) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    policy = PolicyNet(
        obs_dim=checkpoint["obs_dim"],
        n_actions=checkpoint["n_actions"],
    )
    policy.load_state_dict(checkpoint["policy"])
    return evaluate_detailed(
        policy,
        ENV_ID,
        seed=seed,
        episodes=episodes,
        deterministic=True,
    )


def evaluate_random(seed: int, episodes: int) -> dict:
    return evaluate_detailed(
        None,
        ENV_ID,
        seed=seed,
        episodes=episodes,
        deterministic=False,
    )


def aggregate_seed_stats(seed_stats: dict) -> dict:
    returns = [item["mean_return"] for item in seed_stats.values()]
    lengths = [item["mean_episode_length"] for item in seed_stats.values()]
    entropies = [item["mean_policy_entropy"] for item in seed_stats.values()]
    action_props = np.array([item["action_proportions"] for item in seed_stats.values()])
    return {
        "num_seeds": len(seed_stats),
        "mean_return": float(np.mean(returns)),
        "std_return_across_seeds": float(np.std(returns)),
        "mean_episode_length": float(np.mean(lengths)),
        "mean_policy_entropy": float(np.mean(entropies)),
        "action_proportions_mean": action_props.mean(axis=0).tolist(),
        "action_proportions_std": action_props.std(axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate LunarLander checkpoints over deterministic episodes"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(ROOT / "experiments" / "lunarlander_final"),
    )
    parser.add_argument("--experiments", type=str, default=",".join(DEFAULT_EXPERIMENTS))
    parser.add_argument("--seeds", type=str, default="1,2,3")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--no-random-baseline", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    experiments = parse_csv(args.experiments)
    seeds = parse_seeds(args.seeds)

    summary: dict = {
        "env_id": ENV_ID,
        "episodes": args.episodes,
        "deterministic": True,
        "action_selection": "argmax",
        "experiments": {},
    }

    for name in experiments:
        seed_stats = {}
        for seed in seeds:
            ckpt_path = data_dir / name / f"seed_{seed}" / "checkpoint.pt"
            if not ckpt_path.is_file():
                raise SystemExit(f"Missing checkpoint: {ckpt_path}")
            stats = evaluate_checkpoint(ckpt_path, seed, args.episodes)
            seed_stats[str(seed)] = stats
            eval_path = ckpt_path.parent / "eval.json"
            with open(eval_path, "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
            print(
                f"{name:16s} seed {seed}: "
                f"return={stats['mean_return']:.2f} "
                f"len={stats['mean_episode_length']:.1f} "
                f"entropy={stats['mean_policy_entropy']:.3f}"
            )
        summary["experiments"][name] = {
            "seeds": seed_stats,
            **aggregate_seed_stats(seed_stats),
        }
        agg = summary["experiments"][name]
        print(
            f"  -> {name}: {agg['mean_return']:.2f} ± "
            f"{agg['std_return_across_seeds']:.2f}"
        )

    if not args.no_random_baseline:
        random_stats = {}
        for seed in seeds:
            random_stats[str(seed)] = evaluate_random(seed, args.episodes)
        summary["random"] = {
            "seeds": random_stats,
            **aggregate_seed_stats(random_stats),
        }
        print(
            f"random           : {summary['random']['mean_return']:.2f} ± "
            f"{summary['random']['std_return_across_seeds']:.2f}"
        )

    out_path = data_dir / "summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
