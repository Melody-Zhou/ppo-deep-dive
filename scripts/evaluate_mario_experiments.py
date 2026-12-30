"""Evaluate Super Mario Bros. experiment checkpoints and summarize behavior.

For each checkpoint:
- deterministic argmax evaluation (default 1 episode) for World 1-1 clear;
- sampled policy evaluation (default 20 episodes) for pass rate and behavior.

Writes each seed's eval.json and a top-level summary.json.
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

from ppo.core.cnn import CNNPolicyNet, SharedCNNNet  # noqa: E402
from ppo.core.evaluate import evaluate_policy  # noqa: E402
from ppo.mario.envs import (  # noqa: E402
    ENV_ID,
    get_action_meanings,
    make_mario_env_from_config,
)
from ppo.mario.wrappers import mario_episode_metrics  # noqa: E402

DEFAULT_EXPERIMENTS = [
    "baseline",
    "no_frame_stack",
    "no_reward_shaping",
]


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_seeds(raw: str) -> list[int]:
    try:
        seeds = [int(item) for item in parse_csv(raw)]
    except ValueError as exc:
        raise SystemExit(f"--seeds must be comma-separated integers: {raw!r}") from exc
    if not seeds:
        raise SystemExit("No seeds provided")
    return list(dict.fromkeys(seeds))


def metric_mean(result: dict, key: str) -> float:
    return float(
        result.get("custom_metrics", {}).get(key, {}).get("mean", 0.0)
    )


def load_policy_from_checkpoint(checkpoint_path: Path, device: str = "cpu"):
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    obs_shape = tuple(checkpoint["obs_shape"])
    n_actions = int(checkpoint["n_actions"])
    model_type = checkpoint.get("model_type")
    if model_type == "shared_cnn" or (
        model_type is None and "shared" in checkpoint
    ):
        policy = SharedCNNNet(obs_shape=obs_shape, n_actions=n_actions).to(device)
        policy.load_state_dict(checkpoint["shared"])
    elif model_type == "cnn" or (
        model_type is None and "policy" in checkpoint
    ):
        policy = CNNPolicyNet(obs_shape=obs_shape, n_actions=n_actions).to(device)
        policy.load_state_dict(checkpoint["policy"])
    else:
        raise ValueError(f"Unsupported Mario checkpoint model_type: {model_type!r}")
    policy.eval()
    return policy, checkpoint.get("config", {})


def evaluate_checkpoint(
    checkpoint_path: Path,
    seed: int,
    deterministic_episodes: int = 1,
    sampled_episodes: int = 20,
    device: str = "cpu",
) -> tuple[dict, dict]:
    """Evaluate one checkpoint and return ``(eval_result, config)``."""
    policy, config = load_policy_from_checkpoint(checkpoint_path, device)
    env_factory = lambda: make_mario_env_from_config(config, render_mode=None)

    torch.manual_seed(seed)
    deterministic = evaluate_policy(
        policy,
        env_factory,
        seed=seed,
        episodes=deterministic_episodes,
        device=device,
        deterministic=True,
        metric_fn=mario_episode_metrics,
    )
    torch.manual_seed(seed)
    sampled = evaluate_policy(
        policy,
        env_factory,
        seed=seed,
        episodes=sampled_episodes,
        device=device,
        deterministic=False,
        metric_fn=mario_episode_metrics,
    )
    eval_result = {"seed": seed, "deterministic": deterministic, "sampled": sampled}
    return eval_result, config


def check_checkpoint_config(
    config: dict,
    checkpoint_path: Path,
    env_id: str,
    action_set: str,
) -> None:
    """Ensure a checkpoint matches the env/action metadata of earlier ones."""
    ckpt_env_id = config.get("env_id", ENV_ID)
    if ckpt_env_id != env_id:
        raise SystemExit(
            f"Checkpoint {checkpoint_path} has env_id={ckpt_env_id!r}, "
            f"expected {env_id!r} from the first evaluated checkpoint; "
            "cannot aggregate mismatched environments"
        )
    ckpt_action_set = config.get("action_set", "SIMPLE_MOVEMENT")
    if ckpt_action_set != action_set:
        raise SystemExit(
            f"Checkpoint {checkpoint_path} has action_set={ckpt_action_set!r}, "
            f"expected {action_set!r} from the first evaluated checkpoint; "
            "cannot aggregate mismatched action sets"
        )


def summarize_seed(eval_result: dict) -> dict:
    det = eval_result["deterministic"]
    samp = eval_result["sampled"]
    return {
        "seed": eval_result["seed"],
        "deterministic": {
            "completed": bool(metric_mean(det, "flag_get") >= 1.0),
            "flag_get": metric_mean(det, "flag_get"),
            "max_x_pos": metric_mean(det, "max_x_pos"),
            "raw_return": metric_mean(det, "raw_return"),
            "mean_return": det["mean_return"],
            "mean_episode_length": det["mean_episode_length"],
            "stuck": metric_mean(det, "stuck"),
            "action_proportions": det["action_proportions"],
        },
        "sampled": {
            "pass_rate": metric_mean(samp, "flag_get"),
            "mean_max_x_pos": metric_mean(samp, "max_x_pos"),
            "mean_raw_return": metric_mean(samp, "raw_return"),
            "mean_return": samp["mean_return"],
            "mean_episode_length": samp["mean_episode_length"],
            "stuck_rate": metric_mean(samp, "stuck"),
            "action_proportions": samp["action_proportions"],
        },
    }


def aggregate_seed_stats(seed_stats: dict) -> dict:
    rows = list(seed_stats.values())
    if not rows:
        raise ValueError("Cannot aggregate empty seed_stats")
    det = [row["deterministic"] for row in rows]
    samp = [row["sampled"] for row in rows]
    action_props = np.array(
        [row["action_proportions"] for row in samp], dtype=float
    )
    return {
        "num_seeds": len(rows),
        "deterministic_completion_rate": float(
            np.mean([1.0 if row["completed"] else 0.0 for row in det])
        ),
        "deterministic_all_completed": bool(all(row["completed"] for row in det)),
        "deterministic_mean_max_x_pos": float(
            np.mean([row["max_x_pos"] for row in det])
        ),
        "deterministic_mean_raw_return": float(
            np.mean([row["raw_return"] for row in det])
        ),
        "sampled_pass_rate_mean": float(
            np.mean([row["pass_rate"] for row in samp])
        ),
        "sampled_pass_rate_std": float(
            np.std([row["pass_rate"] for row in samp])
        ),
        "sampled_mean_max_x_pos": float(
            np.mean([row["mean_max_x_pos"] for row in samp])
        ),
        "sampled_mean_raw_return": float(
            np.mean([row["mean_raw_return"] for row in samp])
        ),
        "sampled_mean_episode_length": float(
            np.mean([row["mean_episode_length"] for row in samp])
        ),
        "action_proportions_mean": action_props.mean(axis=0).tolist(),
        "action_proportions_std": action_props.std(axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Super Mario Bros. checkpoints"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(ROOT / "experiments" / "mario_final"),
    )
    parser.add_argument(
        "--experiments", type=str, default=",".join(DEFAULT_EXPERIMENTS)
    )
    parser.add_argument("--seeds", type=str, default="1,2,3")
    parser.add_argument("--deterministic-episodes", type=int, default=1)
    parser.add_argument("--sampled-episodes", type=int, default=20)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    if args.deterministic_episodes <= 0:
        raise SystemExit("--deterministic-episodes must be a positive integer")
    if args.sampled_episodes <= 0:
        raise SystemExit("--sampled-episodes must be a positive integer")
    experiments = list(dict.fromkeys(parse_csv(args.experiments)))
    if not experiments:
        raise SystemExit("No experiments provided")
    seeds = parse_seeds(args.seeds)

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir

    first_config = None
    summary: dict = {
        "deterministic_episodes": args.deterministic_episodes,
        "sampled_episodes": args.sampled_episodes,
        "experiments": {},
    }

    for name in experiments:
        seed_stats = {}
        for seed in seeds:
            ckpt_path = data_dir / name / f"seed_{seed}" / "checkpoint.pt"
            if not ckpt_path.is_file():
                raise SystemExit(f"Missing checkpoint: {ckpt_path}")
            eval_result, config = evaluate_checkpoint(
                ckpt_path,
                seed,
                deterministic_episodes=args.deterministic_episodes,
                sampled_episodes=args.sampled_episodes,
                device=args.device,
            )
            if first_config is None:
                first_config = config
                summary["env_id"] = config.get("env_id", ENV_ID)
                summary["action_set"] = config.get("action_set", "SIMPLE_MOVEMENT")
                summary["action_meanings"] = get_action_meanings(
                    summary["action_set"]
                )
            else:
                check_checkpoint_config(
                    config,
                    ckpt_path,
                    env_id=summary["env_id"],
                    action_set=summary["action_set"],
                )
            eval_path = ckpt_path.parent / "eval.json"
            with open(eval_path, "w", encoding="utf-8") as f:
                json.dump(eval_result, f, indent=2, ensure_ascii=False)
            seed_entry = summarize_seed(eval_result)
            seed_stats[str(seed)] = seed_entry
            det = seed_entry["deterministic"]
            samp = seed_entry["sampled"]
            print(
                f"{name:18s} seed {seed}: "
                f"flag_get={det['flag_get']:.2f} "
                f"completed={det['completed']} "
                f"det_x={det['max_x_pos']:.0f} "
                f"sampled_pass={samp['pass_rate']:.2f} "
                f"sampled_x={samp['mean_max_x_pos']:.0f}"
            )
        summary["experiments"][name] = {
            "seeds": seed_stats,
            **aggregate_seed_stats(seed_stats),
        }
        agg = summary["experiments"][name]
        print(
            f"  -> {name}: det_completion="
            f"{agg['deterministic_completion_rate']:.2f} "
            f"sampled_pass={agg['sampled_pass_rate_mean']:.2f} ± "
            f"{agg['sampled_pass_rate_std']:.2f}"
        )

    out_path = data_dir / "summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
