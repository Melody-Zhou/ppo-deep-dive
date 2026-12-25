"""Generate figures for CartPole PPO ablation experiments.

读取 scripts/run_experiments.py 生成的实验日志，输出：
- return_curves.png
- training_diagnostics.png
- final_behavior.png
- evaluation_trajectories.png

默认读取 experiments/final，并输出到 experiments/final/figures；
可通过 --data-dir、--out-dir 和 --seeds 指定其他实验目录、输出目录和 seed。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ppo.ppo_cartpole import PolicyNet, make_env  # noqa: E402

EXPERIMENTS = [
    "random",
    "baseline",
    "no_clip",
    "entropy_0",
    "epochs_1",
    "epochs_10",
    "adv_mode_return",
    "raw_return",
    "gae_lambda_0",
    "gae_lambda_1",
    "value_target_mc",
]

DISPLAY_NAMES = {
    "random": "Random",
    "baseline": "PPO baseline",
    "no_clip": "w/o clip",
    "entropy_0": "w/o entropy bonus",
    "epochs_1": "epochs = 1",
    "epochs_10": "epochs = 10",
    "adv_mode_return": "MC advantage",
    "raw_return": "raw return",
    "gae_lambda_0": "GAE λ = 0",
    "gae_lambda_1": "GAE λ = 1",
    "value_target_mc": "MC value target",
}

COLORS = {
    "random": "#777777",
    "baseline": "#111111",
    "no_clip": "#D55E00",
    "entropy_0": "#009E73",
    "epochs_1": "#0072B2",
    "epochs_10": "#56B4E9",
    "adv_mode_return": "#CC79A7",
    "raw_return": "#E69F00",
    "gae_lambda_0": "#8C564B",
    "gae_lambda_1": "#9467BD",
    "value_target_mc": "#17BECF",
}

PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}


def missing_file(path: Path) -> None:
    raise SystemExit(
        f"Missing required experiment file: {path}\n"
        "Run scripts/run_experiments.py first, or pass the correct --data-dir/--seeds."
    )


def discover_seeds(data_dir: Path) -> list[int]:
    if not data_dir.is_dir():
        raise SystemExit(f"Data directory does not exist: {data_dir}")
    missing = [name for name in EXPERIMENTS if not (data_dir / name).is_dir()]
    if missing:
        raise SystemExit(
            f"Missing experiment directories under {data_dir}: {', '.join(missing)}\n"
            "Run scripts/run_experiments.py first, or pass the correct --data-dir."
        )

    seed_sets: list[set[int]] = []
    for name in EXPERIMENTS:
        seeds = set()
        for path in (data_dir / name).glob("seed_*"):
            suffix = path.name.removeprefix("seed_")
            if suffix.isdigit():
                seeds.add(int(suffix))
        seed_sets.append(seeds)
    common = set.intersection(*seed_sets) if seed_sets else set()
    if not common:
        raise SystemExit(f"No common seed_* directories found under {data_dir}")
    return sorted(common)


def parse_seeds(raw: str) -> list[int]:
    try:
        seeds = [int(item) for item in raw.split(",") if item.strip()]
    except ValueError as exc:
        raise SystemExit(f"--seeds must be comma-separated integers: {raw!r}") from exc
    if not seeds:
        raise SystemExit("No seeds provided")
    return seeds


def validate_seeds(data_dir: Path, seeds: list[int]) -> None:
    for name in EXPERIMENTS:
        for seed in seeds:
            if name == "random":
                path = data_dir / name / f"seed_{seed}" / "eval.json"
            else:
                path = data_dir / name / f"seed_{seed}" / "history.json"
            if not path.is_file():
                missing_file(path)


def load_history(data_dir: Path, name: str, seed: int) -> dict:
    path = data_dir / name / f"seed_{seed}" / "history.json"
    if not path.is_file():
        missing_file(path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def eval_curve(data_dir: Path, seeds: list[int], name: str, key: str = "mean_return"):
    histories = [load_history(data_dir, name, seed) for seed in seeds]
    steps = np.array([e["timesteps"] for e in histories[0]["evals"]]) / 1000.0
    values = np.array([[e[key] for e in h["evals"]] for h in histories], dtype=float)
    return steps, values.mean(axis=0), values.std(axis=0)


def update_curve(data_dir: Path, seeds: list[int], name: str, key: str):
    histories = [load_history(data_dir, name, seed) for seed in seeds]
    steps = np.array([u["timesteps"] for u in histories[0]["updates"]]) / 1000.0
    values = np.array([[u[key] for u in h["updates"]] for h in histories], dtype=float)
    return steps, values.mean(axis=0), values.std(axis=0)


def final_eval_values(data_dir: Path, seeds: list[int], name: str):
    if name == "random":
        rows = []
        for seed in seeds:
            path = data_dir / "random" / f"seed_{seed}" / "eval.json"
            if not path.is_file():
                missing_file(path)
            with open(path, encoding="utf-8") as f:
                rows.append(json.load(f))
        return rows
    return [load_history(data_dir, name, seed)["evals"][-1] for seed in seeds]


def style_axis(ax, title: str | None = None):
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    ax.tick_params(direction="out", length=3)


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(values)]


def plot_curve_panel(ax, data_dir: Path, seeds: list[int], names: list[str], random_return: float):
    max_step = 0.0
    max_value = 0.0
    for name in names:
        steps, mean, std = eval_curve(data_dir, seeds, name)
        max_step = max(max_step, float(steps.max()))
        max_value = max(max_value, float((mean + std).max()))
        lw = 2.0 if name == "baseline" else 1.4
        ax.plot(
            steps,
            mean,
            label=DISPLAY_NAMES[name],
            color=COLORS[name],
            linewidth=lw,
            marker="o",
            markersize=3,
        )
        ax.fill_between(steps, mean - std, mean + std, color=COLORS[name], alpha=0.14, linewidth=0)
    ax.axhline(
        random_return,
        color=COLORS["random"],
        linestyle="--",
        linewidth=1.0,
        label="Random policy",
    )
    ax.set_xlabel("Environment steps (×10³)")
    ax.set_ylabel("Evaluation return")
    ax.set_ylim(0, max(530.0, max_value * 1.05))
    ax.set_xlim(0, max_step)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
    )


def make_return_curves(data_dir: Path, seeds: list[int], out_dir: Path, random_return: float):
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), sharey=True)

        plot_curve_panel(
            axes[0],
            data_dir,
            seeds,
            ["baseline", "no_clip", "entropy_0", "epochs_1", "epochs_10"],
            random_return,
        )
        style_axis(axes[0], "(a) PPO update components")

        plot_curve_panel(
            axes[1],
            data_dir,
            seeds,
            [
                "baseline",
                "adv_mode_return",
                "raw_return",
                "gae_lambda_0",
                "gae_lambda_1",
                "value_target_mc",
            ],
            random_return,
        )
        style_axis(axes[1], "(b) Advantage and value targets")

        fig.tight_layout()
        fig.savefig(out_dir / "return_curves.png")
        plt.close(fig)


def make_diagnostics(data_dir: Path, seeds: list[int], out_dir: Path):
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0))

        axis_specs = [
            (
                axes[0, 0],
                "entropy",
                "Policy entropy",
                ["baseline", "no_clip", "entropy_0", "epochs_10", "raw_return", "gae_lambda_0"],
                "(a) Policy entropy",
                False,
                1e-5,
            ),
            (
                axes[0, 1],
                "approx_kl",
                "Approximate KL",
                ["baseline", "no_clip", "raw_return", "gae_lambda_0", "value_target_mc"],
                "(b) Approximate KL (log scale)",
                True,
                1e-5,
            ),
            (
                axes[1, 0],
                "clip_fraction",
                "Clip fraction",
                ["baseline", "no_clip", "raw_return", "gae_lambda_0", "value_target_mc"],
                "(c) Clip fraction",
                False,
                1e-5,
            ),
            (
                axes[1, 1],
                "v_loss",
                "Value loss",
                ["baseline", "epochs_1", "gae_lambda_0", "value_target_mc"],
                "(d) Value loss (log scale)",
                True,
                1e-6,
            ),
        ]

        window = 9
        for ax, key, ylabel, names, title, log_y, floor in axis_specs:
            max_step = 0.0
            for name in names:
                steps, mean, std = update_curve(data_dir, seeds, name, key)
                max_step = max(max_step, float(steps.max()))
                mean = moving_average(np.maximum(mean, floor), window)
                std = moving_average(np.maximum(std, 0.0), window)
                lw = 1.8 if name == "baseline" else 1.2
                ax.plot(
                    steps,
                    mean,
                    label=DISPLAY_NAMES[name],
                    color=COLORS[name],
                    linewidth=lw,
                )
                if not log_y:
                    low = np.maximum(mean - std, 0.0)
                    ax.fill_between(
                        steps,
                        low,
                        mean + std,
                        color=COLORS[name],
                        alpha=0.13,
                        linewidth=0,
                    )
            if log_y:
                ax.set_yscale("log")
            ax.set_xlabel("Environment steps (×10³)")
            ax.set_ylabel(ylabel)
            ax.set_xlim(0, max_step)
            style_axis(ax, title)
            ax.legend(frameon=False, loc="best", ncol=2)

        fig.tight_layout()
        fig.savefig(out_dir / "training_diagnostics.png")
        plt.close(fig)


def make_behavior(data_dir: Path, seeds: list[int], out_dir: Path):
    rows = []
    for name in EXPERIMENTS:
        evals = final_eval_values(data_dir, seeds, name)
        returns = np.array([e["mean_return"] for e in evals], dtype=float)
        left_props = np.array([e["action_proportions"][0] for e in evals], dtype=float)
        right_props = np.array([e["action_proportions"][1] for e in evals], dtype=float)
        lengths = np.array([e["mean_episode_length"] for e in evals], dtype=float)
        rows.append(
            {
                "name": name,
                "returns": returns,
                "mean_return": returns.mean(),
                "std_return": returns.std(),
                "left": left_props.mean(),
                "left_std": left_props.std(),
                "right": right_props.mean(),
                "right_std": right_props.std(),
                "mean_length": lengths.mean(),
                "std_length": lengths.std(),
            }
        )

    order = sorted(rows, key=lambda r: r["mean_return"])
    y = np.arange(len(order))
    labels = [DISPLAY_NAMES[r["name"]] for r in order]
    max_return = max(float(r["mean_return"] + r["std_return"]) for r in order)

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

        ax = axes[0]
        for idx, row in enumerate(order):
            color = COLORS[row["name"]]
            ax.barh(
                idx,
                row["mean_return"],
                height=0.62,
                color=color,
                alpha=0.78,
                edgecolor="none",
            )
            ax.errorbar(
                row["mean_return"],
                idx,
                xerr=row["std_return"],
                fmt="none",
                ecolor="#333333",
                elinewidth=1.0,
                capsize=2.5,
            )
            jitter = np.linspace(-0.12, 0.12, len(seeds)) if len(seeds) > 1 else np.array([0.0])
            ax.scatter(
                row["returns"],
                idx + jitter[: len(row["returns"])],
                s=14,
                color="#222222",
                zorder=3,
                alpha=0.85,
            )
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlim(0, max(520.0, max_return * 1.05))
        ax.set_xlabel(f"Final evaluation return (mean ± std, n={len(seeds)} seeds)")
        style_axis(ax, "(a) Final performance")

        ax = axes[1]
        for idx, row in enumerate(order):
            ax.barh(
                idx,
                row["left"],
                height=0.62,
                color="#4C72B0",
                alpha=0.82,
                label="Left action (0)" if idx == 0 else None,
            )
            ax.barh(
                idx,
                row["right"],
                left=row["left"],
                height=0.62,
                color="#DD8452",
                alpha=0.82,
                label="Right action (1)" if idx == 0 else None,
            )
        ax.axvline(0.5, color="#333333", linestyle="--", linewidth=0.8)
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Final evaluation action proportion")
        style_axis(ax, "(b) Action distribution")
        ax.legend(frameon=False, loc="lower center", ncol=2)

        fig.tight_layout()
        fig.savefig(out_dir / "final_behavior.png")
        plt.close(fig)


def rollout_checkpoint(data_dir: Path, name: str, seed: int, env_seed: int = 0):
    ckpt_path = data_dir / name / f"seed_{seed}" / "checkpoint.pt"
    if not ckpt_path.is_file():
        missing_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    policy = PolicyNet(
        obs_dim=ckpt.get("obs_dim", 4),
        n_actions=ckpt.get("n_actions", 2),
    )
    policy.load_state_dict(ckpt["policy"])
    policy.eval()
    env = make_env(cfg.get("env_id", "CartPole-v1"), env_seed, cfg.get("max_episode_steps"))
    obs, _ = env.reset(seed=env_seed)
    xs, thetas = [float(obs[0])], [float(np.degrees(obs[2]))]
    while True:
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            action = int(torch.argmax(policy(obs_t), dim=-1).item())
        obs, reward, terminated, truncated, _ = env.step(action)
        xs.append(float(obs[0]))
        thetas.append(float(np.degrees(obs[2])))
        if terminated or truncated:
            break
    env.close()
    return np.array(xs), np.array(thetas)


def make_trajectories(data_dir: Path, seeds: list[int], out_dir: Path):
    first_seed = seeds[0]
    no_clip_seed = 2 if 2 in seeds else seeds[-1]
    cases = [
        ("baseline", first_seed, f"PPO baseline (seed {first_seed})", COLORS["baseline"]),
        ("raw_return", first_seed, f"raw return (seed {first_seed})", COLORS["raw_return"]),
        ("epochs_1", first_seed, f"epochs = 1 (seed {first_seed})", COLORS["epochs_1"]),
        ("no_clip", no_clip_seed, f"w/o clip (seed {no_clip_seed})", COLORS["no_clip"]),
    ]
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharex=True)
        max_step = 0
        for name, seed, label, color in cases:
            xs, thetas = rollout_checkpoint(data_dir, name, seed, env_seed=0)
            max_step = max(max_step, len(xs) - 1)
            steps = np.arange(len(xs))
            axes[0].plot(steps, xs, label=label, color=color, linewidth=1.6)
            axes[1].plot(steps, thetas, label=label, color=color, linewidth=1.6)
            print(f"trajectory {name} seed={seed}: length={len(xs)-1}")

        axes[0].axhline(2.4, color="#555555", linestyle="--", linewidth=0.9, label="Track limit ±2.4")
        axes[0].axhline(-2.4, color="#555555", linestyle="--", linewidth=0.9)
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("Cart position $x$")
        axes[0].set_xlim(0, max_step)
        style_axis(axes[0], "(a) Cart position")
        axes[0].legend(frameon=False, loc="best", ncol=1)

        axes[1].axhline(12.0, color="#555555", linestyle="--", linewidth=0.9, label="Pole limit ±12°")
        axes[1].axhline(-12.0, color="#555555", linestyle="--", linewidth=0.9)
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("Pole angle θ (degree)")
        axes[1].set_xlim(0, max_step)
        style_axis(axes[1], "(b) Pole angle")
        axes[1].legend(frameon=False, loc="best", ncol=1)

        fig.tight_layout()
        fig.savefig(out_dir / "evaluation_trajectories.png")
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot CartPole PPO experiment results")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Experiment output directory (default: experiments/final)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for figures (default: <data-dir>/figures)",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated seeds to plot (default: common seeds found in data-dir)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir if args.data_dir is not None else ROOT / "experiments" / "final"
    out_dir = args.out_dir if args.out_dir is not None else data_dir / "figures"
    seeds = parse_seeds(args.seeds) if args.seeds else discover_seeds(data_dir)
    validate_seeds(data_dir, seeds)
    out_dir.mkdir(parents=True, exist_ok=True)

    random_rows = final_eval_values(data_dir, seeds, "random")
    random_return = float(np.mean([r["mean_return"] for r in random_rows]))
    make_return_curves(data_dir, seeds, out_dir, random_return)
    make_diagnostics(data_dir, seeds, out_dir)
    make_behavior(data_dir, seeds, out_dir)
    make_trajectories(data_dir, seeds, out_dir)
    print(f"saved figures to {out_dir}")


if __name__ == "__main__":
    main()
