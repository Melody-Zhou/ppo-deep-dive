"""Generate figures for LunarLander PPO experiments.

读取 experiments/lunarlander_final 下的 history.json / summary.json，输出：
- return_curves.png
- training_diagnostics.png
- behavior_summary.png

默认读取 experiments/lunarlander_final，并输出到 experiments/lunarlander_final/figures；
可通过 --data-dir、--out-dir、--experiments 和 --seeds 覆盖。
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
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPERIMENTS = [
    "baseline",
    "single_env",
    "wrong_final_obs",
    "no_norm_adv",
    "no_anneal_lr",
]

DISPLAY_NAMES = {
    "baseline": "PPO baseline",
    "single_env": "single env",
    "wrong_final_obs": "reset-obs bootstrap",
    "no_norm_adv": "w/o adv norm",
    "no_anneal_lr": "w/o LR annealing",
    "target_kl": "target KL",
    "random": "Random policy",
}

COLORS = {
    "baseline": "#0072B2",
    "single_env": "#D55E00",
    "wrong_final_obs": "#009E73",
    "no_norm_adv": "#AA4499",
    "no_anneal_lr": "#E69F00",
    "target_kl": "#CC79A7",
    "random": "#777777",
}

ACTION_NAMES = ["noop", "left", "main", "right"]
ACTION_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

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


def discover_seeds(data_dir: Path, experiments: list[str]) -> list[int]:
    if not data_dir.is_dir():
        raise SystemExit(f"Data directory does not exist: {data_dir}")
    seed_sets: list[set[int]] = []
    for name in experiments:
        exp_dir = data_dir / name
        if not exp_dir.is_dir():
            raise SystemExit(
                f"Missing experiment directory: {exp_dir}\n"
                "Run scripts/run_lunarlander_experiments.py first "
                "or pass the correct --data-dir/--experiments."
            )
        seeds = set()
        for path in exp_dir.glob("seed_*"):
            suffix = path.name.removeprefix("seed_")
            if suffix.isdigit():
                seeds.add(int(suffix))
        seed_sets.append(seeds)
    common = set.intersection(*seed_sets) if seed_sets else set()
    if not common:
        raise SystemExit(f"No common seed_* directories found under {data_dir}")
    return sorted(common)


def load_history(data_dir: Path, name: str, seed: int) -> dict:
    path = data_dir / name / f"seed_{seed}" / "history.json"
    if not path.is_file():
        raise SystemExit(
            f"Missing required experiment file: {path}\n"
            "Run scripts/run_lunarlander_experiments.py first."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _align_seed_series(series_list: list[tuple[np.ndarray, np.ndarray]]):
    """Interpolate seed series onto a shared x grid, then return mean/std."""
    xs = [x for x, _ in series_list]
    x_grid = np.unique(np.concatenate(xs))
    ys = []
    for x, y in series_list:
        ys.append(np.interp(x_grid, x, y, left=y[0], right=y[-1]))
    ys = np.asarray(ys, dtype=float)
    return x_grid, ys.mean(axis=0), ys.std(axis=0)


def eval_curve(data_dir: Path, name: str, seeds: list[int], key: str = "mean_return"):
    series = []
    for seed in seeds:
        history = load_history(data_dir, name, seed)
        evals = history["evals"]
        steps = np.array([e["timesteps"] for e in evals], dtype=float) / 1e6
        values = np.array([e[key] for e in evals], dtype=float)
        series.append((steps, values))
    return _align_seed_series(series)


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(values)]


def update_curve(data_dir: Path, name: str, seeds: list[int], key: str, max_x: float = 2.0):
    series = []
    for seed in seeds:
        history = load_history(data_dir, name, seed)
        updates = history["updates"]
        steps = np.array([u["timesteps"] for u in updates], dtype=float) / 1e6
        values = np.array([u[key] for u in updates], dtype=float)
        window = max(1, len(values) // 120)
        values = moving_average(values, window)
        series.append((steps, values))

    max_steps = max(x.max() for x, _ in series)
    limit = min(max_x, max_steps) if max_x > 0 else max_steps
    grid = np.linspace(0.0, limit, 200)
    ys = []
    for x, y in series:
        ys.append(np.interp(grid, x, y, left=y[0], right=y[-1]))
    ys = np.asarray(ys, dtype=float)
    return grid, ys.mean(axis=0), ys.std(axis=0)


def style_axis(ax, title: str | None = None):
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    ax.tick_params(direction="out", length=3)


def load_summary(data_dir: Path, experiments: list[str], seeds: list[int]) -> dict:
    path = data_dir / "summary.json"
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        if all(name in summary.get("experiments", {}) for name in experiments):
            return summary
    # Fallback: use final training evaluations from history.json.
    fallback = {"episodes": 50, "experiments": {}, "random": None}
    for name in experiments:
        seed_stats = {}
        for seed in seeds:
            history = load_history(data_dir, name, seed)
            seed_stats[str(seed)] = history["evals"][-1]
        fallback["experiments"][name] = {"seeds": seed_stats}
    return fallback


def behavior_stats(summary: dict, name: str, seeds: list[int]):
    exp = summary["experiments"][name]
    rows = [exp["seeds"][str(seed)] for seed in seeds]
    returns = np.array([r["mean_return"] for r in rows], dtype=float)
    lengths = np.array([r["mean_episode_length"] for r in rows], dtype=float)
    entropies = np.array([r["mean_policy_entropy"] for r in rows], dtype=float)
    actions = np.array([r["action_proportions"] for r in rows], dtype=float)
    return returns, lengths, entropies, actions


def make_return_curves(data_dir: Path, seeds: list[int], experiments: list[str], out_dir: Path):
    summary = load_summary(data_dir, experiments, seeds)
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(7.4, 4.6))
        for name in experiments:
            steps, mean, std = eval_curve(data_dir, name, seeds)
            color = COLORS.get(name, "#555555")
            lw = 2.0 if name == "baseline" else 1.4
            ax.plot(
                steps,
                mean,
                label=DISPLAY_NAMES.get(name, name),
                color=color,
                linewidth=lw,
                marker="o",
                markersize=3.5,
            )
            ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.14, linewidth=0)

        ax.axhline(200.0, color="#888888", linestyle=":", linewidth=1.2, label="Solved threshold (200)")
        random_info = summary.get("random")
        if random_info is not None:
            random_return = random_info.get("mean_return", random_info["seeds"]["1"]["mean_return"])
            ax.axhline(
                random_return,
                color=COLORS["random"],
                linestyle="--",
                linewidth=1.1,
                label="Random policy",
            )

        ax.set_xlabel("Environment steps (×10⁶)")
        ax.set_ylabel("Evaluation return")
        ax.set_xlim(0.0, 2.0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        y_max = max(260.0, ax.get_ylim()[1])
        ax.set_ylim(min(ax.get_ylim()[0], -200.0), y_max)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        style_axis(ax, "LunarLander-v3 evaluation return (3 seeds, mean ± std)")
        fig.savefig(out_dir / "return_curves.png")
        plt.close(fig)


def make_training_diagnostics(data_dir: Path, seeds: list[int], experiments: list[str], out_dir: Path):
    panels = [
        ("v_loss", "Value loss"),
        ("entropy", "Policy entropy"),
        ("explained_variance", "Explained variance"),
        ("approx_kl", "Approx. KL"),
    ]
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.6), sharex=True)
        axes = axes.ravel()
        for ax, (key, title) in zip(axes, panels):
            for name in experiments:
                steps, mean, std = update_curve(data_dir, name, seeds, key)
                color = COLORS.get(name, "#555555")
                lw = 1.8 if name == "baseline" else 1.2
                ax.plot(steps, mean, label=DISPLAY_NAMES.get(name, name), color=color, linewidth=lw)
                ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_xlim(0.0, 2.0)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            if key == "v_loss":
                ax.set_yscale("log")
            if key == "explained_variance":
                ax.set_ylim(-0.1, 1.02)
            ax.set_xlabel("Environment steps (×10⁶)")
            style_axis(ax)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            frameon=False,
            loc="lower center",
            ncol=3,
            bbox_to_anchor=(0.5, -0.02),
        )
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(out_dir / "training_diagnostics.png")
        plt.close(fig)


def make_behavior_summary(data_dir: Path, seeds: list[int], experiments: list[str], out_dir: Path):
    summary = load_summary(data_dir, experiments, seeds)
    stats = {name: behavior_stats(summary, name, seeds) for name in experiments}
    x = np.arange(len(experiments))

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.8))
        for name, ax, ylabel in [
            ("return", axes[0, 0], "Final eval return"),
            ("length", axes[0, 1], "Mean episode length"),
        ]:
            means = []
            stds = []
            for exp in experiments:
                returns, lengths, _, _ = stats[exp]
                values = returns if name == "return" else lengths
                means.append(values.mean())
                stds.append(values.std())
            colors = [COLORS.get(exp, "#555555") for exp in experiments]
            ax.bar(x, means, yerr=stds, capsize=3, color=colors, alpha=0.85, width=0.65)
            for i, exp in enumerate(experiments):
                values = stats[exp][0] if name == "return" else stats[exp][1]
                ax.scatter([i] * len(values), values, color="#222222", s=14, zorder=3, alpha=0.8)
            if name == "return":
                ax.axhline(200.0, color="#888888", linestyle=":", linewidth=1.2)
                ax.set_ylim(0, max(280, max(means) + max(stds) + 30))
            else:
                ax.set_ylim(0, max(500, max(means) + max(stds) + 50))
            ax.set_xticks(x)
            ax.set_xticklabels([DISPLAY_NAMES.get(exp, exp) for exp in experiments], rotation=18, ha="right")
            ax.set_ylabel(ylabel)
            style_axis(ax)

        action_ax = axes[1, 0]
        n_actions = len(ACTION_NAMES)
        width = 0.18
        for action_idx in range(n_actions):
            means = [stats[exp][3][:, action_idx].mean() for exp in experiments]
            stds = [stats[exp][3][:, action_idx].std() for exp in experiments]
            offsets = x + (action_idx - (n_actions - 1) / 2) * width
            action_ax.bar(
                offsets,
                means,
                yerr=stds,
                capsize=2,
                width=width,
                color=ACTION_COLORS[action_idx],
                alpha=0.9,
                label=ACTION_NAMES[action_idx],
            )
        action_ax.set_xticks(x)
        action_ax.set_xticklabels([DISPLAY_NAMES.get(exp, exp) for exp in experiments], rotation=18, ha="right")
        action_ax.set_ylabel("Action proportion")
        action_ax.set_ylim(0, 0.65)
        action_ax.legend(frameon=False, ncol=4, loc="upper right")
        style_axis(action_ax, "Action distribution")

        entropy_ax = axes[1, 1]
        means = [stats[exp][2].mean() for exp in experiments]
        stds = [stats[exp][2].std() for exp in experiments]
        entropy_ax.bar(x, means, yerr=stds, capsize=3, color=[COLORS.get(exp, "#555555") for exp in experiments], alpha=0.85, width=0.65)
        for i, exp in enumerate(experiments):
            values = stats[exp][2]
            entropy_ax.scatter([i] * len(values), values, color="#222222", s=14, zorder=3, alpha=0.8)
        entropy_ax.set_xticks(x)
        entropy_ax.set_xticklabels([DISPLAY_NAMES.get(exp, exp) for exp in experiments], rotation=18, ha="right")
        entropy_ax.set_ylabel("Mean policy entropy")
        entropy_ax.set_ylim(0, 1.5)
        style_axis(entropy_ax)

        fig.tight_layout()
        fig.savefig(out_dir / "behavior_summary.png")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LunarLander experiment figures")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(ROOT / "experiments" / "lunarlander_final"),
    )
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--experiments", type=str, default=",".join(EXPERIMENTS))
    parser.add_argument("--seeds", type=str, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "figures"
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    experiments = parse_csv(args.experiments)
    if not experiments:
        raise SystemExit("No experiments provided")
    seeds = parse_seeds(args.seeds) if args.seeds else discover_seeds(data_dir, experiments)

    make_return_curves(data_dir, seeds, experiments, out_dir)
    make_training_diagnostics(data_dir, seeds, experiments, out_dir)
    make_behavior_summary(data_dir, seeds, experiments, out_dir)
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
