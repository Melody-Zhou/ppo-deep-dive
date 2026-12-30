"""Generate figures for Super Mario Bros. PPO experiments.

Reads history.json / summary.json under --data-dir and writes:
- return_curves.png       (evaluation raw return, max x_pos, completion)
- training_diagnostics.png
- behavior_summary.png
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
    "no_frame_stack",
    "no_reward_shaping",
]
DISPLAY_NAMES = {
    "baseline": "PPO baseline",
    "no_frame_stack": "w/o frame stack",
    "no_reward_shaping": "w/o reward shaping",
    "no_norm_adv": "w/o adv norm",
}
COLORS = {
    "baseline": "#0072B2",
    "no_frame_stack": "#D55E00",
    "no_reward_shaping": "#009E73",
    "no_norm_adv": "#AA4499",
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
RERUN_EVALUATE_HINT = (
    "Rerun scripts/evaluate_mario_experiments.py "
    "with matching --experiments/--seeds."
)


def parse_csv(raw: str) -> list[str]:
    seen: set[str] = set()
    items: list[str] = []
    for item in raw.split(","):
        item = item.strip()
        if item and item not in seen:
            seen.add(item)
            items.append(item)
    return items


def parse_seeds(raw: str) -> list[int]:
    try:
        seeds = [int(item) for item in parse_csv(raw)]
    except ValueError as exc:
        raise SystemExit(f"--seeds must be comma-separated integers: {raw!r}") from exc
    if not seeds:
        raise SystemExit("No seeds provided")
    return list(dict.fromkeys(seeds))


def discover_seeds(data_dir: Path, experiments: list[str]) -> list[int]:
    if not data_dir.is_dir():
        raise SystemExit(f"Data directory does not exist: {data_dir}")
    seed_sets: list[set[int]] = []
    for name in experiments:
        exp_dir = data_dir / name
        if not exp_dir.is_dir():
            raise SystemExit(
                f"Missing experiment directory: {exp_dir}\n"
                "Run scripts/run_mario_experiments.py first "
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
            "Run scripts/run_mario_experiments.py first."
        )
    with open(path, encoding="utf-8") as f:
        history = json.load(f)
    if not isinstance(history, dict):
        raise SystemExit(f"Malformed history file (expected JSON object): {path}")
    if not isinstance(history.get("evals"), list) or not history["evals"]:
        raise SystemExit(
            f"History file has no eval entries: {path}\n"
            "Run scripts/run_mario_experiments.py first."
        )
    if not isinstance(history.get("updates"), list) or not history["updates"]:
        raise SystemExit(
            f"History file has no update entries: {path}\n"
            "Run scripts/run_mario_experiments.py first."
        )
    return history


def load_summary(data_dir: Path) -> dict:
    path = data_dir / "summary.json"
    if not path.is_file():
        raise SystemExit(
            f"Missing summary.json: {path}\n"
            "Run scripts/evaluate_mario_experiments.py first."
        )
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    if not isinstance(summary, dict):
        raise SystemExit(f"Malformed summary.json (expected JSON object): {path}")
    return summary


def summary_action_names(summary: dict, experiments: list[str], seeds: list[int]) -> list[str]:
    action_meanings = summary.get("action_meanings")
    if isinstance(action_meanings, list) and action_meanings:
        return [str(name) for name in action_meanings]
    first = summary["experiments"][experiments[0]]["seeds"][str(seeds[0])]
    action_proportions = first["sampled"]["action_proportions"]
    return [f"action {idx}" for idx in range(len(action_proportions))]


def validate_summary(summary: dict, experiments: list[str], seeds: list[int]) -> None:
    summary_experiments = summary.get("experiments")
    if not isinstance(summary_experiments, dict):
        raise SystemExit(
            "Invalid summary.json: missing 'experiments' mapping.\n"
            f"{RERUN_EVALUATE_HINT}"
        )
    missing_experiments = [
        name for name in experiments if name not in summary_experiments
    ]
    if missing_experiments:
        raise SystemExit(
            "summary.json is missing requested experiment(s): "
            f"{', '.join(missing_experiments)}.\n{RERUN_EVALUATE_HINT}"
        )
    rows: list[tuple[str, int, dict]] = []
    for name in experiments:
        exp_entry = summary_experiments[name]
        exp_seeds = exp_entry.get("seeds") if isinstance(exp_entry, dict) else None
        if not isinstance(exp_seeds, dict):
            raise SystemExit(
                f"summary.json has no 'seeds' mapping for experiment {name!r}.\n"
                f"{RERUN_EVALUATE_HINT}"
            )
        missing_seeds = [seed for seed in seeds if str(seed) not in exp_seeds]
        if missing_seeds:
            missing = ", ".join(str(seed) for seed in missing_seeds)
            raise SystemExit(
                f"summary.json is missing seed(s) {missing} for experiment {name!r}.\n"
                f"{RERUN_EVALUATE_HINT}"
            )
        for seed in seeds:
            row = exp_seeds[str(seed)]
            if not isinstance(row, dict):
                raise SystemExit(
                    f"summary.json entry for experiment {name!r}, seed {seed} is invalid.\n"
                    f"{RERUN_EVALUATE_HINT}"
                )
            deterministic = row.get("deterministic")
            sampled = row.get("sampled")
            if not isinstance(deterministic, dict) or not isinstance(sampled, dict):
                raise SystemExit(
                    f"summary.json entry for experiment {name!r}, seed {seed} is missing "
                    f"'deterministic'/'sampled' results.\n{RERUN_EVALUATE_HINT}"
                )
            if "max_x_pos" not in deterministic:
                raise SystemExit(
                    f"summary.json entry for experiment {name!r}, seed {seed} is missing "
                    f"deterministic.max_x_pos.\n{RERUN_EVALUATE_HINT}"
                )
            for key in ("pass_rate", "mean_max_x_pos", "action_proportions"):
                if key not in sampled:
                    raise SystemExit(
                        f"summary.json entry for experiment {name!r}, seed {seed} is missing "
                        f"sampled.{key}.\n{RERUN_EVALUATE_HINT}"
                    )
            if not isinstance(sampled["action_proportions"], list):
                raise SystemExit(
                    f"summary.json entry for experiment {name!r}, seed {seed} has invalid "
                    f"sampled.action_proportions.\n{RERUN_EVALUATE_HINT}"
                )
            rows.append((name, seed, row))
    action_names = summary_action_names(summary, experiments, seeds)
    if not action_names:
        raise SystemExit(
            "summary.json has no action labels or action proportions.\n"
            f"{RERUN_EVALUATE_HINT}"
        )
    expected_actions = len(action_names)
    for name, seed, row in rows:
        found = len(row["sampled"]["action_proportions"])
        if found != expected_actions:
            raise SystemExit(
                f"summary.json action shape mismatch for experiment {name!r}, seed {seed}: "
                f"expected {expected_actions} action proportions, found {found}.\n"
                f"{RERUN_EVALUATE_HINT}"
            )


def _align_seed_series(series_list):
    xs = [x for x, _ in series_list]
    x_grid = np.unique(np.concatenate(xs))
    ys = [
        np.interp(x_grid, x, y, left=y[0], right=y[-1])
        for x, y in series_list
    ]
    ys = np.asarray(ys, dtype=float)
    return x_grid, ys.mean(axis=0), ys.std(axis=0)


def _eval_value(entry: dict, key: str) -> float:
    if key == "mean_return":
        return float(entry.get("mean_return", 0.0))
    return float(
        entry.get("custom_metrics", {}).get(key, {}).get("mean", 0.0)
    )


def eval_curve(data_dir: Path, name: str, seeds: list[int], key: str):
    series = []
    for seed in seeds:
        history = load_history(data_dir, name, seed)
        evals = history["evals"]
        steps = np.array([e["timesteps"] for e in evals], dtype=float) / 1e6
        values = np.array([_eval_value(e, key) for e in evals], dtype=float)
        series.append((steps, values))
    return _align_seed_series(series)


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(values)]


def update_curve(data_dir: Path, name: str, seeds: list[int], key: str):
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
    grid = np.linspace(0.0, max_steps, 200)
    ys = [
        np.interp(grid, x, y, left=y[0], right=y[-1])
        for x, y in series
    ]
    ys = np.asarray(ys, dtype=float)
    return grid, ys.mean(axis=0), ys.std(axis=0)


def style_axis(ax, title: str | None = None):
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    ax.tick_params(direction="out", length=3)


def make_return_curves(data_dir: Path, seeds: list[int], experiments: list[str], out_dir: Path):
    panels = [
        ("raw_return", "Evaluation raw return"),
        ("max_x_pos", "Max x position"),
        ("flag_get", "World 1-1 completion"),
    ]
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
        for ax, (key, title) in zip(axes, panels):
            for name in experiments:
                steps, mean, std = eval_curve(data_dir, name, seeds, key)
                color = COLORS.get(name, "#555555")
                lw = 2.0 if name == "baseline" else 1.4
                ax.plot(
                    steps,
                    mean,
                    label=DISPLAY_NAMES.get(name, name),
                    color=color,
                    linewidth=lw,
                    marker="o",
                    markersize=3.2,
                )
                ax.fill_between(
                    steps,
                    mean - std,
                    mean + std,
                    color=color,
                    alpha=0.14,
                    linewidth=0,
                )
            ax.set_xlabel("Environment steps (×10⁶)")
            ax.set_title(title, loc="left", fontweight="bold")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            if key == "flag_get":
                ax.set_ylim(-0.05, 1.05)
            style_axis(ax)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            frameon=False,
            loc="lower center",
            ncol=2,
            bbox_to_anchor=(0.5, -0.04),
        )
        fig.tight_layout(rect=(0, 0.08, 1, 1))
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
                ax.plot(
                    steps,
                    mean,
                    label=DISPLAY_NAMES.get(name, name),
                    color=color,
                    linewidth=lw,
                )
                ax.fill_between(
                    steps,
                    mean - std,
                    mean + std,
                    color=color,
                    alpha=0.12,
                    linewidth=0,
                )
            ax.set_title(title, loc="left", fontweight="bold")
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
            ncol=2,
            bbox_to_anchor=(0.5, -0.02),
        )
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(out_dir / "training_diagnostics.png")
        plt.close(fig)


def make_behavior_summary(data_dir: Path, seeds: list[int], experiments: list[str], out_dir: Path):
    summary = load_summary(data_dir)
    action_names = summary_action_names(summary, experiments, seeds)
    rows_by_exp = {
        name: [
            summary["experiments"][name]["seeds"][str(seed)]
            for seed in seeds
        ]
        for name in experiments
    }
    x = np.arange(len(experiments))
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.8))
        panels = [
            (
                axes[0, 0],
                "Deterministic max x_pos",
                "Max x position",
                lambda row: row["deterministic"]["max_x_pos"],
                None,
            ),
            (
                axes[0, 1],
                "Sampled World 1-1 pass rate",
                "Pass rate",
                lambda row: row["sampled"]["pass_rate"],
                (0.0, 1.05),
            ),
            (
                axes[1, 0],
                "Sampled mean max x_pos",
                "Max x position",
                lambda row: row["sampled"]["mean_max_x_pos"],
                None,
            ),
        ]
        for ax, title, ylabel, getter, ylim in panels:
            means = []
            stds = []
            values_by_exp = []
            for name in experiments:
                vals = [float(getter(row)) for row in rows_by_exp[name]]
                values_by_exp.append(vals)
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals)))
            colors = [COLORS.get(exp, "#555555") for exp in experiments]
            ax.bar(x, means, yerr=stds, capsize=3, color=colors, alpha=0.85, width=0.65)
            for i, vals in enumerate(values_by_exp):
                ax.scatter([i] * len(vals), vals, color="#222222", s=14, zorder=3, alpha=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(
                [DISPLAY_NAMES.get(exp, exp) for exp in experiments],
                rotation=18,
                ha="right",
            )
            ax.set_ylabel(ylabel)
            if ylim is not None:
                ax.set_ylim(*ylim)
            style_axis(ax, title)

        action_ax = axes[1, 1]
        n_actions = len(action_names)
        width = 0.8 / max(n_actions, 1)
        colormap = plt.get_cmap("tab20" if n_actions > 10 else "tab10")
        action_colors = colormap(np.linspace(0, 1, max(n_actions, 1)))
        for action_idx in range(n_actions):
            means = []
            stds = []
            for name in experiments:
                props = np.array(
                    [row["sampled"]["action_proportions"] for row in rows_by_exp[name]],
                    dtype=float,
                )
                means.append(float(props[:, action_idx].mean()))
                stds.append(float(props[:, action_idx].std()))
            offsets = x + (action_idx - (n_actions - 1) / 2) * width
            action_ax.bar(
                offsets,
                means,
                yerr=stds,
                capsize=2,
                width=width,
                color=action_colors[action_idx],
                alpha=0.9,
                label=action_names[action_idx],
            )
        action_ax.set_xticks(x)
        action_ax.set_xticklabels(
            [DISPLAY_NAMES.get(exp, exp) for exp in experiments],
            rotation=18,
            ha="right",
        )
        action_ax.set_ylabel("Action proportion")
        action_ax.legend(frameon=False, ncol=2, loc="upper right")
        style_axis(action_ax, "Sampled action distribution")

        fig.tight_layout()
        fig.savefig(out_dir / "behavior_summary.png")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Mario experiment figures")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(ROOT / "experiments" / "mario_final"),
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

    experiments = parse_csv(args.experiments)
    if not experiments:
        raise SystemExit("No experiments provided")
    if not data_dir.is_dir():
        raise SystemExit(f"Data directory does not exist: {data_dir}")
    seeds = parse_seeds(args.seeds) if args.seeds else discover_seeds(data_dir, experiments)

    for name in experiments:
        for seed in seeds:
            load_history(data_dir, name, seed)
    summary = load_summary(data_dir)
    validate_summary(summary, experiments, seeds)

    out_dir.mkdir(parents=True, exist_ok=True)
    make_return_curves(data_dir, seeds, experiments, out_dir)
    make_training_diagnostics(data_dir, seeds, experiments, out_dir)
    make_behavior_summary(data_dir, seeds, experiments, out_dir)
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
