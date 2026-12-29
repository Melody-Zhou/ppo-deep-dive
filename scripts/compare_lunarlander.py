"""Render a side-by-side LunarLander comparison GIF.

左侧为均匀随机策略，右侧为 checkpoint 中的训练策略；两边使用相同环境、相同
评估 seed 和相同抽帧步长，较短的一侧在结束后保持最后一帧，方便直观对比。

运行示例：
    python scripts/compare_lunarlander.py \
      --checkpoint experiments/lunarlander_final/baseline/seed_1/checkpoint.pt \
      --output assets/lunarlander_compare.gif
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from visualize_lunarlander import load_policy, render_episode  # noqa: E402


def load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def resize_frame(frame: np.ndarray, width: int, height: int) -> Image.Image:
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return image


def make_comparison_frames(
    random_frames: list[np.ndarray],
    baseline_frames: list[np.ndarray],
    left_label: str,
    right_label: str,
    scale: float,
) -> list[Image.Image]:
    if not random_frames or not baseline_frames:
        raise SystemExit("Both random and baseline renders must contain at least one frame")

    sample = Image.fromarray(np.asarray(random_frames[0], dtype=np.uint8))
    panel_w = max(1, int(sample.width * scale))
    panel_h = max(1, int(sample.height * scale))
    header_h = max(38, int(panel_h * 0.11))
    gap = 6
    canvas_w = panel_w * 2 + gap
    canvas_h = panel_h + header_h
    n_frames = max(len(random_frames), len(baseline_frames))

    font = load_font(max(14, int(header_h * 0.42)))
    header_bg = (23, 32, 44)
    canvas_bg = (255, 255, 255)
    label_color = (255, 255, 255)
    accent_colors = [(213, 94, 0), (0, 114, 178)]

    padded_random = list(random_frames) + [random_frames[-1]] * (n_frames - len(random_frames))
    padded_baseline = list(baseline_frames) + [baseline_frames[-1]] * (n_frames - len(baseline_frames))

    output: list[Image.Image] = []
    for idx in range(n_frames):
        canvas = Image.new("RGB", (canvas_w, canvas_h), canvas_bg)
        draw = ImageDraw.Draw(canvas)

        # Header bars
        draw.rectangle((0, 0, panel_w - 1, header_h - 1), fill=header_bg)
        draw.rectangle((panel_w + gap, 0, canvas_w - 1, header_h - 1), fill=header_bg)
        draw.rectangle((0, 0, 5, header_h - 1), fill=accent_colors[0])
        draw.rectangle((panel_w + gap, 0, panel_w + gap + 5, header_h - 1), fill=accent_colors[1])

        for label, x_offset in ((left_label, 0), (right_label, panel_w + gap)):
            bbox = draw.textbbox((0, 0), label, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
            x = x_offset + (panel_w - text_w) // 2
            y = (header_h - text_h) // 2 - bbox[1]
            draw.text((x, y), label, font=font, fill=label_color)

        left = resize_frame(padded_random[idx], panel_w, panel_h)
        right = resize_frame(padded_baseline[idx], panel_w, panel_h)
        canvas.paste(left, (0, header_h))
        canvas.paste(right, (panel_w + gap, header_h))
        output.append(canvas)

    return output


def save_gif(frames: list[Image.Image], output: str, duration_ms: int) -> None:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render random vs trained LunarLander policies side by side"
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=str, default="lunarlander_compare.gif")
    parser.add_argument("--frame-stride", type=int, default=4)
    parser.add_argument("--frame-duration-ms", type=int, default=50)
    parser.add_argument("--scale", type=float, default=0.8)
    parser.add_argument("--left-label", type=str, default="Random policy")
    parser.add_argument("--right-label", type=str, default="PPO baseline")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    policy, config = load_policy(args.checkpoint, args.device)
    env_id = config.get("env_id", "LunarLander-v3")
    max_episode_steps = config.get("max_episode_steps")

    random_frames, random_actions, random_return = render_episode(
        None,
        env_id,
        args.seed,
        args.device,
        max_episode_steps,
        sample=True,
        frame_stride=args.frame_stride,
    )
    baseline_frames, baseline_actions, baseline_return = render_episode(
        policy,
        env_id,
        args.seed,
        args.device,
        max_episode_steps,
        sample=False,
        frame_stride=args.frame_stride,
    )

    frames = make_comparison_frames(
        random_frames,
        baseline_frames,
        args.left_label,
        args.right_label,
        args.scale,
    )
    save_gif(frames, args.output, args.frame_duration_ms)
    print(
        f"random: return={random_return:.2f} length={len(random_actions)} | "
        f"baseline: return={baseline_return:.2f} length={len(baseline_actions)} | "
        f"frames={len(frames)} gif={args.output}"
    )


if __name__ == "__main__":
    main()
