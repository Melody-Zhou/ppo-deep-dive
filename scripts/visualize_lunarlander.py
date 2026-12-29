"""Load a trained LunarLander checkpoint and render an evaluation episode to GIF.

训练与可视化分离：train() 只负责训练并保存 checkpoint；本脚本加载 checkpoint，
运行一局评估并把环境帧保存成 GIF，方便观察登月舱的着陆、悬停或坠毁行为。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ppo.core.envs import make_env  # noqa: E402
from ppo.core.models import PolicyNet  # noqa: E402


def load_policy(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    policy = PolicyNet(
        obs_dim=checkpoint.get("obs_dim", 8),
        n_actions=checkpoint.get("n_actions", 4),
    ).to(device)
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    return policy, config


def select_action(policy, obs, device: str, sample: bool, env) -> int:
    if policy is None:
        return int(env.action_space.sample())

    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
    with torch.no_grad():
        logits = policy(obs_t)
        if sample:
            return int(Categorical(logits=logits).sample().item())
        return int(torch.argmax(logits, dim=-1).item())


def render_episode(
    policy,
    env_id: str,
    seed: int,
    device: str,
    max_episode_steps: Optional[int],
    sample: bool,
    frame_stride: int,
):
    env = make_env(env_id, seed, max_episode_steps, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames: list[np.ndarray] = []
    actions: list[int] = []
    ep_return = 0.0

    initial_frame = env.render()
    if initial_frame is not None:
        frames.append(initial_frame)

    while True:
        action = select_action(policy, obs, device, sample, env)
        actions.append(action)
        obs, reward, terminated, truncated, _ = env.step(action)
        ep_return += float(reward)

        step = len(actions)
        if step % max(frame_stride, 1) == 0 or terminated or truncated:
            frame = env.render()
            if frame is not None:
                frames.append(frame)

        if terminated or truncated:
            break

    env.close()
    return frames, actions, ep_return


def save_gif(frames: list[np.ndarray], output: str, duration_ms: int, scale: float) -> None:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images = []
    for frame in frames:
        image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
        if scale != 1.0:
            width = max(1, int(image.width * scale))
            height = max(1, int(image.height * scale))
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        images.append(image)
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a LunarLander evaluation episode to GIF")
    parser.add_argument("--checkpoint", type=str, default=None, help="训练保存的 checkpoint.pt")
    parser.add_argument("--random", action="store_true", help="渲染均匀随机策略")
    parser.add_argument("--env-id", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--output", type=str, default="lunarlander_eval.gif")
    parser.add_argument("--frame-stride", type=int, default=2, help="每隔多少步保存一帧")
    parser.add_argument("--frame-duration-ms", type=int, default=40, help="GIF 每帧持续时间（毫秒）")
    parser.add_argument("--scale", type=float, default=1.0, help="GIF 缩放比例")
    parser.add_argument("--sample", action="store_true", help="按策略分布采样动作，默认 argmax")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint is None and not args.random:
        raise SystemExit("请指定 --checkpoint，或使用 --random 渲染随机策略")
    if args.checkpoint is not None and args.random:
        raise SystemExit("--checkpoint 和 --random 不能同时使用")

    config: dict = {}
    policy = None
    if args.checkpoint is not None:
        policy, config = load_policy(args.checkpoint, args.device)

    env_id = args.env_id or config.get("env_id", "LunarLander-v3")
    max_episode_steps = (
        args.max_episode_steps
        if args.max_episode_steps is not None
        else config.get("max_episode_steps")
    )

    frames, actions, ep_return = render_episode(
        policy,
        env_id,
        args.seed,
        args.device,
        max_episode_steps,
        sample=args.sample or args.random,
        frame_stride=args.frame_stride,
    )
    save_gif(frames, args.output, args.frame_duration_ms, args.scale)

    action_counts = np.bincount(actions).tolist()
    print(
        f"episode_return={ep_return:.2f} "
        f"length={len(actions)} "
        f"actions={action_counts} "
        f"gif={args.output}"
    )


if __name__ == "__main__":
    main()
