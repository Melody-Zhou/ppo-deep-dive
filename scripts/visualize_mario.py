"""Render a Mario checkpoint or uniform random policy to a GIF.

Training and rendering are separated: the checkpoint is loaded here and a
single deterministic or sampled episode is rendered frame by frame.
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

from ppo.core.cnn import CNNPolicyNet, SharedCNNNet  # noqa: E402
from ppo.mario.envs import make_mario_env_from_config  # noqa: E402
from ppo.mario.wrappers import mario_episode_metrics  # noqa: E402


def load_policy(checkpoint_path: str, device: str):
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


def select_action(policy, obs, device: str, sample: bool, env) -> int:
    if policy is None:
        return int(env.action_space.sample())
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = policy(obs_t)
        if sample:
            return int(Categorical(logits=logits).sample().item())
        return int(torch.argmax(logits, dim=-1).item())


def render_episode(
    policy,
    config: dict,
    seed: int,
    device: str,
    max_episode_steps: Optional[int] = None,
    sample: bool = False,
    frame_stride: int = 4,
):
    """Render one episode; max_episode_steps counts raw env steps before frame skip."""
    env = make_mario_env_from_config(
        config,
        render_mode="rgb_array",
        max_episode_steps=max_episode_steps,
    )
    try:
        n_actions = int(env.action_space.n)
        torch.manual_seed(seed)
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        frames: list[np.ndarray] = []
        actions: list[int] = []
        infos: list[dict] = []
        episode_return = 0.0

        initial_frame = env.render()
        if initial_frame is not None:
            # NESEnv.render() returns a shared zero-copy screen buffer; snapshot it.
            frames.append(np.array(initial_frame, dtype=np.uint8, copy=True))

        while True:
            action = select_action(policy, obs, device, sample, env)
            actions.append(action)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            infos.append(info)
            step = len(actions)
            if step % max(frame_stride, 1) == 0 or terminated or truncated:
                frame = env.render()
                if frame is not None:
                    frames.append(np.array(frame, dtype=np.uint8, copy=True))
            if terminated or truncated:
                break
    finally:
        env.close()

    metrics = mario_episode_metrics(infos)
    stats = {
        "return": float(episode_return),
        "length": int(len(actions)),
        "n_actions": n_actions,
        **metrics,
    }
    return frames, actions, stats


def save_gif(frames: list[np.ndarray], output: str, duration_ms: int, scale: float) -> None:
    if not frames:
        raise ValueError("No frames rendered")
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
    parser = argparse.ArgumentParser(description="Render a Mario evaluation episode to GIF")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=None,
        help="Episode limit in raw env steps (before frame_skip/action repeat)",
    )
    parser.add_argument("--output", type=str, default="mario_eval.gif")
    parser.add_argument("--frame-stride", type=int, default=4)
    parser.add_argument("--frame-duration-ms", type=int, default=50)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint is None and not args.random:
        raise SystemExit("Specify --checkpoint or use --random")
    if args.checkpoint is not None and args.random:
        raise SystemExit("--checkpoint and --random are mutually exclusive")

    config: dict = {}
    policy = None
    if args.checkpoint is not None:
        policy, config = load_policy(args.checkpoint, args.device)

    frames, actions, stats = render_episode(
        policy,
        config,
        args.seed,
        args.device,
        max_episode_steps=args.max_episode_steps,
        sample=args.sample or args.random,
        frame_stride=args.frame_stride,
    )
    save_gif(frames, args.output, args.frame_duration_ms, args.scale)
    n_actions = stats.get("n_actions", 7)
    print(
        f"return={stats['return']:.2f} "
        f"raw_return={stats['raw_return']:.2f} "
        f"length={stats['length']} "
        f"flag_get={stats['flag_get']:.0f} "
        f"max_x={stats['max_x_pos']:.0f} "
        f"actions={np.bincount(actions, minlength=n_actions).tolist()} "
        f"gif={args.output}"
    )


if __name__ == "__main__":
    main()
