"""Train PPO on LunarLander-v3 with vectorized environments.

使用 ppo/core/ 中的可复用模块，把 rollout、buffer、GAE、loss 和评估串成完整
的 LunarLander 训练循环。与 CartPole 单文件实现相比，这里引入：
- SyncVectorEnv + AutoresetMode.SAME_STEP：并行采样与自动 reset
- (T, N, obs_dim) 形状的 RolloutBuffer：沿时间维计算 GAE 后再 flatten
- 配置、日志、checkpoint 和定期评估

运行示例：
    python ppo/lunarlander/train.py --out-dir runs/lunarlander_baseline
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ppo.core.config import PPOConfig  # noqa: E402
from ppo.core.envs import make_vec_env  # noqa: E402
from ppo.core.evaluate import evaluate_detailed  # noqa: E402
from ppo.core.losses import ppo_loss  # noqa: E402
from ppo.core.models import PolicyNet, ValueNet  # noqa: E402
from ppo.core.rollout import collect_rollout  # noqa: E402
from ppo.core.utils import (  # noqa: E402
    explained_variance,
    linear_lr_schedule,
    set_seed,
)


def train(
    cfg: PPOConfig,
    out_dir: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    """训练向量化 PPO，返回 history；out_dir 非空时保存配置、日志和 checkpoint。"""
    cfg.validate()
    set_seed(cfg.seed)

    envs = make_vec_env(
        cfg.env_id,
        cfg.num_envs,
        cfg.max_episode_steps,
    )
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

    history: dict = {"updates": [], "evals": []}
    num_updates = cfg.num_updates

    try:
        obs, _ = envs.reset(seed=cfg.seed)
        obs_dim = int(obs.shape[-1])
        n_actions = int(envs.single_action_space.n)

        policy = PolicyNet(obs_dim, n_actions).to(cfg.device)
        value = ValueNet(obs_dim).to(cfg.device)

        params = list(policy.parameters()) + list(value.parameters())
        optimizer = torch.optim.Adam(params, lr=cfg.lr)

        for update in range(1, num_updates + 1):
            lr = cfg.lr
            if cfg.anneal_lr:
                lr = linear_lr_schedule(cfg.lr, update, num_updates)
                for group in optimizer.param_groups:
                    group["lr"] = lr

            # ---------- 1) vectorized rollout ----------
            buffer, obs = collect_rollout(
                envs, policy, value, obs, cfg.num_steps, cfg
            )

            # ---------- 2) GAE and normalization ----------
            with torch.no_grad():
                advantages, returns = buffer.compute_gae(cfg.gamma, cfg.gae_lambda)
                if cfg.norm_adv:
                    advantages = (advantages - advantages.mean()) / (
                        advantages.std() + 1e-8
                    )
                explained_var = explained_variance(
                    returns.reshape(-1), buffer.values.reshape(-1)
                )

            # ---------- 3) multi-epoch minibatch updates ----------
            flat_batch = buffer.flatten(advantages, returns)
            mb_stats = {
                "pg_loss": 0.0,
                "v_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
            }
            n_mb = 0

            early_stopped = False
            for _ in range(cfg.update_epochs):
                for mb in buffer.iter_minibatches(flat_batch, cfg.minibatch_size):
                    logits = policy(mb["obs"])
                    dist = Categorical(logits=logits)
                    new_logprobs = dist.log_prob(mb["actions"])
                    entropy = dist.entropy()
                    values_new = value(mb["obs"])

                    loss, metrics = ppo_loss(
                        new_logprobs,
                        mb["logprobs"],
                        mb["advantages"],
                        values_new,
                        mb["returns"],
                        entropy,
                        cfg,
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                    optimizer.step()

                    for key in mb_stats:
                        mb_stats[key] += metrics[key]
                    n_mb += 1

                    if cfg.target_kl is not None and metrics["approx_kl"] > cfg.target_kl:
                        early_stopped = True
                        break
                if early_stopped:
                    break

            for key in mb_stats:
                mb_stats[key] /= max(n_mb, 1)

            # ---------- 4) logging and evaluation ----------
            mean_reward = float(buffer.rewards.mean().item())
            timesteps = update * cfg.batch_size
            if verbose:
                print(
                    f"[update {update:4d}/{num_updates}] "
                    f"pg_loss={mb_stats['pg_loss']:.4f} "
                    f"v_loss={mb_stats['v_loss']:.4f} "
                    f"ent={mb_stats['entropy']:.4f} "
                    f"kl={mb_stats['approx_kl']:.4f} "
                    f"clip_frac={mb_stats['clip_fraction']:.3f} "
                    f"step_r={mean_reward:.3f} "
                    f"ev={explained_var:.3f} lr={lr:.2e}"
                )

            if update % cfg.eval_every == 0 or update == num_updates:
                eval_stats = evaluate_detailed(
                    policy,
                    cfg.env_id,
                    cfg.seed + update,
                    cfg.eval_episodes,
                    cfg.device,
                    max_episode_steps=cfg.max_episode_steps,
                )
                if verbose:
                    print(
                        f"  [eval @ update {update}] "
                        f"mean_return={eval_stats['mean_return']:.2f}"
                    )
                history["evals"].append({
                    "update": update,
                    "timesteps": timesteps,
                    **eval_stats,
                })

            history["updates"].append({
                "update": update,
                "timesteps": timesteps,
                **mb_stats,
                "mean_reward": mean_reward,
                "explained_variance": explained_var,
                "lr": lr,
                "early_stopped": early_stopped,
            })
    finally:
        envs.close()

    if out_path is not None:
        with open(out_path / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        torch.save(
            {
                "policy": policy.state_dict(),
                "value": value.state_dict(),
                "config": asdict(cfg),
                "obs_dim": obs_dim,
                "n_actions": n_actions,
            },
            out_path / "checkpoint.pt",
        )

    return history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vectorized PPO training on LunarLander-v3"
    )
    parser.add_argument("--env-id", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--gae-lambda", type=float, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None, help="每轮每个环境的步数")
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--update-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--clip-coef", type=float, default=None)
    parser.add_argument("--ent-coef", type=float, default=None)
    parser.add_argument("--no-clip", action="store_true")
    parser.add_argument("--no-anneal-lr", action="store_true")
    parser.add_argument("--no-norm-adv", action="store_true")
    parser.add_argument(
        "--bootstrap-mode",
        choices=("correct", "reset_obs"),
        default=None,
        help="Bootstrap mode; reset_obs is a controlled-bug ablation",
    )
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PPOConfig()
    if args.env_id is not None:
        cfg.env_id = args.env_id
    if args.seed is not None:
        cfg.seed = args.seed
    if args.num_envs is not None:
        cfg.num_envs = args.num_envs
    if args.gamma is not None:
        cfg.gamma = args.gamma
    if args.gae_lambda is not None:
        cfg.gae_lambda = args.gae_lambda
    if args.total_timesteps is not None:
        cfg.total_timesteps = args.total_timesteps
    if args.steps is not None:
        cfg.num_steps = args.steps
    if args.minibatch_size is not None:
        cfg.minibatch_size = args.minibatch_size
    if args.update_epochs is not None:
        cfg.update_epochs = args.update_epochs
    if args.lr is not None:
        cfg.lr = args.lr
    if args.clip_coef is not None:
        cfg.clip_coef = args.clip_coef
    if args.ent_coef is not None:
        cfg.ent_coef = args.ent_coef
    if args.no_clip:
        cfg.use_clip = False
    if args.no_anneal_lr:
        cfg.anneal_lr = False
    if args.no_norm_adv:
        cfg.norm_adv = False
    if args.bootstrap_mode is not None:
        cfg.bootstrap_mode = args.bootstrap_mode
    if args.target_kl is not None:
        cfg.target_kl = args.target_kl
    if args.max_episode_steps is not None:
        cfg.max_episode_steps = args.max_episode_steps
    if args.eval_every is not None:
        cfg.eval_every = args.eval_every
    if args.eval_episodes is not None:
        cfg.eval_episodes = args.eval_episodes
    if args.device is not None:
        cfg.device = args.device

    train(cfg, out_dir=args.out_dir, verbose=not args.quiet)


if __name__ == "__main__":
    main()
