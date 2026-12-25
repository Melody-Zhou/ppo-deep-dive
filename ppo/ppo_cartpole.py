"""Minimal single-file PPO on CartPole-v1.

核心函数：
- collect_rollout()      —— 采样、保存 old_logprobs、构造 next_values
- compute_gae()          —— TD 误差 + GAE + 价值目标
- compute_mc_returns()   —— MC return（对照实验用）
- ppo_loss()             —— ratio / clip / min / entropy / value loss
- evaluate_detailed()    —— 评估回报、回合长度、动作直方图等行为统计
- train()                —— 多 epoch + minibatch 更新循环，支持保存日志和 checkpoint

运行训练：
    python ppo/ppo_cartpole.py --out-dir experiments/baseline

渲染训练后的策略：
    python scripts/visualize_cartpole.py --checkpoint experiments/baseline/checkpoint.pt

注意：Gymnasium 1.4.0 中，单环境 truncated 时 step 返回的 next_obs 就是最后观测，
因此 next_values 对 truncated 步取 V(next_obs)，对 terminated 步填 0。
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


@dataclass
class Config:
    env_id: str = "CartPole-v1"
    seed: int = 1
    total_timesteps: int = 200_000
    num_steps: int = 512          # 每轮采样的步数
    update_epochs: int = 4        # 同一批数据更新几轮
    minibatch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    use_clip: bool = True         # False 时关闭 PPO clip，使用未裁剪的 ratio * advantages
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    value_target: str = "gae"     # "gae": returns = advantages + values；"mc": G_t
    adv_mode: str = "gae"         # "gae" | "return" | "raw_return"；raw_return 直接使用 G_t（需配合 norm_adv=False）
    max_episode_steps: Optional[int] = None  # 截断探针/对照实验可设为 50
    eval_every: int = 20          # 每多少次 update 评估一次
    eval_episodes: int = 20
    device: str = "cpu"

    def validate(self) -> None:
        """在训练或评估前校验配置参数。"""
        if self.adv_mode not in ("gae", "return", "raw_return"):
            raise ValueError(
                f"adv_mode must be 'gae', 'return', or 'raw_return', got {self.adv_mode!r}"
            )
        if self.value_target not in ("gae", "mc"):
            raise ValueError(
                f"value_target must be 'gae' or 'mc', got {self.value_target!r}"
            )
        if self.total_timesteps < self.num_steps:
            raise ValueError("total_timesteps must be at least num_steps")
        for name in ("num_steps", "update_epochs", "minibatch_size", "eval_every", "eval_episodes"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma!r}")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError(f"gae_lambda must be in [0, 1], got {self.gae_lambda!r}")
        if self.clip_coef < 0.0:
            raise ValueError(f"clip_coef must be non-negative, got {self.clip_coef!r}")
        if self.ent_coef < 0.0 or self.vf_coef < 0.0:
            raise ValueError("ent_coef and vf_coef must be non-negative")
        if self.lr <= 0.0 or self.max_grad_norm <= 0.0:
            raise ValueError("lr and max_grad_norm must be positive")
        if self.max_episode_steps is not None and self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be a positive integer or None")


@dataclass
class RolloutData:
    obs: torch.Tensor             # (T, obs_dim)
    actions: torch.Tensor         # (T,) int64
    logprobs: torch.Tensor        # (T,) 采样时的 old_logprobs
    rewards: torch.Tensor         # (T,)
    values: torch.Tensor          # (T,)
    next_values: torch.Tensor     # (T,)
    terminated: torch.Tensor      # (T,) bool
    truncated: torch.Tensor       # (T,) bool


class PolicyNet(nn.Module):
    def __init__(self, obs_dim: int = 4, n_actions: int = 2, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)  # logits


class ValueNet(nn.Module):
    def __init__(self, obs_dim: int = 4, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)  # (B,) 或标量


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_env(
    env_id: str,
    seed: int,
    max_episode_steps: Optional[int] = None,
    render_mode: Optional[str] = None,
) -> gym.Env:
    kwargs = {}
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = max_episode_steps
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    env = gym.make(env_id, **kwargs)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def collect_rollout(env, policy, value, num_steps: int, cfg: Config) -> RolloutData:
    """采样固定步数 num_steps 的 rollout。

    每次调用都从 env.reset() 开始，并在回合结束后手动重置环境，
    继续采集直到凑满 num_steps 步。每一步保存动作、旧策略对数概率、
    奖励、价值估计以及用于 TD bootstrap 的下一步价值：

    - `terminated=True`：`next_values[t] = 0`，不做 bootstrap。
    - 否则：`next_values[t] = V(next_obs)`。单环境 truncated 时返回的
      `next_obs` 就是最后观测，因此仍用它的价值 bootstrap。
    """
    obs, _ = env.reset()
    device = cfg.device

    obs_list, actions_list, logprobs_list, rewards_list = [], [], [], []
    values_list, next_values_list, terminated_list, truncated_list = [], [], [], []

    for _ in range(num_steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)  # (1, obs_dim)

        with torch.no_grad():
            logits = policy(obs_t)              # (1, n_actions)
            dist = Categorical(logits=logits)
            action = dist.sample()              # (1,)
            logprob = dist.log_prob(action)     # (1,)
            value_t = value(obs_t)              # (1,)

        next_obs, reward, terminated, truncated, _ = env.step(action.item())

        if terminated:
            next_value = torch.tensor(0.0, device=device)
        else:
            next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                next_value = value(next_obs_t)  # (1,)

        obs_list.append(obs_t.squeeze(0))
        actions_list.append(action.squeeze(0))
        logprobs_list.append(logprob.squeeze(0))
        rewards_list.append(torch.tensor(reward, dtype=torch.float32, device=device))
        values_list.append(value_t.squeeze(0))
        next_values_list.append(next_value.squeeze(0))
        terminated_list.append(torch.tensor(terminated, dtype=torch.bool, device=device))
        truncated_list.append(torch.tensor(truncated, dtype=torch.bool, device=device))

        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()

    return RolloutData(
        obs=torch.stack(obs_list),
        actions=torch.stack(actions_list),
        logprobs=torch.stack(logprobs_list),
        rewards=torch.stack(rewards_list),
        values=torch.stack(values_list),
        next_values=torch.stack(next_values_list),
        terminated=torch.stack(terminated_list),
        truncated=torch.stack(truncated_list),
    )


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算 GAE 优势和价值目标，返回 (advantages, returns)。

    `next_values` 遵循 `collect_rollout` 的约定：terminated 步为 0，
    truncated 步为 V(final_obs)，其余为 V(next_obs)。递推公式为：

        delta_t = rewards[t] + gamma * next_values[t] - values[t]
        A_t     = delta_t + gamma * gae_lambda * (1 - done_t) * A_{t+1}
        done_t  = terminated[t] or truncated[t]
        returns = advantages + values
    """
    advantages = torch.zeros_like(rewards)
    last_gae = torch.tensor(0.0, device=rewards.device)
    done_mask = (terminated | truncated).float()

    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        last_gae = delta + gamma * gae_lambda * (1 - done_mask[t]) * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


def compute_mc_returns(
    rewards: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Monte Carlo / 截断 bootstrap 的 return G_t（用于 value_target="mc" 对照实验）。

    G_t = rewards[t] + gamma * (next_values[t] if done_t else G_{t+1})
    其中 done_t = terminated[t] or truncated[t]。
    """
    T = rewards.shape[0]
    returns = torch.zeros_like(rewards)
    if T == 0:
        return returns
    last_return = next_values[-1]
    done_mask = (terminated | truncated).float()

    for t in reversed(range(T)):
        if done_mask[t]:
            last_return = rewards[t] + gamma * next_values[t]
        else:
            last_return = rewards[t] + gamma * last_return
        returns[t] = last_return

    return returns


def ppo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    values: torch.Tensor,
    returns: torch.Tensor,
    entropy: torch.Tensor,
    cfg: Config,
) -> tuple[torch.Tensor, dict]:
    """PPO-clip loss，返回 (loss, metrics)。

    logprobs / old_logprobs / advantages / values / returns / entropy 形状均为 (B,)。
    参考公式：
        ratio = exp(logprobs - old_logprobs)
        pg_loss = -mean(min(ratio * advantages,
                            clip(ratio, 1-eps, 1+eps) * advantages))
        v_loss  = 0.5 * mean((values - returns) ** 2)
        loss    = pg_loss - ent_coef * mean(entropy) + vf_coef * v_loss

    metrics 至少包含：pg_loss, v_loss, entropy, approx_kl, clip_fraction
        approx_kl      = mean((ratio - 1) - log(ratio))
        clip_fraction  = mean(abs(ratio - 1) > clip_coef)
    """
    # 1) probability ratio
    ratio = torch.exp(logprobs - old_logprobs)

    # 2) clipped surrogate objective
    if cfg.use_clip:
        clip_adv = torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef) * advantages
        pg_loss = -torch.mean(torch.min(ratio * advantages, clip_adv))
    else:
        pg_loss = -torch.mean(ratio * advantages)

    # 3) value loss
    v_loss = 0.5 * torch.mean((values - returns) ** 2)

    # 4) entropy loss
    ent_loss = torch.mean(entropy)

    # 5) total loss
    loss = pg_loss - cfg.ent_coef * ent_loss + cfg.vf_coef * v_loss

    # 6) metrics
    with torch.no_grad():
        approx_kl = torch.mean((ratio - 1) - torch.log(ratio))
        clip_fraction = torch.mean((torch.abs(ratio - 1) > cfg.clip_coef).float())

    metrics = {
        "pg_loss": pg_loss.item(),
        "v_loss": v_loss.item(),
        "entropy": ent_loss.item(),
        "approx_kl": approx_kl.item(),
        "clip_fraction": clip_fraction.item(),
    }
    return loss, metrics


def evaluate_detailed(
    policy,
    env_id: str,
    seed: int,
    episodes: int = 20,
    device: str = "cpu",
    max_episode_steps: Optional[int] = None,
    deterministic: bool = True,
) -> dict:
    """独立评估并返回行为统计。

    policy=None 表示均匀随机策略；deterministic=True 时用 argmax 选动作，
    否则从策略分布中采样。返回回报、回合长度、动作直方图和策略熵等指标。
    """
    env = make_env(env_id, seed, max_episode_steps)
    n_actions = env.action_space.n
    was_training = policy.training if policy is not None else None
    if policy is not None:
        policy.eval()

    episode_returns: list[float] = []
    episode_lengths: list[int] = []
    action_counts = [0] * n_actions
    policy_entropy_sum = 0.0
    terminated_episodes = 0
    truncated_episodes = 0

    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            ep_return = 0.0
            ep_len = 0
            while True:
                if policy is None:
                    action = int(env.action_space.sample())
                    entropy = float(np.log(max(n_actions, 1)))
                else:
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    with torch.no_grad():
                        logits = policy(obs_t)
                        dist = Categorical(logits=logits)
                        if deterministic:
                            action = int(torch.argmax(logits, dim=-1).item())
                        else:
                            action = int(dist.sample().item())
                        entropy = float(dist.entropy().item())

                action_counts[action] += 1
                policy_entropy_sum += entropy

                obs, reward, terminated, truncated, _ = env.step(action)
                ep_return += float(reward)
                ep_len += 1
                if terminated or truncated:
                    terminated_episodes += int(bool(terminated))
                    truncated_episodes += int(bool(truncated))
                    break

            episode_returns.append(ep_return)
            episode_lengths.append(ep_len)
    finally:
        env.close()
        if policy is not None:
            policy.train(was_training)

    total_actions = sum(action_counts)
    action_proportions = [
        count / total_actions if total_actions else 0.0 for count in action_counts
    ]
    return {
        "mean_return": float(np.mean(episode_returns)) if episode_returns else 0.0,
        "std_return": float(np.std(episode_returns)) if episode_returns else 0.0,
        "mean_episode_length": float(np.mean(episode_lengths)) if episode_lengths else 0.0,
        "std_episode_length": float(np.std(episode_lengths)) if episode_lengths else 0.0,
        "mean_policy_entropy": float(policy_entropy_sum / total_actions) if total_actions else 0.0,
        "action_counts": [int(c) for c in action_counts],
        "action_proportions": [float(p) for p in action_proportions],
        "terminated_episodes": int(terminated_episodes),
        "truncated_episodes": int(truncated_episodes),
        "episode_returns": [float(r) for r in episode_returns],
        "episode_lengths": [int(length) for length in episode_lengths],
        "action_selection": "random" if policy is None else ("argmax" if deterministic else "sample"),
    }


def evaluate(
    policy,
    env_id: str,
    seed: int,
    episodes: int = 20,
    device: str = "cpu",
    max_episode_steps: Optional[int] = None,
) -> float:
    """独立评估：固定 seed、no_grad、argmax 动作，返回平均回报。"""
    return evaluate_detailed(
        policy,
        env_id,
        seed,
        episodes,
        device,
        max_episode_steps=max_episode_steps,
        deterministic=True,
    )["mean_return"]


def train(cfg: Config, out_dir: Optional[str] = None, verbose: bool = True) -> dict:
    """训练 PPO，返回训练/评估历史；out_dir 非空时保存配置、日志和模型检查点。"""
    cfg.validate()
    set_seed(cfg.seed)
    env = make_env(cfg.env_id, cfg.seed, cfg.max_episode_steps)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    policy = PolicyNet(obs_dim, n_actions).to(cfg.device)
    value = ValueNet(obs_dim).to(cfg.device)

    params = list(policy.parameters()) + list(value.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.lr)

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

    num_updates = cfg.total_timesteps // cfg.num_steps
    history: dict = {"updates": [], "evals": []}

    for update in range(1, num_updates + 1):
        # ---------- 1) rollout ----------
        data = collect_rollout(env, policy, value, cfg.num_steps, cfg)
        T = data.obs.shape[0]

        # ---------- 2) advantages / returns ----------
        with torch.no_grad():
            need_gae = cfg.adv_mode == "gae" or cfg.value_target == "gae"
            need_mc = cfg.adv_mode in ("return", "raw_return") or cfg.value_target == "mc"

            if need_gae:
                gae_adv, gae_ret = compute_gae(
                    data.rewards,
                    data.values,
                    data.next_values,
                    data.terminated,
                    data.truncated,
                    cfg.gamma,
                    cfg.gae_lambda,
                )
            if need_mc:
                mc_ret = compute_mc_returns(
                    data.rewards,
                    data.next_values,
                    data.terminated,
                    data.truncated,
                    cfg.gamma,
                )

            if cfg.adv_mode == "gae":
                advantages = gae_adv
            elif cfg.adv_mode == "return":
                advantages = mc_ret - data.values
            elif cfg.adv_mode == "raw_return":
                advantages = mc_ret
            else:
                raise ValueError(f"unknown adv_mode: {cfg.adv_mode}")
            returns = gae_ret if cfg.value_target == "gae" else mc_ret

            # ---------- 3) advantages normalization ----------
            if cfg.norm_adv and T > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            if T > 1:
                target_var = returns.var(unbiased=False)
                if float(target_var) > 1e-6:
                    residual_var = (returns - data.values).var(unbiased=False)
                    explained_variance = float(1.0 - residual_var / target_var)
                else:
                    explained_variance = 0.0
            else:
                explained_variance = 0.0

        # ---------- 4) multi-epoch minibatch updates ----------
        mb_stats = {
            "pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0,
            "approx_kl": 0.0, "clip_fraction": 0.0
        }
        n_mb = 0

        for _ in range(cfg.update_epochs):
            perm = torch.randperm(T, device=cfg.device)
            for start in range(0, T, cfg.minibatch_size):
                idx = perm[start:start + cfg.minibatch_size]
                if idx.numel() == 0:
                    continue

                obs_mb = data.obs[idx]
                actions_mb = data.actions[idx]
                old_logprobs_mb = data.logprobs[idx]
                advantages_mb = advantages[idx]
                returns_mb = returns[idx]

                # recompute policy output under the *current* parameters (pi_theta)
                logits = policy(obs_mb)
                dist = Categorical(logits=logits)
                new_logprobs = dist.log_prob(actions_mb)
                entropy = dist.entropy()
                values_new = value(obs_mb)

                loss, metrics = ppo_loss(
                    new_logprobs, old_logprobs_mb,
                    advantages_mb, values_new, returns_mb,
                    entropy, cfg
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                optimizer.step()

                for k in mb_stats:
                    mb_stats[k] += metrics[k]
                n_mb += 1

        for k in mb_stats:
            mb_stats[k] /= max(n_mb, 1)

        # ---------- 5) logging ----------
        mean_r = float(data.rewards.mean().item())
        if verbose:
            print(
                f"[update {update:4d}/{num_updates}] "
                f"pg_loss={mb_stats['pg_loss']:.4f} "
                f"v_loss={mb_stats['v_loss']:.4f} "
                f"ent={mb_stats['entropy']:.4f} "
                f"kl={mb_stats['approx_kl']:.4f} "
                f"clip_frac={mb_stats['clip_fraction']:.3f} "
                f"step_r={mean_r:.3f} "
                f"ev={explained_variance:.3f}"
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
                print(f"  [eval @ update {update}] mean_return={eval_stats['mean_return']:.2f}")
            history["evals"].append({
                "update": update,
                "timesteps": update * cfg.num_steps,
                **eval_stats,
            })

        history["updates"].append({
            "update": update,
            "timesteps": update * cfg.num_steps,
            **mb_stats,
            "mean_reward": mean_r,
            "explained_variance": explained_variance,
        })

    env.close()

    if out_path is not None:
        with open(out_path / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        torch.save({
            "policy": policy.state_dict(),
            "value": value.state_dict(),
            "config": asdict(cfg),
            "obs_dim": obs_dim,
            "n_actions": n_actions,
        }, out_path / "checkpoint.pt")

    return history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal PPO training on CartPole-v1")
    parser.add_argument("--dry-run", action="store_true", help="只采集一轮 rollout 并打印形状")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None, help="覆盖 cfg.num_steps")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--clip-coef", type=float, default=None)
    parser.add_argument("--no-clip", action="store_true", help="关闭 PPO clip，使用未裁剪目标")
    parser.add_argument("--update-epochs", type=int, default=None)
    parser.add_argument("--gae-lambda", type=float, default=None)
    parser.add_argument("--no-norm-adv", action="store_true")
    parser.add_argument("--value-target", choices=["gae", "mc"], default=None)
    parser.add_argument("--adv-mode", choices=["gae", "return", "raw_return"], default=None)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--ent-coef", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default=None, help="保存配置、日志和模型检查点的目录")
    parser.add_argument("--quiet", action="store_true", help="不打印每次 update 的训练日志")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config()
    if args.seed is not None:
        cfg.seed = args.seed
    if args.steps is not None:
        cfg.num_steps = args.steps
    if args.total_timesteps is not None:
        cfg.total_timesteps = args.total_timesteps
    if args.clip_coef is not None:
        cfg.clip_coef = args.clip_coef
    if args.no_clip:
        cfg.use_clip = False
    if args.update_epochs is not None:
        cfg.update_epochs = args.update_epochs
    if args.gae_lambda is not None:
        cfg.gae_lambda = args.gae_lambda
    if args.no_norm_adv:
        cfg.norm_adv = False
    if args.value_target is not None:
        cfg.value_target = args.value_target
    if args.adv_mode is not None:
        cfg.adv_mode = args.adv_mode
    if args.max_episode_steps is not None:
        cfg.max_episode_steps = args.max_episode_steps
    if args.ent_coef is not None:
        cfg.ent_coef = args.ent_coef
    if args.eval_every is not None:
        cfg.eval_every = args.eval_every
    if args.eval_episodes is not None:
        cfg.eval_episodes = args.eval_episodes

    cfg.validate()
    set_seed(cfg.seed)

    if args.dry_run:
        env = make_env(cfg.env_id, cfg.seed, cfg.max_episode_steps)
        obs_dim = env.observation_space.shape[0]
        n_actions = env.action_space.n
        policy = PolicyNet(obs_dim, n_actions).to(cfg.device)
        value = ValueNet(obs_dim).to(cfg.device)
        data = collect_rollout(env, policy, value, cfg.num_steps, cfg)
        env.close()
        print("obs:", tuple(data.obs.shape))
        print("actions:", tuple(data.actions.shape), data.actions.dtype)
        print("logprobs:", tuple(data.logprobs.shape))
        print("values:", tuple(data.values.shape))
        print("next_values:", tuple(data.next_values.shape))
        print("terminated count:", int(data.terminated.sum().item()))
        print("truncated count:", int(data.truncated.sum().item()))
        print("sum of rewards:", float(data.rewards.sum().item()))
        return

    train(cfg, out_dir=args.out_dir, verbose=not args.quiet)


if __name__ == "__main__":
    main()
