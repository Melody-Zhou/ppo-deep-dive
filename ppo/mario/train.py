"""Train PPO on Super Mario Bros. World 1-1 with pixel preprocessing and a CNN."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import gymnasium as gym
import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ppo.core.cnn import SharedCNNNet  # noqa: E402
from ppo.core.evaluate import evaluate_policy  # noqa: E402
from ppo.core.losses import ppo_loss  # noqa: E402
from ppo.core.rollout import collect_rollout  # noqa: E402
from ppo.core.utils import (  # noqa: E402
    explained_variance,
    linear_lr_schedule,
    set_seed,
)
from ppo.mario.config import (  # noqa: E402
    VALID_ACTION_SETS,
    VALID_REWARD_MODES,
    MarioPPOConfig,
)
from ppo.mario.envs import make_mario_env, make_mario_vec_env  # noqa: E402
from ppo.mario.wrappers import mario_episode_metrics  # noqa: E402


class _SharedValueView(torch.nn.Module):
    """Expose the critic head of a shared actor-critic as a value module."""

    def __init__(self, shared: SharedCNNNet):
        super().__init__()
        self.shared = shared

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.shared.values(obs)


def _eval_metric(eval_stats: dict, key: str) -> float:
    return float(
        eval_stats.get("custom_metrics", {}).get(key, {}).get("mean", 0.0)
    )


def _checkpoint_payload(
    shared: SharedCNNNet, cfg: MarioPPOConfig, n_actions: int
) -> dict:
    return {
        "shared": shared.state_dict(),
        "config": asdict(cfg),
        "model_type": "shared_cnn",
        "obs_shape": list(cfg.obs_shape),
        "n_actions": int(n_actions),
    }


def train(
    cfg: MarioPPOConfig,
    out_dir: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    """Train pixel PPO on Mario and return history; save artifacts if out_dir set.

    Periodic deterministic evaluations are scored by
    ``(flag_get_mean, max_x_pos_mean, mean_return)``; the best-scoring
    checkpoint is saved to ``checkpoint.pt`` immediately and kept at the end of
    training even if the final evaluation is worse.
    """
    cfg.validate()
    set_seed(cfg.seed)

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

    history: dict = {"updates": [], "evals": []}
    num_updates = cfg.num_updates
    best_score: Optional[tuple[float, float, float]] = None
    best_checkpoint_saved = False

    def eval_env_factory() -> gym.Env:
        return make_mario_env(
            env_id=cfg.env_id,
            render_mode=None,
            max_episode_steps=cfg.max_episode_steps,
            action_set=cfg.action_set,
            frame_size=cfg.frame_size,
            frame_stack=cfg.frame_stack,
            frame_skip=cfg.frame_skip,
            reward_shaping=cfg.reward_shaping,
            reward_mode=cfg.reward_mode,
            raw_reward_scale=cfg.raw_reward_scale,
            score_coef=cfg.score_coef,
            terminal_bonus=cfg.terminal_bonus,
            progress_coef=cfg.progress_coef,
            completion_bonus=cfg.completion_bonus,
            death_penalty=cfg.death_penalty,
            time_penalty=cfg.time_penalty,
            stuck_patience=cfg.stuck_patience,
            stuck_penalty=cfg.stuck_penalty,
            timeout_penalty=cfg.timeout_penalty,
            clip_reward=cfg.clip_reward,
        )

    envs = make_mario_vec_env(cfg)
    try:
        obs, _ = envs.reset(seed=cfg.seed)
        n_actions = int(envs.single_action_space.n)

        shared = SharedCNNNet(cfg.obs_shape, n_actions).to(cfg.device)
        value = _SharedValueView(shared)
        params = list(shared.parameters())
        optimizer = torch.optim.Adam(params, lr=cfg.lr)

        for update in range(1, num_updates + 1):
            lr = cfg.lr
            if cfg.anneal_lr:
                lr = linear_lr_schedule(cfg.lr, update, num_updates)
                for group in optimizer.param_groups:
                    group["lr"] = lr

            buffer, obs = collect_rollout(
                envs, shared, value, obs, cfg.num_steps, cfg
            )

            with torch.no_grad():
                advantages, returns = buffer.compute_gae(
                    cfg.gamma, cfg.gae_lambda
                )
                if cfg.norm_adv:
                    advantages = (advantages - advantages.mean()) / (
                        advantages.std() + 1e-8
                    )
                explained_var = explained_variance(
                    returns.reshape(-1), buffer.values.reshape(-1)
                )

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
                    logits, values_new = shared.forward_policy_value(mb["obs"])
                    dist = Categorical(logits=logits)
                    new_logprobs = dist.log_prob(mb["actions"])
                    entropy = dist.entropy()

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

                    if (
                        cfg.target_kl is not None
                        and metrics["approx_kl"] > cfg.target_kl
                    ):
                        early_stopped = True
                        break
                if early_stopped:
                    break

            for key in mb_stats:
                mb_stats[key] /= max(n_mb, 1)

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
                eval_stats = evaluate_policy(
                    shared,
                    eval_env_factory,
                    seed=cfg.seed + update,
                    episodes=cfg.eval_episodes,
                    device=cfg.device,
                    deterministic=True,
                    metric_fn=mario_episode_metrics,
                )
                eval_score = (
                    _eval_metric(eval_stats, "flag_get"),
                    _eval_metric(eval_stats, "max_x_pos"),
                    float(eval_stats.get("mean_return", 0.0)),
                )
                is_best = best_score is None or eval_score > best_score
                if is_best:
                    best_score = eval_score
                    if out_path is not None:
                        torch.save(
                            _checkpoint_payload(shared, cfg, n_actions),
                            out_path / "checkpoint.pt",
                        )
                        best_checkpoint_saved = True
                if verbose:
                    print(
                        f"  [eval @ update {update}] "
                        f"return={eval_stats['mean_return']:.2f} "
                        f"flag_get={_eval_metric(eval_stats, 'flag_get'):.2f} "
                        f"max_x={_eval_metric(eval_stats, 'max_x_pos'):.0f}"
                        f"{' (best)' if is_best else ''}"
                    )
                history["evals"].append(
                    {
                        "update": update,
                        "timesteps": timesteps,
                        **eval_stats,
                        "is_best": bool(is_best),
                    }
                )

            history["updates"].append(
                {
                    "update": update,
                    "timesteps": timesteps,
                    **mb_stats,
                    "mean_reward": mean_reward,
                    "explained_variance": explained_var,
                    "lr": lr,
                    "early_stopped": early_stopped,
                }
            )
    finally:
        envs.close()

    if out_path is not None:
        if not best_checkpoint_saved:
            torch.save(
                _checkpoint_payload(shared, cfg, n_actions),
                out_path / "checkpoint.pt",
            )
        with open(out_path / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    return history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pixel PPO training on Super Mario Bros. World 1-1"
    )
    parser.add_argument("--env-id", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--gae-lambda", type=float, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--update-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--clip-coef", type=float, default=None)
    parser.add_argument("--ent-coef", type=float, default=None)
    parser.add_argument("--vf-coef", type=float, default=None)
    parser.add_argument("--no-clip", action="store_true")
    parser.add_argument("--no-anneal-lr", action="store_true")
    parser.add_argument("--no-norm-adv", action="store_true")
    parser.add_argument(
        "--bootstrap-mode", choices=("correct", "reset_obs"), default=None
    )
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--frame-size", type=int, default=None)
    parser.add_argument("--frame-stack", type=int, default=None)
    parser.add_argument("--frame-skip", type=int, default=None)
    parser.add_argument(
        "--action-set", choices=VALID_ACTION_SETS, default=None
    )
    parser.add_argument("--no-reward-shaping", action="store_true")
    parser.add_argument(
        "--reward-mode", choices=VALID_REWARD_MODES, default=None
    )
    parser.add_argument("--raw-reward-scale", type=float, default=None)
    parser.add_argument("--score-coef", type=float, default=None)
    parser.add_argument("--terminal-bonus", type=float, default=None)
    parser.add_argument("--no-async-env", action="store_true")
    parser.add_argument("--progress-coef", type=float, default=None)
    parser.add_argument("--completion-bonus", type=float, default=None)
    parser.add_argument("--death-penalty", type=float, default=None)
    parser.add_argument("--time-penalty", type=float, default=None)
    parser.add_argument("--stuck-patience", type=int, default=None)
    parser.add_argument("--stuck-penalty", type=float, default=None)
    parser.add_argument("--timeout-penalty", type=float, default=None)
    parser.add_argument("--clip-reward", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = MarioPPOConfig()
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
    if args.vf_coef is not None:
        cfg.vf_coef = args.vf_coef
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
    if args.frame_size is not None:
        cfg.frame_size = args.frame_size
    if args.frame_stack is not None:
        cfg.frame_stack = args.frame_stack
    if args.frame_skip is not None:
        cfg.frame_skip = args.frame_skip
    if args.action_set is not None:
        cfg.action_set = args.action_set
    if args.no_reward_shaping:
        cfg.reward_shaping = False
    if args.reward_mode is not None:
        cfg.reward_mode = args.reward_mode
    if args.raw_reward_scale is not None:
        cfg.raw_reward_scale = args.raw_reward_scale
    if args.score_coef is not None:
        cfg.score_coef = args.score_coef
    if args.terminal_bonus is not None:
        cfg.terminal_bonus = args.terminal_bonus
    if args.no_async_env:
        cfg.async_env = False
    if args.progress_coef is not None:
        cfg.progress_coef = args.progress_coef
    if args.completion_bonus is not None:
        cfg.completion_bonus = args.completion_bonus
    if args.death_penalty is not None:
        cfg.death_penalty = args.death_penalty
    if args.time_penalty is not None:
        cfg.time_penalty = args.time_penalty
    if args.stuck_patience is not None:
        cfg.stuck_patience = args.stuck_patience
    if args.stuck_penalty is not None:
        cfg.stuck_penalty = args.stuck_penalty
    if args.timeout_penalty is not None:
        cfg.timeout_penalty = args.timeout_penalty
    if args.clip_reward is not None:
        cfg.clip_reward = args.clip_reward
    if args.eval_every is not None:
        cfg.eval_every = args.eval_every
    if args.eval_episodes is not None:
        cfg.eval_episodes = args.eval_episodes
    if args.device is not None:
        cfg.device = args.device

    train(cfg, out_dir=args.out_dir, verbose=not args.quiet)


if __name__ == "__main__":
    main()
