"""Deterministic/random policy evaluation utilities."""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical

from ppo.core.envs import make_env


def evaluate_detailed(
    policy,
    env_id: str,
    seed: int,
    episodes: int = 20,
    device: str = "cpu",
    max_episode_steps=None,
    deterministic: bool = True,
) -> dict:
    """Evaluate a policy and return return/length/action/entropy statistics.

    ``policy=None`` evaluates a uniform random policy. The environment is
    always closed and the policy's original training mode is restored.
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


def evaluate(policy, env_id: str, seed: int, episodes: int = 20, device: str = "cpu",
             max_episode_steps=None) -> float:
    """Return mean evaluation return with deterministic actions."""
    return evaluate_detailed(
        policy,
        env_id,
        seed,
        episodes=episodes,
        device=device,
        max_episode_steps=max_episode_steps,
        deterministic=True,
    )["mean_return"]


def evaluate_policy(
    policy,
    env_factory: Callable[[], gym.Env],
    seed: int = 0,
    episodes: int = 20,
    device: str = "cpu",
    deterministic: bool = True,
    metric_fn: Callable[[list[dict]], dict] | None = None,
) -> dict:
    """Evaluate a policy on environments created by ``env_factory``.

    Unlike ``evaluate_detailed``, this helper accepts arbitrary wrapped
    environments (including pixel environments) and adds a batch dimension to
    single-environment observations. If ``metric_fn`` is provided, it receives
    the list of step info dicts for each episode and returns numeric custom
    metrics, which are aggregated under ``custom_metrics``.
    """
    if episodes < 1:
        raise ValueError(f"episodes must be positive, got {episodes!r}")

    env = env_factory()
    was_training = policy.training if policy is not None else None

    try:
        env.action_space.seed(seed)
        n_actions = int(env.action_space.n)
        if policy is not None:
            policy.eval()

        episode_returns: list[float] = []
        episode_lengths: list[int] = []
        action_counts = [0] * n_actions
        policy_entropy_sum = 0.0
        terminated_episodes = 0
        truncated_episodes = 0
        custom_values: dict[str, list[float]] = {}

        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            ep_return = 0.0
            ep_len = 0
            episode_infos: list[dict] = []
            while True:
                if policy is None:
                    action = int(env.action_space.sample())
                    entropy = float(np.log(max(n_actions, 1)))
                else:
                    obs_t = torch.as_tensor(
                        obs, dtype=torch.float32, device=device
                    ).unsqueeze(0)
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

                obs, reward, terminated, truncated, info = env.step(action)
                ep_return += float(reward)
                ep_len += 1
                episode_infos.append(info)
                if terminated or truncated:
                    terminated_episodes += int(bool(terminated))
                    truncated_episodes += int(bool(truncated))
                    break

            episode_returns.append(ep_return)
            episode_lengths.append(ep_len)
            if metric_fn is not None:
                if not isinstance(episode_infos[-1], dict):
                    raise TypeError("environment step info must be a dict")
                for key, value in metric_fn(episode_infos).items():
                    custom_values.setdefault(key, []).append(float(value))
    finally:
        env.close()
        if policy is not None:
            policy.train(was_training)

    total_actions = sum(action_counts)
    action_proportions = [
        count / total_actions if total_actions else 0.0 for count in action_counts
    ]
    result = {
        "mean_return": float(np.mean(episode_returns)) if episode_returns else 0.0,
        "std_return": float(np.std(episode_returns)) if episode_returns else 0.0,
        "mean_episode_length": (
            float(np.mean(episode_lengths)) if episode_lengths else 0.0
        ),
        "std_episode_length": (
            float(np.std(episode_lengths)) if episode_lengths else 0.0
        ),
        "mean_policy_entropy": (
            float(policy_entropy_sum / total_actions) if total_actions else 0.0
        ),
        "action_counts": [int(c) for c in action_counts],
        "action_proportions": [float(p) for p in action_proportions],
        "terminated_episodes": int(terminated_episodes),
        "truncated_episodes": int(truncated_episodes),
        "episode_returns": [float(r) for r in episode_returns],
        "episode_lengths": [int(length) for length in episode_lengths],
        "action_selection": (
            "random" if policy is None else ("argmax" if deterministic else "sample")
        ),
    }
    if metric_fn is not None:
        result["custom_metrics"] = {
            key: {
                "values": values,
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
            for key, values in custom_values.items()
        }
    return result
