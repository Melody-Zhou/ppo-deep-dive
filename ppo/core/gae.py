"""Generalized advantage estimation for time-major rollout tensors."""

from __future__ import annotations

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and value targets.

    All inputs are time-major. For vectorized rollouts their shape is ``(T, N)``;
    for a single environment they can be ``(T,)``. GAE is always computed along
    the time dimension before any flattening.

    ``next_values`` must follow the bootstrap convention:

    - terminated steps: 0 (no bootstrap)
    - truncated steps: V(final_obs) when observations come from an auto-reset
      vector environment
    - otherwise: V(next_obs)

    Returns ``(advantages, returns)`` with ``returns = advantages + values``.
    """
    if rewards.shape != values.shape or rewards.shape != next_values.shape:
        raise ValueError("rewards, values, and next_values must have the same shape")
    if terminated.shape != rewards.shape or truncated.shape != rewards.shape:
        raise ValueError("terminated and truncated must match rewards shape")

    advantages = torch.zeros_like(rewards)
    if rewards.shape[0] == 0:
        return advantages, advantages + values

    done_mask = (terminated | truncated).to(dtype=rewards.dtype)
    last_gae = torch.zeros_like(rewards[0])

    for t in reversed(range(rewards.shape[0])):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        last_gae = delta + gamma * gae_lambda * (1.0 - done_mask[t]) * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns
