"""Rollout storage for vectorized PPO."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ppo.core.gae import compute_gae


@dataclass
class RolloutBuffer:
    """Time-major storage for T steps across N parallel environments."""

    obs: torch.Tensor          # (T, N, obs_dim)
    actions: torch.Tensor      # (T, N) int64
    logprobs: torch.Tensor     # (T, N)
    rewards: torch.Tensor      # (T, N)
    values: torch.Tensor       # (T, N)
    next_values: torch.Tensor  # (T, N)
    terminated: torch.Tensor   # (T, N) bool
    truncated: torch.Tensor    # (T, N) bool

    @property
    def num_steps(self) -> int:
        return self.actions.shape[0]

    @property
    def num_envs(self) -> int:
        return self.actions.shape[1]

    @property
    def batch_size(self) -> int:
        return self.actions.numel()

    def compute_gae(self, gamma: float, gae_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute GAE along time before flattening the batch."""
        return compute_gae(
            self.rewards,
            self.values,
            self.next_values,
            self.terminated,
            self.truncated,
            gamma,
            gae_lambda,
        )

    def flatten(self, advantages: torch.Tensor, returns: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flatten (T, N, ...) tensors into a (T*N, ...) minibatch dataset."""
        T, N = self.actions.shape
        return {
            "obs": self.obs.reshape(T * N, *self.obs.shape[2:]),
            "actions": self.actions.reshape(T * N),
            "logprobs": self.logprobs.reshape(T * N),
            "advantages": advantages.reshape(T * N),
            "returns": returns.reshape(T * N),
        }

    def iter_minibatches(
        self,
        flat_batch: dict[str, torch.Tensor],
        minibatch_size: int,
    ):
        """Yield shuffled minibatches from a flattened rollout."""
        n = flat_batch["actions"].shape[0]
        perm = torch.randperm(n, device=flat_batch["actions"].device)
        for start in range(0, n, minibatch_size):
            idx = perm[start : start + minibatch_size]
            yield {key: value[idx] for key, value in flat_batch.items()}
