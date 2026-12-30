"""CNN policy and value networks for pixel observations."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class _ConvBackbone(nn.Module):
    """Atari-style convolutional feature extractor for (C, H, W) inputs."""

    def __init__(self, obs_shape: tuple[int, int, int]):
        super().__init__()
        if len(obs_shape) != 3 or any(int(v) < 1 for v in obs_shape):
            raise ValueError(
                f"obs_shape must be (C, H, W) with positive sizes, got {obs_shape!r}"
            )
        channels, height, width = (int(v) for v in obs_shape)
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        try:
            with torch.no_grad():
                dummy = torch.zeros(1, channels, height, width)
                conv_out = self.conv(dummy)
        except RuntimeError as exc:
            raise ValueError(
                f"obs_shape {obs_shape!r} is too small for the CNN backbone"
            ) from exc
        if conv_out.ndim != 2 or conv_out.shape[1] < 1:
            raise ValueError(f"obs_shape {obs_shape!r} is too small for the CNN backbone")
        self.out_dim = int(conv_out.shape[1])

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.conv(obs)


class CNNPolicyNet(nn.Module):
    """CNN policy mapping pixel observations to action logits."""

    def __init__(
        self,
        obs_shape: tuple[int, int, int] = (4, 84, 84),
        n_actions: int = 2,
    ):
        super().__init__()
        if n_actions < 1:
            raise ValueError(f"n_actions must be positive, got {n_actions!r}")
        self.backbone = _ConvBackbone(obs_shape)
        self.head = nn.Sequential(
            nn.Linear(self.backbone.out_dim, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(obs))


class CNNValueNet(nn.Module):
    """CNN value network mapping pixel observations to state values."""

    def __init__(self, obs_shape: tuple[int, int, int] = (4, 84, 84)):
        super().__init__()
        self.backbone = _ConvBackbone(obs_shape)
        self.head = nn.Sequential(
            nn.Linear(self.backbone.out_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(obs)).squeeze(-1)


class SharedCNNNet(nn.Module):
    """Shared-trunk CNN actor-critic for pixel observations.

    Four 3x3 stride-2 convolutions feed a shared 512-unit linear layer; the
    actor and critic heads read from that shared feature vector. Weights use
    orthogonal initialization (sqrt(2) for the trunk, gain 0.01 for the policy
    head, gain 1.0 for the value head).
    """

    def __init__(
        self,
        obs_shape: tuple[int, int, int] = (4, 84, 84),
        n_actions: int = 2,
    ):
        super().__init__()
        if len(obs_shape) != 3 or any(int(v) < 1 for v in obs_shape):
            raise ValueError(
                f"obs_shape must be (C, H, W) with positive sizes, got {obs_shape!r}"
            )
        if n_actions < 1:
            raise ValueError(f"n_actions must be positive, got {n_actions!r}")
        channels, height, width = (int(v) for v in obs_shape)
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        try:
            with torch.no_grad():
                dummy = torch.zeros(1, channels, height, width)
                conv_out = self.conv(dummy)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(
                f"obs_shape {obs_shape!r} is too small for the shared CNN trunk"
            ) from exc
        if conv_out.ndim != 2 or conv_out.shape[1] < 1:
            raise ValueError(
                f"obs_shape {obs_shape!r} is too small for the shared CNN trunk"
            )
        feat_dim = int(conv_out.shape[1])
        self.linear = nn.Linear(feat_dim, 512)
        self.actor = nn.Linear(512, n_actions)
        self.critic = nn.Linear(512, 1)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        trunk_gain = math.sqrt(2.0)
        for module in self.conv:
            if isinstance(module, nn.Conv2d):
                nn.init.orthogonal_(module.weight, trunk_gain)
                nn.init.constant_(module.bias, 0.0)
        nn.init.orthogonal_(self.linear.weight, trunk_gain)
        nn.init.constant_(self.linear.bias, 0.0)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.constant_(self.actor.bias, 0.0)
        nn.init.orthogonal_(self.critic.weight, 1.0)
        nn.init.constant_(self.critic.bias, 0.0)

    def _features(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(self.conv(obs)))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return action logits for ``obs`` (usable as a policy module)."""
        return self.actor(self._features(obs))

    def values(self, obs: torch.Tensor) -> torch.Tensor:
        """Return state values with shape ``(B,)``."""
        return self.critic(self._features(obs)).squeeze(-1)

    def forward_policy_value(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits, values)`` from a single shared feature pass."""
        features = self._features(obs)
        logits = self.actor(features)
        values = self.critic(features).squeeze(-1)
        return logits, values
