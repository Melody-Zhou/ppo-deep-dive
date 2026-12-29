"""CNN policy and value networks for pixel observations."""

from __future__ import annotations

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
