"""Configuration for vectorized PPO training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class PPOConfig:
    env_id: str = "LunarLander-v3"
    seed: int = 1

    # Vectorized rollout settings
    num_envs: int = 8
    total_timesteps: int = 2_000_000
    num_steps: int = 128          # steps collected per environment per update
    update_epochs: int = 4        # passes over each rollout
    minibatch_size: int = 128     # flattened minibatch size

    # PPO optimization settings
    gamma: float = 0.999
    gae_lambda: float = 0.98
    use_clip: bool = True
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    lr: float = 3e-4
    anneal_lr: bool = True
    max_grad_norm: float = 0.5
    norm_adv: bool = True

    # Ablation / stability switches
    bootstrap_mode: str = "correct"  # "correct" uses final_obs; "reset_obs" is a controlled bug
    target_kl: Optional[float] = None

    # Environment / evaluation settings
    max_episode_steps: Optional[int] = None
    eval_every: int = 200         # evaluate every N updates
    eval_episodes: int = 50
    device: str = "cpu"

    @property
    def batch_size(self) -> int:
        return self.num_steps * self.num_envs

    @property
    def num_updates(self) -> int:
        return self.total_timesteps // self.batch_size

    def validate(self) -> None:
        """Validate configuration values before training."""
        if not self.env_id:
            raise ValueError("env_id must be non-empty")
        if not isinstance(self.num_envs, int) or self.num_envs < 1:
            raise ValueError(f"num_envs must be a positive integer, got {self.num_envs!r}")
        for name in (
            "num_steps",
            "update_epochs",
            "minibatch_size",
            "eval_every",
            "eval_episodes",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.total_timesteps < self.batch_size:
            raise ValueError(
                "total_timesteps must be at least num_steps * num_envs "
                f"({self.batch_size}), got {self.total_timesteps}"
            )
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
        if self.bootstrap_mode not in ("correct", "reset_obs"):
            raise ValueError(
                "bootstrap_mode must be 'correct' or 'reset_obs', "
                f"got {self.bootstrap_mode!r}"
            )
        if self.target_kl is not None and self.target_kl <= 0.0:
            raise ValueError("target_kl must be positive or None")


@dataclass
class PixelPPOConfig(PPOConfig):
    """PPO configuration for pixel observations with frame preprocessing."""

    env_id: str = ""
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 2.5e-4
    minibatch_size: int = 256
    total_timesteps: int = 1_000_000
    eval_every: int = 50
    eval_episodes: int = 5
    frame_size: int = 84
    frame_stack: int = 4
    frame_skip: int = 4

    @property
    def obs_shape(self) -> tuple[int, int, int]:
        return (self.frame_stack, self.frame_size, self.frame_size)

    def validate(self) -> None:
        super().validate()
        if not isinstance(self.frame_size, int) or self.frame_size < 36:
            raise ValueError(
                "frame_size must be an integer >= 36 for the CNN backbone, "
                f"got {self.frame_size!r}"
            )
        for name in ("frame_stack", "frame_skip"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
