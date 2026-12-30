"""Configuration for Super Mario Bros. pixel PPO training."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from ppo.core.config import PixelPPOConfig

VALID_ACTION_SETS = ("SIMPLE_MOVEMENT", "RIGHT_ONLY", "COMPLEX_MOVEMENT")
VALID_REWARD_MODES = ("score", "progress", "env")


@dataclass
class MarioPPOConfig(PixelPPOConfig):
    """Pixel PPO configuration with Mario environment and reward controls."""

    env_id: str = "SuperMarioBros-1-1-v0"
    num_steps: int = 512
    update_epochs: int = 10
    minibatch_size: int = 64
    total_timesteps: int = 1_000_000
    gamma: float = 0.9
    gae_lambda: float = 1.0
    lr: float = 1e-4
    ent_coef: float = 0.01
    clip_coef: float = 0.2
    eval_every: int = 20
    eval_episodes: int = 1
    max_episode_steps: Optional[int] = 4500
    action_set: str = "SIMPLE_MOVEMENT"
    reward_shaping: bool = True
    reward_mode: str = "score"
    async_env: bool = True
    raw_reward_scale: float = 0.1
    score_coef: float = 0.0025
    terminal_bonus: float = 5.0
    progress_coef: float = 0.02
    completion_bonus: float = 50.0
    death_penalty: float = -10.0
    time_penalty: float = -0.001
    stuck_patience: Optional[int] = None
    stuck_penalty: float = -5.0
    timeout_penalty: float = -1.0
    clip_reward: Optional[float] = None

    def validate(self) -> None:
        super().validate()
        if self.action_set not in VALID_ACTION_SETS:
            raise ValueError(
                f"action_set must be one of {VALID_ACTION_SETS}, "
                f"got {self.action_set!r}"
            )
        if self.reward_mode not in VALID_REWARD_MODES:
            raise ValueError(
                f"reward_mode must be one of {VALID_REWARD_MODES}, "
                f"got {self.reward_mode!r}"
            )
        for name in ("reward_shaping", "async_env"):
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean, got {value!r}")
        for name in (
            "raw_reward_scale",
            "score_coef",
            "terminal_bonus",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(
                    f"{name} must be a finite non-negative number, got {value!r}"
                )
        for name in (
            "progress_coef",
            "completion_bonus",
            "death_penalty",
            "time_penalty",
            "stuck_penalty",
            "timeout_penalty",
        ):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        if self.stuck_patience is not None and (
            not isinstance(self.stuck_patience, int) or self.stuck_patience < 1
        ):
            raise ValueError(
                "stuck_patience must be a positive integer or None, "
                f"got {self.stuck_patience!r}"
            )
        if self.clip_reward is not None and (
            not isinstance(self.clip_reward, (int, float))
            or not math.isfinite(float(self.clip_reward))
            or self.clip_reward <= 0
        ):
            raise ValueError(
                "clip_reward must be a positive number or None, "
                f"got {self.clip_reward!r}"
            )
