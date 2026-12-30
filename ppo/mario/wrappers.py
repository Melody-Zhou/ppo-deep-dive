"""Mario-specific reward shaping and episode metric helpers."""

from __future__ import annotations

import math
from typing import Optional

import gymnasium as gym
import numpy as np


class MarioRewardWrapper(gym.Wrapper):
    """Transform Mario rewards and annotate info with training/eval stats.

    With ``shaping=True``, the environment reward is replaced by a compact
    progress-based reward:
    ``progress_delta * progress_coef + time_penalty`` plus a completion bonus
    on first ``flag_get``, a death penalty on termination without flag_get,
    and a stuck/timeout penalty on corresponding truncation. With
    ``shaping=False``, the original environment reward passes through
    unchanged (an explicit ablation).
    """

    def __init__(
        self,
        env: gym.Env,
        shaping: bool = True,
        progress_coef: float = 0.02,
        completion_bonus: float = 50.0,
        death_penalty: float = -10.0,
        time_penalty: float = -0.001,
        stuck_patience: Optional[int] = None,
        stuck_penalty: float = -5.0,
        timeout_penalty: float = -1.0,
        clip_reward: Optional[float] = None,
    ):
        super().__init__(env)
        if stuck_patience is not None and (
            not isinstance(stuck_patience, int) or stuck_patience < 1
        ):
            raise ValueError(
                "stuck_patience must be a positive integer or None, "
                f"got {stuck_patience!r}"
            )
        if clip_reward is not None and (
            not isinstance(clip_reward, (int, float)) or clip_reward <= 0
        ):
            raise ValueError(
                f"clip_reward must be a positive number or None, got {clip_reward!r}"
            )
        self.shaping = bool(shaping)
        self.progress_coef = float(progress_coef)
        self.completion_bonus = float(completion_bonus)
        self.death_penalty = float(death_penalty)
        self.time_penalty = float(time_penalty)
        self.stuck_patience = stuck_patience
        self.stuck_penalty = float(stuck_penalty)
        self.timeout_penalty = float(timeout_penalty)
        self.clip_reward = None if clip_reward is None else float(clip_reward)
        self._max_x_pos = 0
        self._frames_since_progress = 0
        self._completion_rewarded = False
        self._episode_raw_return = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._max_x_pos = int(info.get("x_pos", 0)) if isinstance(info, dict) else 0
        self._frames_since_progress = 0
        self._completion_rewarded = False
        self._episode_raw_return = 0.0
        return obs, info

    def step(self, action):
        obs, raw_reward, terminated, truncated, info = self.env.step(action)
        raw_reward = float(raw_reward)
        self._episode_raw_return += raw_reward
        info = dict(info)

        x_pos = int(info.get("x_pos", 0))
        progress = max(0, x_pos - self._max_x_pos)
        if progress > 0:
            self._max_x_pos = x_pos
            self._frames_since_progress = 0
        else:
            self._frames_since_progress += 1

        flag_get = bool(info.get("flag_get", False))
        stuck = False
        if (
            self.stuck_patience is not None
            and not terminated
            and not truncated
            and self._frames_since_progress >= self.stuck_patience
        ):
            truncated = True
            stuck = True

        reward = raw_reward
        if self.shaping:
            reward = progress * self.progress_coef + self.time_penalty
            if flag_get:
                if not self._completion_rewarded:
                    reward += self.completion_bonus
                    self._completion_rewarded = True
            elif terminated:
                reward += self.death_penalty
            elif stuck:
                reward += self.stuck_penalty
            elif truncated:
                reward += self.timeout_penalty
            if self.clip_reward is not None:
                reward = float(np.clip(reward, -self.clip_reward, self.clip_reward))

        info["mario_raw_reward"] = raw_reward
        info["mario_raw_return"] = float(self._episode_raw_return)
        info["mario_reward"] = float(reward)
        info["mario_progress"] = float(progress)
        info["mario_max_x_pos"] = int(self._max_x_pos)
        info["mario_stuck"] = bool(stuck)
        return obs, float(reward), bool(terminated), bool(truncated), info


class MarioScoreRewardWrapper(gym.Wrapper):
    """Score-based Mario reward shaping.

    The shaped reward is ``raw_scale * raw_reward + score_coef * score_delta``
    plus ``terminal_bonus`` on episode end if ``flag_get`` else minus
    ``terminal_bonus``. With ``raw_scale=0.1``, ``score_coef=0.0025`` and
    ``terminal_bonus=5.0`` this matches
    ``(raw_reward + score_delta / 40 +/- 50) / 10``. If ``clip_reward`` is
    set, the final shaped reward is symmetrically clipped to
    ``[-clip_reward, clip_reward]``.
    """

    def __init__(
        self,
        env: gym.Env,
        raw_scale: float = 0.1,
        score_coef: float = 0.0025,
        terminal_bonus: float = 5.0,
        clip_reward: Optional[float] = None,
    ):
        super().__init__(env)
        for name, value in (
            ("raw_scale", raw_scale),
            ("score_coef", score_coef),
            ("terminal_bonus", terminal_bonus),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(
                    f"{name} must be a finite non-negative number, got {value!r}"
                )
        if clip_reward is not None and (
            isinstance(clip_reward, bool)
            or not isinstance(clip_reward, (int, float))
            or not math.isfinite(float(clip_reward))
            or float(clip_reward) <= 0.0
        ):
            raise ValueError(
                "clip_reward must be a finite positive number or None, "
                f"got {clip_reward!r}"
            )
        self.raw_scale = float(raw_scale)
        self.score_coef = float(score_coef)
        self.terminal_bonus = float(terminal_bonus)
        self.clip_reward = None if clip_reward is None else float(clip_reward)
        self._last_score = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_score = (
            int(info.get("score", 0)) if isinstance(info, dict) else 0
        )
        return obs, info

    def step(self, action):
        obs, raw_reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        score = int(info.get("score", 0))
        score_delta = score - self._last_score
        reward = float(raw_reward) * self.raw_scale + score_delta * self.score_coef
        self._last_score = score
        if terminated or truncated:
            if info.get("flag_get", False):
                reward += self.terminal_bonus
            else:
                reward -= self.terminal_bonus
        if self.clip_reward is not None:
            reward = float(np.clip(reward, -self.clip_reward, self.clip_reward))
        reward = float(reward)
        info["mario_reward"] = reward
        info["mario_score_delta"] = float(score_delta)
        return obs, reward, bool(terminated), bool(truncated), info


def mario_episode_metrics(infos: list[dict]) -> dict:
    """Extract per-episode Mario metrics from step info dictionaries."""
    if not infos:
        raise ValueError("infos must contain at least one step")
    last = infos[-1]
    x_positions = [float(info.get("x_pos", 0)) for info in infos]
    x_pos_max_values = [float(info.get("x_pos_max", 0)) for info in infos]
    max_x_pos = max(x_positions + x_pos_max_values)
    flag_get = any(bool(info.get("flag_get", False)) for info in infos)
    stuck = any(bool(info.get("mario_stuck", False)) for info in infos)
    if "mario_raw_return" in last:
        raw_return = float(last["mario_raw_return"])
    else:
        raw_return = float(
            sum(float(info.get("mario_raw_reward", 0.0)) for info in infos)
        )
    return {
        "flag_get": float(flag_get),
        "max_x_pos": float(max_x_pos),
        "score": float(last.get("score", 0)),
        "time": float(last.get("time", 0)),
        "raw_return": float(raw_return),
        "stuck": float(stuck),
    }
