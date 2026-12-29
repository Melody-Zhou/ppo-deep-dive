"""Pixel observation wrappers and vectorized pixel environment helpers."""

from __future__ import annotations

from collections import deque
from typing import Callable, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from PIL import Image


class FrameSkip(gym.Wrapper):
    """Repeat each action for ``skip`` frames and sum the rewards."""

    def __init__(self, env: gym.Env, skip: int = 4):
        super().__init__(env)
        if not isinstance(skip, int) or skip < 1:
            raise ValueError(f"skip must be a positive integer, got {skip!r}")
        self.skip = skip

    def step(self, action):
        total_reward = 0.0
        obs = None
        terminated = False
        truncated = False
        info: dict = {}
        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


class GrayResize(gym.ObservationWrapper):
    """Convert RGB frames to grayscale, resize, and scale to [0, 1]."""

    def __init__(self, env: gym.Env, frame_size: int = 84):
        super().__init__(env)
        if not isinstance(frame_size, int) or frame_size < 1:
            raise ValueError(
                f"frame_size must be a positive integer, got {frame_size!r}"
            )
        self.frame_size = frame_size
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(frame_size, frame_size),
            dtype=np.float32,
        )

    def observation(self, observation):
        arr = np.asarray(observation)
        if arr.ndim == 2:
            image = Image.fromarray(arr.astype(np.uint8))
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            image = Image.fromarray(arr[..., 0].astype(np.uint8))
        elif arr.ndim == 3 and arr.shape[-1] >= 3:
            image = Image.fromarray(arr[..., :3].astype(np.uint8)).convert("L")
        else:
            raise ValueError(
                f"expected grayscale/RGB image observation, got shape {arr.shape!r}"
            )
        if image.size != (self.frame_size, self.frame_size):
            image = image.resize(
                (self.frame_size, self.frame_size),
                Image.Resampling.BILINEAR,
            )
        return np.asarray(image, dtype=np.float32) / 255.0


class FrameStack(gym.Wrapper):
    """Stack the most recent frames along a new leading axis."""

    def __init__(self, env: gym.Env, stack_size: int = 4):
        super().__init__(env)
        if not isinstance(stack_size, int) or stack_size < 1:
            raise ValueError(
                f"stack_size must be a positive integer, got {stack_size!r}"
            )
        if not isinstance(env.observation_space, spaces.Box):
            raise TypeError("FrameStack expects a Box observation space")
        self.stack_size = stack_size
        base = env.observation_space
        shape = (stack_size, *base.shape)
        low = np.broadcast_to(base.low, shape).astype(np.float32)
        high = np.broadcast_to(base.high, shape).astype(np.float32)
        self.observation_space = spaces.Box(
            low=low,
            high=high,
            shape=shape,
            dtype=np.float32,
        )
        self._frames: deque[np.ndarray] = deque(maxlen=stack_size)

    def _get_obs(self) -> np.ndarray:
        return np.stack(self._frames, axis=0).astype(np.float32, copy=False)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs_arr = np.asarray(obs, dtype=np.float32)
        self._frames.clear()
        for _ in range(self.stack_size):
            self._frames.append(obs_arr.copy())
        return self._get_obs(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(np.asarray(obs, dtype=np.float32).copy())
        return self._get_obs(), reward, terminated, truncated, info


def apply_pixel_wrappers(
    env: gym.Env,
    frame_size: int = 84,
    frame_stack: int = 4,
    frame_skip: int = 4,
) -> gym.Env:
    """Apply FrameSkip, GrayResize, and FrameStack in that order."""
    env = FrameSkip(env, frame_skip)
    env = GrayResize(env, frame_size)
    env = FrameStack(env, frame_stack)
    return env


def make_pixel_vec_env(
    env_fns: Sequence[Callable[[], gym.Env]],
    frame_size: int = 84,
    frame_stack: int = 4,
    frame_skip: int = 4,
) -> SyncVectorEnv:
    """Create a SAME_STEP SyncVectorEnv with pixel preprocessing."""
    if not env_fns:
        raise ValueError("env_fns must contain at least one environment factory")
    thunks = [
        (
            lambda fn=fn: apply_pixel_wrappers(
                fn(),
                frame_size=frame_size,
                frame_stack=frame_stack,
                frame_skip=frame_skip,
            )
        )
        for fn in env_fns
    ]
    return SyncVectorEnv(thunks, autoreset_mode=AutoresetMode.SAME_STEP)
