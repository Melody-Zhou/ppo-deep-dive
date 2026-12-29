"""Environment construction helpers for single and vectorized rollouts."""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
from gymnasium.vector import AutoresetMode, SyncVectorEnv


def make_env(
    env_id: str,
    seed: int,
    max_episode_steps: Optional[int] = None,
    render_mode: Optional[str] = None,
) -> gym.Env:
    """Create a single seeded environment."""
    kwargs = {}
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = max_episode_steps
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    env = gym.make(env_id, **kwargs)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def make_vec_env(
    env_id: str,
    num_envs: int,
    max_episode_steps: Optional[int] = None,
) -> SyncVectorEnv:
    """Create synchronized vectorized environments with same-step auto-reset.

    The caller must call ``envs.reset(seed=...)`` before collecting rollouts.
    ``AutoresetMode.SAME_STEP`` resets finished environments immediately and
    exposes the final observation in ``infos["final_obs"]`` for bootstrapping.
    """
    if num_envs < 1:
        raise ValueError(f"num_envs must be positive, got {num_envs}")

    kwargs = {}
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = max_episode_steps

    def thunk() -> gym.Env:
        return gym.make(env_id, **kwargs)

    return SyncVectorEnv(
        [thunk for _ in range(num_envs)],
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
