"""Super Mario Bros. environment factories with pixel preprocessing."""

from __future__ import annotations

from functools import partial
from typing import Optional

import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv

from ppo.core.pixel import apply_pixel_wrappers
from ppo.mario.config import VALID_REWARD_MODES, MarioPPOConfig
from ppo.mario.wrappers import (
    MarioRewardWrapper,
    MarioScoreRewardWrapper,
)

ENV_ID = "SuperMarioBros-1-1-v0"
ACTION_SETS = ("SIMPLE_MOVEMENT", "RIGHT_ONLY", "COMPLEX_MOVEMENT")


def _get_actions(action_set: str):
    import gym_super_mario_bros  # noqa: F401
    from gym_super_mario_bros.actions import (
        COMPLEX_MOVEMENT,
        RIGHT_ONLY,
        SIMPLE_MOVEMENT,
    )

    mapping = {
        "SIMPLE_MOVEMENT": SIMPLE_MOVEMENT,
        "RIGHT_ONLY": RIGHT_ONLY,
        "COMPLEX_MOVEMENT": COMPLEX_MOVEMENT,
    }
    if action_set not in mapping:
        raise ValueError(
            f"action_set must be one of {tuple(mapping)}, got {action_set!r}"
        )
    return mapping[action_set]


def get_action_meanings(action_set: str = "SIMPLE_MOVEMENT") -> list[str]:
    """Return human-readable action labels for the selected Mario action set."""
    return [" ".join(action) for action in _get_actions(action_set)]


def _make_mario_base_env(
    env_id: str = ENV_ID,
    render_mode: Optional[str] = None,
    max_episode_steps: Optional[int] = 4500,
    action_set: str = "SIMPLE_MOVEMENT",
    reward_shaping: bool = True,
    reward_mode: str = "score",
    raw_reward_scale: float = 0.1,
    score_coef: float = 0.0025,
    terminal_bonus: float = 5.0,
    progress_coef: float = 0.02,
    completion_bonus: float = 50.0,
    death_penalty: float = -10.0,
    time_penalty: float = -0.001,
    stuck_patience: Optional[int] = None,
    stuck_penalty: float = -5.0,
    timeout_penalty: float = -1.0,
    clip_reward: Optional[float] = None,
) -> gym.Env:
    """Create the raw Mario env with JoypadSpace and reward wrappers.

    ``reward_mode`` selects the reward transform: ``"score"`` wraps the base
    env with score-delta/terminal-bonus shaping, ``"progress"`` uses
    :class:`MarioRewardWrapper` progress shaping, and ``"env"`` passes the raw
    environment reward through. ``reward_shaping=False`` forces ``"env"``.
    """
    if reward_mode not in VALID_REWARD_MODES:
        raise ValueError(
            f"reward_mode must be one of {VALID_REWARD_MODES}, got {reward_mode!r}"
        )
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace

    actions = _get_actions(action_set)

    kwargs: dict = {}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = max_episode_steps
    env = gym_super_mario_bros.make(env_id, **kwargs)
    try:
        env = JoypadSpace(env, actions)
        effective_mode = reward_mode if reward_shaping else "env"
        env = MarioRewardWrapper(
            env,
            shaping=(effective_mode == "progress"),
            progress_coef=progress_coef,
            completion_bonus=completion_bonus,
            death_penalty=death_penalty,
            time_penalty=time_penalty,
            stuck_patience=stuck_patience,
            stuck_penalty=stuck_penalty,
            timeout_penalty=timeout_penalty,
            clip_reward=clip_reward,
        )
        if effective_mode == "score":
            env = MarioScoreRewardWrapper(
                env,
                raw_scale=raw_reward_scale,
                score_coef=score_coef,
                terminal_bonus=terminal_bonus,
                clip_reward=clip_reward,
            )
        return env
    except Exception:
        env.close()
        raise


def _wrap_mario_pixels(
    env: gym.Env,
    frame_size: int = 84,
    frame_stack: int = 4,
    frame_skip: int = 4,
) -> gym.Env:
    """Apply frame-skip, grayscale resize, and frame stacking."""
    return apply_pixel_wrappers(
        env,
        frame_size=frame_size,
        frame_stack=frame_stack,
        frame_skip=frame_skip,
    )


def _make_mario_env_thunk(
    env_id: str = ENV_ID,
    max_episode_steps: Optional[int] = 4500,
    action_set: str = "SIMPLE_MOVEMENT",
    frame_size: int = 84,
    frame_stack: int = 4,
    frame_skip: int = 4,
    reward_shaping: bool = True,
    reward_mode: str = "score",
    raw_reward_scale: float = 0.1,
    score_coef: float = 0.0025,
    terminal_bonus: float = 5.0,
    progress_coef: float = 0.02,
    completion_bonus: float = 50.0,
    death_penalty: float = -10.0,
    time_penalty: float = -0.001,
    stuck_patience: Optional[int] = None,
    stuck_penalty: float = -5.0,
    timeout_penalty: float = -1.0,
    clip_reward: Optional[float] = None,
) -> gym.Env:
    """Picklable factory for one pixel-preprocessed Mario environment."""
    base = _make_mario_base_env(
        env_id=env_id,
        max_episode_steps=max_episode_steps,
        action_set=action_set,
        reward_shaping=reward_shaping,
        reward_mode=reward_mode,
        raw_reward_scale=raw_reward_scale,
        score_coef=score_coef,
        terminal_bonus=terminal_bonus,
        progress_coef=progress_coef,
        completion_bonus=completion_bonus,
        death_penalty=death_penalty,
        time_penalty=time_penalty,
        stuck_patience=stuck_patience,
        stuck_penalty=stuck_penalty,
        timeout_penalty=timeout_penalty,
        clip_reward=clip_reward,
    )
    return _wrap_mario_pixels(
        base,
        frame_size=frame_size,
        frame_stack=frame_stack,
        frame_skip=frame_skip,
    )


def make_mario_env(
    env_id: str = ENV_ID,
    render_mode: Optional[str] = None,
    max_episode_steps: Optional[int] = 4500,
    action_set: str = "SIMPLE_MOVEMENT",
    frame_size: int = 84,
    frame_stack: int = 4,
    frame_skip: int = 4,
    reward_shaping: bool = True,
    reward_mode: str = "score",
    raw_reward_scale: float = 0.1,
    score_coef: float = 0.0025,
    terminal_bonus: float = 5.0,
    progress_coef: float = 0.02,
    completion_bonus: float = 50.0,
    death_penalty: float = -10.0,
    time_penalty: float = -0.001,
    stuck_patience: Optional[int] = None,
    stuck_penalty: float = -5.0,
    timeout_penalty: float = -1.0,
    clip_reward: Optional[float] = None,
) -> gym.Env:
    """Create a single Mario environment with pixel preprocessing."""
    env = _make_mario_base_env(
        env_id=env_id,
        render_mode=render_mode,
        max_episode_steps=max_episode_steps,
        action_set=action_set,
        reward_shaping=reward_shaping,
        reward_mode=reward_mode,
        raw_reward_scale=raw_reward_scale,
        score_coef=score_coef,
        terminal_bonus=terminal_bonus,
        progress_coef=progress_coef,
        completion_bonus=completion_bonus,
        death_penalty=death_penalty,
        time_penalty=time_penalty,
        stuck_patience=stuck_patience,
        stuck_penalty=stuck_penalty,
        timeout_penalty=timeout_penalty,
        clip_reward=clip_reward,
    )
    return _wrap_mario_pixels(
        env,
        frame_size=frame_size,
        frame_stack=frame_stack,
        frame_skip=frame_skip,
    )


def make_mario_vec_env(cfg: MarioPPOConfig):
    """Create a SAME_STEP vectorized Mario environment with pixel wrappers.

    Uses :class:`AsyncVectorEnv` worker processes when ``cfg.async_env`` is
    True (default), parallelizing CPU/Python-bound NES emulators, and
    :class:`SyncVectorEnv` when False. Both receive the same picklable
    ``_make_mario_env_thunk`` partials and preserve SAME_STEP auto-reset /
    ``final_obs`` semantics. Callers must call ``envs.close()``.
    """
    env_kwargs: dict = {
        "env_id": cfg.env_id,
        "max_episode_steps": cfg.max_episode_steps,
        "action_set": cfg.action_set,
        "frame_size": cfg.frame_size,
        "frame_stack": cfg.frame_stack,
        "frame_skip": cfg.frame_skip,
        "reward_shaping": cfg.reward_shaping,
        "reward_mode": cfg.reward_mode,
        "raw_reward_scale": cfg.raw_reward_scale,
        "score_coef": cfg.score_coef,
        "terminal_bonus": cfg.terminal_bonus,
        "progress_coef": cfg.progress_coef,
        "completion_bonus": cfg.completion_bonus,
        "death_penalty": cfg.death_penalty,
        "time_penalty": cfg.time_penalty,
        "stuck_patience": cfg.stuck_patience,
        "stuck_penalty": cfg.stuck_penalty,
        "timeout_penalty": cfg.timeout_penalty,
        "clip_reward": cfg.clip_reward,
    }
    thunks = [
        partial(_make_mario_env_thunk, **env_kwargs)
        for _ in range(cfg.num_envs)
    ]
    if cfg.async_env:
        return AsyncVectorEnv(thunks, autoreset_mode=AutoresetMode.SAME_STEP)
    return SyncVectorEnv(thunks, autoreset_mode=AutoresetMode.SAME_STEP)


def make_mario_env_from_config(
    config: dict,
    render_mode: Optional[str] = None,
    max_episode_steps: Optional[int] = None,
) -> gym.Env:
    """Create a single Mario env from a saved configuration dictionary."""
    episode_limit = config.get("max_episode_steps", 4500)
    if max_episode_steps is not None:
        episode_limit = max_episode_steps
    return make_mario_env(
        env_id=config.get("env_id", ENV_ID),
        render_mode=render_mode,
        max_episode_steps=episode_limit,
        action_set=config.get("action_set", "SIMPLE_MOVEMENT"),
        frame_size=int(config.get("frame_size", 84)),
        frame_stack=int(config.get("frame_stack", 4)),
        frame_skip=int(config.get("frame_skip", 4)),
        reward_shaping=bool(config.get("reward_shaping", True)),
        reward_mode=str(config.get("reward_mode", "score")),
        raw_reward_scale=float(config.get("raw_reward_scale", 0.1)),
        score_coef=float(config.get("score_coef", 0.0025)),
        terminal_bonus=float(config.get("terminal_bonus", 5.0)),
        progress_coef=float(config.get("progress_coef", 0.02)),
        completion_bonus=float(config.get("completion_bonus", 50.0)),
        death_penalty=float(config.get("death_penalty", -10.0)),
        time_penalty=float(config.get("time_penalty", -0.001)),
        stuck_patience=config.get("stuck_patience"),
        stuck_penalty=float(config.get("stuck_penalty", -5.0)),
        timeout_penalty=float(config.get("timeout_penalty", -1.0)),
        clip_reward=config.get("clip_reward"),
    )
