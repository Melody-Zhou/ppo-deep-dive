"""Tests for Mario-specific wrappers, metrics, config, and training smoke."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import gymnasium as gym
from gymnasium import spaces

from ppo.mario.wrappers import (
    MarioRewardWrapper,
    MarioScoreRewardWrapper,
    mario_episode_metrics,
)


class ScriptedMarioEnv(gym.Env):
    """Fake Mario-like env returning scripted rewards and info dicts."""

    def __init__(self, script, obs_shape=(4, 4, 3)):
        super().__init__()
        self.observation_space = spaces.Box(
            low=0, high=255, shape=obs_shape, dtype=np.uint8
        )
        self.action_space = spaces.Discrete(7)
        self.script = list(script)
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        reset_info = dict(self.script[0][3]) if self.script else {}
        return np.zeros(self.observation_space.shape, dtype=np.uint8), reset_info

    def step(self, action):
        raw_reward, terminated, truncated, info = self.script[
            min(self.steps, len(self.script) - 1)
        ]
        self.steps += 1
        obs = np.full(
            self.observation_space.shape,
            min(255, self.steps * 10),
            dtype=np.uint8,
        )
        return obs, raw_reward, terminated, truncated, dict(info)


def test_mario_reward_wrapper_progress_time_and_death():
    script = [
        (0.0, False, False, {"x_pos": 40}),
        (0.0, False, False, {"x_pos": 50}),
        (1.0, False, False, {"x_pos": 50}),
        (2.0, True, False, {"x_pos": 50, "flag_get": False}),
    ]
    env = MarioRewardWrapper(
        ScriptedMarioEnv(script),
        shaping=True,
        progress_coef=0.1,
        completion_bonus=20.0,
        death_penalty=-5.0,
        time_penalty=-0.01,
    )
    env.reset(seed=0)

    _, reward1, *_ = env.step(0)
    assert reward1 == pytest.approx(-0.01)

    _, reward2, terminated2, truncated2, info2 = env.step(0)
    assert reward2 == pytest.approx(10 * 0.1 - 0.01)
    assert not terminated2 and not truncated2
    assert info2["mario_raw_reward"] == 0.0
    assert info2["mario_raw_return"] == 0.0
    assert info2["mario_max_x_pos"] == 50
    assert info2["mario_stuck"] is False

    _, reward3, *_ = env.step(0)
    assert reward3 == pytest.approx(-0.01)
    _, reward4, terminated4, *_ = env.step(0)
    assert terminated4 is True
    assert reward4 == pytest.approx(-0.01 - 5.0)


def test_mario_reward_wrapper_completion_bonus_and_clipping():
    script = [
        (0.0, False, False, {"x_pos": 40}),
        (0.0, True, False, {"x_pos": 50, "flag_get": True}),
    ]
    env = MarioRewardWrapper(
        ScriptedMarioEnv(script),
        shaping=True,
        progress_coef=0.1,
        completion_bonus=20.0,
        death_penalty=-5.0,
        time_penalty=-0.01,
        clip_reward=10.0,
    )
    env.reset(seed=0)
    env.step(0)
    _, reward, terminated, _, info = env.step(0)
    assert terminated is True
    assert reward == pytest.approx(10.0)
    assert info["mario_reward"] == pytest.approx(10.0)


def test_mario_reward_wrapper_defaults_discourage_fast_death_and_reward_completion():
    class OneStepMarioEnv(gym.Env):
        """Fake env that resets at x_pos=40 and ends after one scripted step."""

        def __init__(self, x_pos, flag_get=False):
            super().__init__()
            self.observation_space = spaces.Box(
                low=0, high=255, shape=(4, 4, 3), dtype=np.uint8
            )
            self.action_space = spaces.Discrete(7)
            self.x_pos = x_pos
            self.flag_get = flag_get

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            obs = np.zeros(self.observation_space.shape, dtype=np.uint8)
            return obs, {"x_pos": 40}

        def step(self, action):
            obs = np.zeros(self.observation_space.shape, dtype=np.uint8)
            info = {"x_pos": self.x_pos, "flag_get": self.flag_get}
            return obs, 0.0, True, False, info

    death_env = MarioRewardWrapper(OneStepMarioEnv(x_pos=296, flag_get=False))
    death_env.reset(seed=0)
    _, death_reward, terminated, _, _ = death_env.step(0)
    assert terminated is True
    assert death_reward == pytest.approx(256 * 0.02 - 0.001 - 10.0)
    assert death_reward < 0

    completion_env = MarioRewardWrapper(OneStepMarioEnv(x_pos=3000, flag_get=True))
    completion_env.reset(seed=0)
    _, completion_reward, terminated, _, _ = completion_env.step(0)
    assert terminated is True
    assert completion_reward == pytest.approx(2960 * 0.02 - 0.001 + 50.0)
    assert completion_reward > 0


def test_mario_reward_wrapper_no_shaping_passes_raw_reward():
    script = [
        (2.5, False, False, {"x_pos": 40}),
        (-1.0, True, False, {"x_pos": 40, "flag_get": False}),
    ]
    env = MarioRewardWrapper(
        ScriptedMarioEnv(script),
        shaping=False,
        clip_reward=1.0,
    )
    env.reset(seed=0)
    _, reward1, *_ = env.step(0)
    _, reward2, terminated, _, info = env.step(0)
    assert reward1 == pytest.approx(2.5)
    assert reward2 == pytest.approx(-1.0)
    assert terminated is True
    assert info["mario_raw_return"] == pytest.approx(1.5)


def test_mario_reward_wrapper_stuck_truncates_and_resets():
    script = [(0.0, False, False, {"x_pos": 40})]
    env = MarioRewardWrapper(
        ScriptedMarioEnv(script),
        shaping=True,
        time_penalty=-0.01,
        stuck_patience=2,
        stuck_penalty=-3.0,
    )
    env.reset(seed=0)
    _, reward1, terminated1, truncated1, info1 = env.step(0)
    assert not terminated1 and not truncated1
    assert info1["mario_stuck"] is False
    assert reward1 == pytest.approx(-0.01)

    _, reward2, terminated2, truncated2, info2 = env.step(0)
    assert not terminated2 and truncated2 is True
    assert info2["mario_stuck"] is True
    assert reward2 == pytest.approx(-0.01 - 3.0)

    env.reset(seed=0)
    _, reward3, terminated3, truncated3, info3 = env.step(0)
    assert not terminated3 and not truncated3
    assert info3["mario_stuck"] is False
    assert reward3 == pytest.approx(-0.01)


def test_mario_score_reward_wrapper_reset_baseline_delta_and_flag_bonus():
    script = [
        (0.0, False, False, {"score": 100, "flag_get": False}),
        (0.0, False, False, {"score": 100, "flag_get": False}),
        (2.0, False, False, {"score": 140, "flag_get": False}),
        (0.0, True, False, {"score": 200, "flag_get": True}),
    ]
    env = MarioScoreRewardWrapper(
        ScriptedMarioEnv(script),
        raw_scale=0.1,
        score_coef=0.0025,
        terminal_bonus=5.0,
    )
    assert env._last_score == 0
    env.reset(seed=0)
    assert env._last_score == 100

    # No score change and zero raw reward -> zero shaped reward.
    _, reward1, terminated1, truncated1, _ = env.step(0)
    assert reward1 == pytest.approx(0.0)
    assert not terminated1 and not truncated1

    # Still no score change.
    _, reward2, terminated2, truncated2, _ = env.step(0)
    assert reward2 == pytest.approx(0.0)
    assert not terminated2 and not truncated2

    # (2.0 + 40/40) / 10 == 0.3; score delta 40 * 0.0025 == 0.1.
    _, reward3, terminated3, truncated3, info3 = env.step(0)
    assert reward3 == pytest.approx(0.3)
    assert reward3 == pytest.approx((2.0 + 40 / 40 + 0.0) / 10.0)
    assert info3["mario_reward"] == pytest.approx(0.3)
    assert info3["mario_score_delta"] == pytest.approx(40.0)
    assert not terminated3 and not truncated3

    # (0.0 + 60/40 + 50) / 10 == 5.15; matches terminal_bonus scaling.
    _, reward4, terminated4, truncated4, info4 = env.step(0)
    assert terminated4 is True and truncated4 is False
    assert reward4 == pytest.approx(5.15)
    assert reward4 == pytest.approx((0.0 + 60 / 40 + 50.0) / 10.0)
    assert info4["mario_reward"] == pytest.approx(5.15)
    assert info4["mario_score_delta"] == pytest.approx(60.0)
    assert info4["flag_get"] is True


def test_mario_score_reward_wrapper_death_and_timeout_penalties():
    death_script = [
        (1.0, False, False, {"x_pos": 40, "score": 0, "flag_get": False}),
        (0.0, True, False, {"x_pos": 40, "score": 0, "flag_get": False}),
    ]
    death_env = MarioScoreRewardWrapper(ScriptedMarioEnv(death_script))
    death_env.reset(seed=0)
    _, reward1, *_ = death_env.step(0)
    assert reward1 == pytest.approx(0.1)
    _, reward2, terminated2, truncated2, _ = death_env.step(0)
    assert terminated2 is True and truncated2 is False
    assert reward2 == pytest.approx(-5.0)
    assert reward2 == pytest.approx((0.0 + 0.0 - 50.0) / 10.0)

    timeout_script = [
        (0.0, False, False, {"x_pos": 40, "score": 50, "flag_get": False}),
        (4.0, False, True, {"x_pos": 40, "score": 50, "flag_get": False}),
    ]
    timeout_env = MarioScoreRewardWrapper(ScriptedMarioEnv(timeout_script))
    timeout_env.reset(seed=0)
    _, timeout_reward1, *_ = timeout_env.step(0)
    assert timeout_reward1 == pytest.approx(0.0)
    _, timeout_reward2, terminated2, truncated2, _ = timeout_env.step(0)
    assert terminated2 is False and truncated2 is True
    assert timeout_reward2 == pytest.approx(0.4 - 5.0)
    assert timeout_reward2 == pytest.approx((4.0 + 0.0 - 50.0) / 10.0)


def test_mario_score_reward_wrapper_clipping_and_mario_reward_info():
    win_script = [
        (0.0, False, False, {"score": 100, "flag_get": False}),
        (0.0, True, False, {"score": 200, "flag_get": True}),
    ]
    win_env = MarioScoreRewardWrapper(
        ScriptedMarioEnv(win_script), clip_reward=1.0
    )
    win_env.reset(seed=0)
    _, reward1, _, _, info1 = win_env.step(0)
    assert reward1 == pytest.approx(0.0)
    assert info1["mario_reward"] == pytest.approx(0.0)
    _, reward2, terminated2, _, info2 = win_env.step(0)
    assert terminated2 is True
    # 100 * 0.0025 + 5.0 = 5.25 clipped to 1.0.
    assert reward2 == pytest.approx(1.0)
    assert info2["mario_reward"] == pytest.approx(1.0)
    assert info2["mario_score_delta"] == pytest.approx(100.0)

    death_script = [
        (0.0, False, False, {"score": 0}),
        (0.0, True, False, {"score": 0, "flag_get": False}),
    ]
    death_env = MarioScoreRewardWrapper(
        ScriptedMarioEnv(death_script), clip_reward=2.0
    )
    death_env.reset(seed=0)
    _, reward1, _, _, _ = death_env.step(0)
    assert reward1 == pytest.approx(0.0)
    _, reward2, terminated2, _, info2 = death_env.step(0)
    assert terminated2 is True
    # -terminal_bonus = -5.0 clipped to -2.0.
    assert reward2 == pytest.approx(-2.0)
    assert info2["mario_reward"] == pytest.approx(-2.0)


def test_mario_score_reward_wrapper_missing_score_and_validation():
    script = [
        (0.0, False, False, {"x_pos": 40}),
        (0.0, False, False, {"x_pos": 50, "score": 80}),
    ]
    env = MarioScoreRewardWrapper(ScriptedMarioEnv(script))
    env.reset(seed=0)
    assert env._last_score == 0
    _, reward1, *_ = env.step(0)
    assert reward1 == pytest.approx(0.0)
    _, reward2, *_ = env.step(0)
    assert reward2 == pytest.approx(80 * 0.0025)

    for kwargs in (
        {"raw_scale": -0.1},
        {"raw_scale": float("nan")},
        {"score_coef": -0.01},
        {"score_coef": float("inf")},
        {"terminal_bonus": -1.0},
        {"terminal_bonus": float("nan")},
        {"clip_reward": 0.0},
        {"clip_reward": -1.0},
        {"clip_reward": float("nan")},
        {"clip_reward": float("inf")},
    ):
        with pytest.raises(ValueError):
            MarioScoreRewardWrapper(ScriptedMarioEnv(script), **kwargs)


def test_mario_episode_metrics_extracts_episode_summary():
    infos = [
        {
            "x_pos": 40,
            "x_pos_max": 40,
            "flag_get": False,
            "score": 0,
            "time": 400,
            "mario_raw_return": 0.0,
            "mario_stuck": False,
        },
        {
            "x_pos": 120,
            "x_pos_max": 120,
            "flag_get": False,
            "score": 200,
            "time": 350,
            "mario_raw_return": 1.5,
            "mario_stuck": False,
        },
        {
            "x_pos": 180,
            "x_pos_max": 180,
            "flag_get": True,
            "score": 500,
            "time": 300,
            "mario_raw_return": 2.5,
            "mario_stuck": False,
        },
    ]
    metrics = mario_episode_metrics(infos)
    assert metrics == {
        "flag_get": 1.0,
        "max_x_pos": 180.0,
        "score": 500.0,
        "time": 300.0,
        "raw_return": 2.5,
        "stuck": 0.0,
    }
    with pytest.raises(ValueError):
        mario_episode_metrics([])


from ppo.mario.config import MarioPPOConfig


def test_mario_ppo_config_defaults_and_validation():
    cfg = MarioPPOConfig()
    cfg.validate()
    assert cfg.env_id == "SuperMarioBros-1-1-v0"
    assert cfg.obs_shape == (4, 84, 84)
    assert cfg.max_episode_steps == 4500
    assert cfg.action_set == "SIMPLE_MOVEMENT"
    assert cfg.reward_shaping is True
    assert cfg.reward_mode == "score"
    assert cfg.async_env is True
    assert cfg.raw_reward_scale == 0.1
    assert cfg.score_coef == 0.0025
    assert cfg.terminal_bonus == 5.0
    assert cfg.progress_coef == 0.02
    assert cfg.completion_bonus == 50.0
    assert cfg.death_penalty == -10.0
    assert cfg.time_penalty == -0.001
    assert cfg.stuck_patience is None
    assert cfg.stuck_penalty == -5.0
    assert cfg.timeout_penalty == -1.0
    assert cfg.clip_reward is None
    assert cfg.total_timesteps == 1_000_000
    assert cfg.batch_size == 4096
    assert cfg.num_updates == 244
    assert cfg.frame_size == 84
    assert cfg.frame_stack == 4
    assert cfg.frame_skip == 4
    assert cfg.gamma == 0.9
    assert cfg.gae_lambda == 1.0
    assert cfg.lr == 1e-4
    assert cfg.ent_coef == 0.01
    assert cfg.clip_coef == 0.2
    assert cfg.update_epochs == 10
    assert cfg.minibatch_size == 64
    assert cfg.num_envs == 8
    assert cfg.num_steps == 512
    assert cfg.eval_every == 20
    assert cfg.eval_episodes == 1

    with pytest.raises(ValueError):
        MarioPPOConfig(action_set="UNKNOWN").validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(reward_mode="unknown").validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(raw_reward_scale=-0.1).validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(raw_reward_scale=float("nan")).validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(score_coef=-0.01).validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(score_coef=float("nan")).validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(terminal_bonus=-1.0).validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(terminal_bonus=float("inf")).validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(reward_shaping=1).validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(async_env=1).validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(stuck_patience=0).validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(clip_reward=0.0).validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(time_penalty=float("nan")).validate()
    with pytest.raises(ValueError):
        MarioPPOConfig(max_episode_steps=0).validate()
    # Alternative reward modes remain valid.
    MarioPPOConfig(reward_mode="progress").validate()
    MarioPPOConfig(reward_mode="env").validate()


def test_mario_env_module_imports_without_mario_dependency():
    import ppo.mario.envs as mario_envs

    assert mario_envs.ENV_ID == "SuperMarioBros-1-1-v0"
    assert hasattr(mario_envs, "make_mario_env")
    assert hasattr(mario_envs, "make_mario_vec_env")
    assert hasattr(mario_envs, "make_mario_env_from_config")


def test_make_mario_env_from_config_defaults_coercion_and_overrides(monkeypatch):
    import ppo.mario.envs as mario_envs

    calls = []
    sentinel = object()

    def fake_make_mario_env(**kwargs):
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(mario_envs, "make_mario_env", fake_make_mario_env)

    assert mario_envs.make_mario_env_from_config({}) is sentinel
    defaults = calls[-1]
    assert defaults["env_id"] == "SuperMarioBros-1-1-v0"
    assert defaults["action_set"] == "SIMPLE_MOVEMENT"
    assert defaults["max_episode_steps"] == 4500
    assert defaults["frame_size"] == 84
    assert defaults["frame_stack"] == 4
    assert defaults["frame_skip"] == 4
    assert defaults["reward_shaping"] is True
    assert defaults["reward_mode"] == "score"
    assert defaults["raw_reward_scale"] == 0.1
    assert defaults["score_coef"] == 0.0025
    assert defaults["terminal_bonus"] == 5.0
    assert defaults["progress_coef"] == 0.02
    assert defaults["completion_bonus"] == 50.0
    assert defaults["death_penalty"] == -10.0
    assert defaults["time_penalty"] == -0.001
    assert defaults["stuck_patience"] is None
    assert defaults["stuck_penalty"] == -5.0
    assert defaults["timeout_penalty"] == -1.0
    assert defaults["clip_reward"] is None
    assert defaults["render_mode"] is None

    partial = {
        "env_id": "SuperMarioBros-1-2-v0",
        "action_set": "RIGHT_ONLY",
        "frame_size": "64",
        "frame_stack": "2",
        "frame_skip": "8",
        "reward_shaping": 0,
        "reward_mode": "progress",
        "raw_reward_scale": "0.5",
        "score_coef": "0.01",
        "terminal_bonus": "2",
        "progress_coef": "0.2",
        "completion_bonus": "15",
        "death_penalty": "-2",
        "time_penalty": "-0.02",
        "stuck_patience": 600,
        "stuck_penalty": "-3",
        "timeout_penalty": "-0.5",
        "clip_reward": 10,
    }
    assert (
        mario_envs.make_mario_env_from_config(partial, render_mode="rgb_array")
        is sentinel
    )
    coerced = calls[-1]
    assert coerced["env_id"] == "SuperMarioBros-1-2-v0"
    assert coerced["action_set"] == "RIGHT_ONLY"
    assert coerced["render_mode"] == "rgb_array"
    assert coerced["max_episode_steps"] == 4500
    assert coerced["frame_size"] == 64 and isinstance(coerced["frame_size"], int)
    assert coerced["frame_stack"] == 2 and isinstance(coerced["frame_stack"], int)
    assert coerced["frame_skip"] == 8 and isinstance(coerced["frame_skip"], int)
    assert coerced["reward_shaping"] is False
    assert coerced["reward_mode"] == "progress"
    assert coerced["raw_reward_scale"] == 0.5
    assert isinstance(coerced["raw_reward_scale"], float)
    assert coerced["score_coef"] == 0.01
    assert isinstance(coerced["score_coef"], float)
    assert coerced["terminal_bonus"] == 2.0
    assert isinstance(coerced["terminal_bonus"], float)
    assert coerced["progress_coef"] == 0.2
    assert coerced["completion_bonus"] == 15.0
    assert coerced["death_penalty"] == -2.0
    assert coerced["time_penalty"] == -0.02
    assert coerced["stuck_patience"] == 600
    assert coerced["stuck_penalty"] == -3.0
    assert coerced["timeout_penalty"] == -0.5
    assert coerced["clip_reward"] == 10

    assert (
        mario_envs.make_mario_env_from_config(
            {"max_episode_steps": 123}, max_episode_steps=7
        )
        is sentinel
    )
    assert calls[-1]["max_episode_steps"] == 7
    assert calls[-1]["render_mode"] is None

    assert (
        mario_envs.make_mario_env_from_config({"max_episode_steps": None})
        is sentinel
    )
    assert calls[-1]["max_episode_steps"] is None


def test_make_mario_vec_env_selects_async_or_sync_and_forwards_reward_fields(
    monkeypatch,
):
    import ppo.mario.envs as mario_envs

    created = []

    class FakeVecEnv:
        def __init__(self, env_fns, autoreset_mode=None):
            created.append((type(self).__name__, env_fns, autoreset_mode))

    class FakeAsyncVectorEnv(FakeVecEnv):
        pass

    class FakeSyncVectorEnv(FakeVecEnv):
        pass

    monkeypatch.setattr(mario_envs, "AsyncVectorEnv", FakeAsyncVectorEnv)
    monkeypatch.setattr(mario_envs, "SyncVectorEnv", FakeSyncVectorEnv)

    cfg = MarioPPOConfig(
        num_envs=3,
        reward_mode="progress",
        raw_reward_scale=0.5,
        score_coef=0.01,
        terminal_bonus=2.0,
        progress_coef=0.2,
        completion_bonus=15.0,
        death_penalty=-2.0,
        time_penalty=-0.02,
        stuck_patience=600,
        stuck_penalty=-3.0,
        timeout_penalty=-0.5,
        clip_reward=10.0,
    )
    envs = mario_envs.make_mario_vec_env(cfg)
    assert isinstance(envs, FakeAsyncVectorEnv)
    name, env_fns, autoreset_mode = created[-1]
    assert name == "FakeAsyncVectorEnv"
    assert autoreset_mode == mario_envs.AutoresetMode.SAME_STEP
    assert len(env_fns) == 3
    assert all(fn.func is mario_envs._make_mario_env_thunk for fn in env_fns)
    forwarded = env_fns[0].keywords
    assert forwarded["reward_mode"] == "progress"
    assert forwarded["reward_shaping"] is True
    assert forwarded["raw_reward_scale"] == 0.5
    assert forwarded["score_coef"] == 0.01
    assert forwarded["terminal_bonus"] == 2.0
    assert forwarded["progress_coef"] == 0.2
    assert forwarded["completion_bonus"] == 15.0
    assert forwarded["death_penalty"] == -2.0
    assert forwarded["time_penalty"] == -0.02
    assert forwarded["stuck_patience"] == 600
    assert forwarded["stuck_penalty"] == -3.0
    assert forwarded["timeout_penalty"] == -0.5
    assert forwarded["clip_reward"] == 10.0
    assert forwarded["frame_size"] == cfg.frame_size
    assert forwarded["frame_stack"] == cfg.frame_stack
    assert forwarded["frame_skip"] == cfg.frame_skip
    assert forwarded["action_set"] == cfg.action_set
    assert forwarded["max_episode_steps"] == cfg.max_episode_steps
    assert "num_envs" not in forwarded

    cfg.async_env = False
    envs = mario_envs.make_mario_vec_env(cfg)
    assert isinstance(envs, FakeSyncVectorEnv)
    name, sync_env_fns, sync_autoreset_mode = created[-1]
    assert name == "FakeSyncVectorEnv"
    assert sync_autoreset_mode == mario_envs.AutoresetMode.SAME_STEP
    assert len(sync_env_fns) == 3
    assert all(fn.func is mario_envs._make_mario_env_thunk for fn in sync_env_fns)
    assert sync_env_fns[0].keywords == forwarded


def test_mario_env_thunk_forwards_score_and_clip_fields(monkeypatch):
    import ppo.mario.envs as mario_envs

    captured = {}
    sentinel = object()

    def fake_base(**kwargs):
        captured.update(kwargs)
        return sentinel

    def fake_pixels(env, frame_size, frame_stack, frame_skip):
        captured["got_base"] = env
        captured["pixel_args"] = (frame_size, frame_stack, frame_skip)
        return "wrapped"

    monkeypatch.setattr(mario_envs, "_make_mario_base_env", fake_base)
    monkeypatch.setattr(mario_envs, "_wrap_mario_pixels", fake_pixels)
    result = mario_envs._make_mario_env_thunk(
        reward_mode="score",
        raw_reward_scale=0.3,
        score_coef=0.01,
        terminal_bonus=4.0,
        clip_reward=2.5,
        frame_size=64,
        frame_stack=2,
        frame_skip=3,
    )
    assert result == "wrapped"
    assert captured["got_base"] is sentinel
    assert captured["pixel_args"] == (64, 2, 3)
    assert captured["reward_mode"] == "score"
    assert captured["raw_reward_scale"] == 0.3
    assert captured["score_coef"] == 0.01
    assert captured["terminal_bonus"] == 4.0
    assert captured["clip_reward"] == 2.5


def test_make_mario_base_env_score_mode_wires_clip_reward(monkeypatch):
    import sys
    import types

    import ppo.mario.envs as mario_envs

    class DummyMarioEnv(gym.Env):
        def __init__(self):
            self.observation_space = spaces.Box(
                low=0, high=255, shape=(2, 4, 4, 3), dtype=np.uint8
            )
            self.action_space = spaces.Discrete(7)
            self.closed = False

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(self.observation_space.shape, dtype=np.uint8), {}

        def step(self, action):
            return (
                np.zeros(self.observation_space.shape, dtype=np.uint8),
                0.0,
                True,
                False,
                {"score": 0, "flag_get": False},
            )

        def close(self):
            self.closed = True

    fake_gym = types.ModuleType("gym_super_mario_bros")
    fake_gym.make = lambda env_id, **kwargs: DummyMarioEnv()
    fake_actions = types.ModuleType("gym_super_mario_bros.actions")
    fake_actions.SIMPLE_MOVEMENT = [["NOOP"]]
    fake_actions.RIGHT_ONLY = [["right"]]
    fake_actions.COMPLEX_MOVEMENT = [["right"]]
    fake_gym.actions = fake_actions
    monkeypatch.setitem(sys.modules, "gym_super_mario_bros", fake_gym)
    monkeypatch.setitem(sys.modules, "gym_super_mario_bros.actions", fake_actions)

    fake_nes_py = types.ModuleType("nes_py")
    fake_wrappers = types.ModuleType("nes_py.wrappers")
    fake_wrappers.JoypadSpace = lambda env, actions: env
    fake_nes_py.wrappers = fake_wrappers
    monkeypatch.setitem(sys.modules, "nes_py", fake_nes_py)
    monkeypatch.setitem(sys.modules, "nes_py.wrappers", fake_wrappers)

    score_env = mario_envs._make_mario_base_env(
        reward_mode="score", clip_reward=2.5
    )
    assert isinstance(score_env, mario_envs.MarioScoreRewardWrapper)
    assert score_env.clip_reward == 2.5
    assert score_env.env.clip_reward == 2.5

    raw_env = mario_envs._make_mario_base_env(
        reward_mode="score", reward_shaping=False, clip_reward=2.5
    )
    assert isinstance(raw_env, mario_envs.MarioRewardWrapper)
    assert not isinstance(raw_env, mario_envs.MarioScoreRewardWrapper)


def test_mario_base_env_rejects_unknown_reward_mode():
    import ppo.mario.envs as mario_envs

    with pytest.raises(ValueError):
        mario_envs._make_mario_base_env(reward_mode="bogus")


from ppo.core.pixel import apply_pixel_wrappers, make_pixel_vec_env
from ppo.mario import train as mario_train


class TinyMarioPixelEnv(gym.Env):
    """Small RGB env with Mario-like info keys for training smoke tests."""

    def __init__(self, size=32, terminate_at=3):
        super().__init__()
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(size, size, 3), dtype=np.uint8
        )
        self.action_space = spaces.Discrete(7)
        self.terminate_at = terminate_at
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.zeros(self.observation_space.shape, dtype=np.uint8), {
            "x_pos": 40,
            "x_pos_max": 40,
            "flag_get": False,
            "score": 0,
            "time": 400,
        }

    def step(self, action):
        self.steps += 1
        value = min(255, self.steps * 20)
        obs = np.full(self.observation_space.shape, value, dtype=np.uint8)
        flag_get = self.steps >= self.terminate_at
        x_pos = 40 + self.steps * 5
        info = {
            "x_pos": x_pos,
            "x_pos_max": x_pos,
            "flag_get": flag_get,
            "score": self.steps * 100,
            "time": 400 - self.steps,
            "is_dying": False,
            "is_dead": False,
            "mario_raw_reward": 0.0,
            "mario_raw_return": 0.0,
            "mario_stuck": False,
        }
        return obs, 0.0, bool(flag_get), False, info


def test_mario_train_smoke_with_fake_pixel_env(tmp_path, monkeypatch):
    cfg = MarioPPOConfig(
        env_id="FakeMario-v0",
        seed=1,
        num_envs=2,
        num_steps=4,
        total_timesteps=16,
        update_epochs=1,
        minibatch_size=4,
        eval_every=1,
        eval_episodes=1,
        frame_size=64,
        frame_stack=2,
        frame_skip=1,
        anneal_lr=False,
    )

    def fake_vec_env(cfg_arg):
        return make_pixel_vec_env(
            [
                lambda: TinyMarioPixelEnv(size=32, terminate_at=3)
                for _ in range(cfg_arg.num_envs)
            ],
            frame_size=cfg_arg.frame_size,
            frame_stack=cfg_arg.frame_stack,
            frame_skip=cfg_arg.frame_skip,
        )

    def fake_env(**kwargs):
        return apply_pixel_wrappers(
            TinyMarioPixelEnv(size=32, terminate_at=3),
            frame_size=kwargs["frame_size"],
            frame_stack=kwargs["frame_stack"],
            frame_skip=kwargs["frame_skip"],
        )

    monkeypatch.setattr(mario_train, "make_mario_vec_env", fake_vec_env)
    monkeypatch.setattr(mario_train, "make_mario_env", fake_env)

    history = mario_train.train(cfg, out_dir=str(tmp_path), verbose=False)
    assert len(history["updates"]) == 2
    assert len(history["evals"]) == 2
    assert history["evals"][0]["custom_metrics"]["flag_get"]["mean"] == 1.0
    assert history["evals"][0]["custom_metrics"]["max_x_pos"]["mean"] == 55.0
    assert (tmp_path / "config.json").is_file()
    assert (tmp_path / "history.json").is_file()
    assert (tmp_path / "checkpoint.pt").is_file()
    checkpoint = torch.load(
        tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["model_type"] == "shared_cnn"
    assert "shared" in checkpoint
    assert checkpoint["obs_shape"] == [2, 64, 64]
    assert checkpoint["n_actions"] == 7
    assert checkpoint["config"]["action_set"] == "SIMPLE_MOVEMENT"
    assert checkpoint["config"]["reward_mode"] == "score"
    assert checkpoint["config"]["reward_shaping"] is True
    assert checkpoint["config"]["async_env"] is True
    assert checkpoint["config"]["raw_reward_scale"] == 0.1
    assert checkpoint["config"]["score_coef"] == 0.0025
    assert checkpoint["config"]["terminal_bonus"] == 5.0


def test_mario_train_keeps_best_eval_checkpoint(tmp_path, monkeypatch):
    cfg = MarioPPOConfig(
        env_id="FakeMario-v0",
        seed=1,
        num_envs=2,
        num_steps=4,
        total_timesteps=16,
        update_epochs=1,
        minibatch_size=4,
        eval_every=1,
        eval_episodes=1,
        frame_size=64,
        frame_stack=2,
        frame_skip=1,
        anneal_lr=False,
    )

    def fake_vec_env(cfg_arg):
        return make_pixel_vec_env(
            [
                lambda: TinyMarioPixelEnv(size=32, terminate_at=3)
                for _ in range(cfg_arg.num_envs)
            ],
            frame_size=cfg_arg.frame_size,
            frame_stack=cfg_arg.frame_stack,
            frame_skip=cfg_arg.frame_skip,
        )

    def fake_env(**kwargs):
        return apply_pixel_wrappers(
            TinyMarioPixelEnv(size=32, terminate_at=3),
            frame_size=kwargs["frame_size"],
            frame_stack=kwargs["frame_stack"],
            frame_skip=kwargs["frame_skip"],
        )

    eval_results = iter(
        [
            {
                "mean_return": 10.0,
                "custom_metrics": {
                    "flag_get": {"mean": 1.0},
                    "max_x_pos": {"mean": 3000.0},
                },
            },
            {
                "mean_return": 20.0,
                "custom_metrics": {
                    "flag_get": {"mean": 0.0},
                    "max_x_pos": {"mean": 3154.0},
                },
            },
        ]
    )
    monkeypatch.setattr(mario_train, "make_mario_vec_env", fake_vec_env)
    monkeypatch.setattr(mario_train, "make_mario_env", fake_env)
    monkeypatch.setattr(
        mario_train, "evaluate_policy", lambda *a, **k: next(eval_results)
    )

    saved_payloads = []
    real_save = torch.save

    def recording_save(obj, f, *args, **kwargs):
        saved_payloads.append(obj)
        return real_save(obj, f, *args, **kwargs)

    monkeypatch.setattr(mario_train.torch, "save", recording_save)

    history = mario_train.train(cfg, out_dir=str(tmp_path), verbose=False)
    assert [entry["is_best"] for entry in history["evals"]] == [True, False]
    assert len(saved_payloads) == 1
    assert saved_payloads[0]["model_type"] == "shared_cnn"
    assert "shared" in saved_payloads[0]
    checkpoint = torch.load(
        tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["model_type"] == "shared_cnn"
    assert "shared" in checkpoint


def _tiny_cfg():
    return MarioPPOConfig(
        env_id="FakeMario-v0",
        seed=1,
        num_envs=2,
        num_steps=4,
        total_timesteps=16,
        update_epochs=1,
        minibatch_size=4,
        eval_every=1,
        eval_episodes=1,
        frame_size=64,
        frame_stack=2,
        frame_skip=1,
        anneal_lr=False,
    )


def test_mario_train_bad_out_dir_fails_before_env_creation(tmp_path, monkeypatch):
    cfg = _tiny_cfg()
    calls = []

    def fake_vec_env(cfg_arg):
        calls.append(cfg_arg)
        return make_pixel_vec_env(
            [
                lambda: TinyMarioPixelEnv(size=32, terminate_at=3)
                for _ in range(cfg_arg.num_envs)
            ],
            frame_size=cfg_arg.frame_size,
            frame_stack=cfg_arg.frame_stack,
            frame_skip=cfg_arg.frame_skip,
        )

    monkeypatch.setattr(mario_train, "make_mario_vec_env", fake_vec_env)
    bad_out = tmp_path / "not_a_directory"
    bad_out.write_text("occupied", encoding="utf-8")
    with pytest.raises(OSError):
        mario_train.train(cfg, out_dir=str(bad_out), verbose=False)
    assert calls == []


def test_mario_train_closes_envs_when_training_raises(tmp_path, monkeypatch):
    cfg = _tiny_cfg()
    closed = []

    class FailingEnvs:
        def reset(self, seed=None):
            raise RuntimeError("reset failed")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(
        mario_train, "make_mario_vec_env", lambda cfg_arg: FailingEnvs()
    )
    with pytest.raises(RuntimeError, match="reset failed"):
        mario_train.train(cfg, out_dir=str(tmp_path), verbose=False)
    assert closed == [True]
    assert (tmp_path / "config.json").is_file()
