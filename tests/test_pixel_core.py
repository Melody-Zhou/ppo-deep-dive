"""Tests for pixel PPO core modules."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import gymnasium as gym
from gymnasium import spaces

from ppo.core.pixel import (
    FrameSkip,
    FrameStack,
    GrayResize,
    apply_pixel_wrappers,
    make_pixel_vec_env,
)


class TinyImageEnv(gym.Env):
    """Small deterministic RGB environment used by unit tests."""

    def __init__(
        self,
        size: int = 16,
        terminate_at: int | None = None,
        truncate_at: int | None = None,
    ):
        super().__init__()
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(size, size, 3), dtype=np.uint8
        )
        self.action_space = spaces.Discrete(2)
        self.terminate_at = terminate_at
        self.truncate_at = truncate_at
        self.steps = 0
        self.actions: list[int] = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.actions = []
        return np.zeros(self.observation_space.shape, dtype=np.uint8), {}

    def step(self, action):
        self.steps += 1
        self.actions.append(int(action))
        value = min(255, self.steps * 20)
        obs = np.full(self.observation_space.shape, value, dtype=np.uint8)
        terminated = self.terminate_at is not None and self.steps >= self.terminate_at
        truncated = self.truncate_at is not None and self.steps >= self.truncate_at
        return obs, 1.0, bool(terminated), bool(truncated), {"steps": self.steps}


def test_frame_skip_repeats_action_and_sums_rewards():
    env = FrameSkip(TinyImageEnv(size=8), skip=3)
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(1)
    assert reward == 3.0
    assert info["steps"] == 3
    assert env.env.actions == [1, 1, 1]
    assert not terminated and not truncated
    assert np.asarray(obs).shape == (8, 8, 3)


def test_frame_skip_stops_when_episode_terminates():
    env = FrameSkip(TinyImageEnv(size=8, terminate_at=2), skip=4)
    env.reset(seed=0)
    _, reward, terminated, truncated, info = env.step(0)
    assert reward == 2.0
    assert terminated is True
    assert info["steps"] == 2


def test_gray_resize_shape_normalization_and_gray_conversion():
    env = GrayResize(TinyImageEnv(size=32), frame_size=8)
    assert env.observation_space.shape == (8, 8)
    assert env.observation_space.dtype == np.float32
    white = np.full((32, 32, 3), 255, dtype=np.uint8)
    obs = env.observation(white)
    assert obs.shape == (8, 8)
    assert obs.dtype == np.float32
    assert np.allclose(obs, 1.0)
    red = np.zeros((32, 32, 3), dtype=np.uint8)
    red[..., 0] = 255
    red_obs = env.observation(red)
    assert 0.0 < float(red_obs.mean()) < 1.0


def test_frame_stack_stacks_frames_and_resets_with_first_frame():
    env = FrameStack(GrayResize(TinyImageEnv(size=8), frame_size=8), stack_size=3)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (3, 8, 8)
    assert np.allclose(obs, 0.0)
    obs, *_ = env.step(0)
    assert np.allclose(obs[0], 0.0)
    assert np.allclose(obs[2], 20.0 / 255.0)
    obs, *_ = env.step(0)
    assert np.allclose(obs[0], 0.0)
    assert np.allclose(obs[1], 20.0 / 255.0)
    assert np.allclose(obs[2], 40.0 / 255.0)


def test_apply_pixel_wrappers_and_vec_env_final_obs_on_truncation():
    env = apply_pixel_wrappers(
        TinyImageEnv(size=32, truncate_at=2),
        frame_size=16,
        frame_stack=3,
        frame_skip=2,
    )
    obs, _ = env.reset(seed=0)
    assert obs.shape == (3, 16, 16)
    obs, reward, terminated, truncated, info = env.step(0)
    assert reward == 2.0
    assert truncated is True
    assert info["steps"] == 2
    env.close()

    envs = make_pixel_vec_env(
        [lambda: TinyImageEnv(size=32, truncate_at=2) for _ in range(2)],
        frame_size=16,
        frame_stack=3,
        frame_skip=1,
    )
    try:
        obs, _ = envs.reset(seed=0)
        assert obs.shape == (2, 3, 16, 16)
        obs, _, _, truncations, _ = envs.step(np.zeros(2, dtype=np.int64))
        assert not truncations.any()
        obs, _, _, truncations, infos = envs.step(np.zeros(2, dtype=np.int64))
        assert truncations.all()
        assert "final_obs" in infos
        final_obs = np.stack(infos["final_obs"])
        assert final_obs.shape == (2, 3, 16, 16)
        assert np.any(final_obs > 0.0)
        assert np.allclose(obs, 0.0)
    finally:
        envs.close()


from ppo.core.cnn import CNNPolicyNet, CNNValueNet, SharedCNNNet


def test_cnn_policy_and_value_output_shapes():
    torch.manual_seed(0)
    obs = torch.randn(3, 4, 64, 64)
    policy = CNNPolicyNet(obs_shape=(4, 64, 64), n_actions=7)
    value = CNNValueNet(obs_shape=(4, 64, 64))
    logits = policy(obs)
    values = value(obs)
    assert logits.shape == (3, 7)
    assert values.shape == (3,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()


def test_shared_cnn_shapes_finite_and_policy_value_consistency():
    torch.manual_seed(0)
    obs = torch.randn(3, 4, 64, 64)
    net = SharedCNNNet(obs_shape=(4, 64, 64), n_actions=7)
    logits = net(obs)
    values = net.values(obs)
    joint_logits, joint_values = net.forward_policy_value(obs)
    assert logits.shape == (3, 7)
    assert values.shape == (3,)
    assert joint_logits.shape == (3, 7)
    assert joint_values.shape == (3,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()
    assert torch.allclose(logits, joint_logits, atol=1e-6)
    assert torch.allclose(values, joint_values, atol=1e-6)

    net.eval()
    with torch.no_grad():
        eval_logits, eval_values = net.forward_policy_value(obs)
    assert torch.allclose(eval_logits, joint_logits.detach(), atol=1e-6)
    assert torch.allclose(eval_values, joint_values.detach(), atol=1e-6)

    default_net = SharedCNNNet()
    out = default_net(torch.zeros(2, 4, 84, 84))
    assert out.shape == (2, 2)
    assert default_net.values(torch.zeros(2, 4, 84, 84)).shape == (2,)


def test_cnn_rejects_invalid_obs_shape():
    with pytest.raises(ValueError):
        CNNPolicyNet(obs_shape=(4, 84), n_actions=2)
    with pytest.raises(ValueError):
        CNNValueNet(obs_shape=(4, 84))
    with pytest.raises(ValueError):
        CNNPolicyNet(obs_shape=(4, 16, 16), n_actions=2)
    with pytest.raises(ValueError):
        SharedCNNNet(obs_shape=(4, 84), n_actions=2)
    with pytest.raises(ValueError):
        SharedCNNNet(obs_shape=(0, 64, 64), n_actions=2)
    with pytest.raises(ValueError):
        SharedCNNNet(obs_shape=(4, 64, 64), n_actions=0)


from ppo.core.config import PPOConfig, PixelPPOConfig


def test_pixel_ppo_config_defaults_and_validation():
    cfg = PixelPPOConfig(
        env_id="TinyImage-v0",
        total_timesteps=1024,
        num_envs=2,
        num_steps=8,
        minibatch_size=8,
    )
    cfg.validate()
    assert cfg.obs_shape == (4, 84, 84)
    assert cfg.frame_size == 84
    assert cfg.frame_stack == 4
    assert cfg.frame_skip == 4

    base_cfg = PixelPPOConfig(
        env_id="",
        total_timesteps=1024,
        num_envs=2,
        num_steps=8,
        minibatch_size=8,
    )
    with pytest.raises(ValueError):
        base_cfg.validate()

    bad_size = PixelPPOConfig(
        env_id="TinyImage-v0",
        total_timesteps=1024,
        num_envs=2,
        num_steps=8,
        minibatch_size=8,
        frame_size=16,
    )
    with pytest.raises(ValueError):
        bad_size.validate()

    bad_stack = PixelPPOConfig(
        env_id="TinyImage-v0",
        total_timesteps=1024,
        num_envs=2,
        num_steps=8,
        minibatch_size=8,
        frame_stack=0,
    )
    with pytest.raises(ValueError):
        bad_stack.validate()

    bad_skip = PixelPPOConfig(
        env_id="TinyImage-v0",
        total_timesteps=1024,
        num_envs=2,
        num_steps=8,
        minibatch_size=8,
        frame_skip=0,
    )
    with pytest.raises(ValueError):
        bad_skip.validate()

    assert PPOConfig().env_id == "LunarLander-v3"


from ppo.core.evaluate import evaluate_policy


class FixedActionPolicy(torch.nn.Module):
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(obs.shape[0], 2, device=obs.device)


def test_evaluate_policy_pixel_factory_and_custom_metrics():
    def make_env():
        return apply_pixel_wrappers(
            TinyImageEnv(size=16, truncate_at=3),
            frame_size=8,
            frame_stack=2,
            frame_skip=1,
        )

    def metric_fn(infos):
        return {"steps": float(infos[-1]["steps"])}

    policy = FixedActionPolicy()
    stats = evaluate_policy(
        policy,
        make_env,
        seed=0,
        episodes=2,
        device="cpu",
        deterministic=True,
        metric_fn=metric_fn,
    )
    assert stats["mean_return"] == 3.0
    assert stats["mean_episode_length"] == 3.0
    assert stats["truncated_episodes"] == 2
    assert stats["action_selection"] == "argmax"
    assert stats["custom_metrics"]["steps"]["mean"] == 3.0
    assert stats["custom_metrics"]["steps"]["values"] == [3.0, 3.0]
    assert policy.training is True


def test_evaluate_policy_random_branch_is_seeded():
    def make_env():
        return apply_pixel_wrappers(
            TinyImageEnv(size=16, truncate_at=3),
            frame_size=8,
            frame_stack=2,
            frame_skip=1,
        )

    first = evaluate_policy(
        None,
        make_env,
        seed=7,
        episodes=2,
        deterministic=False,
    )
    second = evaluate_policy(
        None,
        make_env,
        seed=7,
        episodes=2,
        deterministic=False,
    )
    assert first["action_selection"] == "random"
    assert second["action_selection"] == "random"
    assert first["action_counts"] == second["action_counts"]
    assert first["episode_returns"] == second["episode_returns"]
    assert first["episode_lengths"] == second["episode_lengths"]


from ppo.core.rollout import collect_rollout


def test_pixel_rollout_shapes_and_cnn_buffer_flatten():
    cfg = PixelPPOConfig(
        env_id="TinyImage-v0",
        num_envs=2,
        num_steps=4,
        total_timesteps=8,
        update_epochs=1,
        minibatch_size=4,
        eval_every=1,
        eval_episodes=1,
        frame_size=64,
        frame_stack=3,
        frame_skip=1,
        anneal_lr=False,
    )
    cfg.validate()
    envs = make_pixel_vec_env(
        [lambda: TinyImageEnv(size=32, truncate_at=3) for _ in range(2)],
        frame_size=cfg.frame_size,
        frame_stack=cfg.frame_stack,
        frame_skip=cfg.frame_skip,
    )
    try:
        obs, _ = envs.reset(seed=0)
        policy = CNNPolicyNet(cfg.obs_shape, n_actions=2)
        value = CNNValueNet(cfg.obs_shape)
        buffer, next_obs = collect_rollout(
            envs, policy, value, obs, cfg.num_steps, cfg
        )
        advantages, returns = buffer.compute_gae(cfg.gamma, cfg.gae_lambda)
        flat = buffer.flatten(advantages, returns)
        batches = list(buffer.iter_minibatches(flat, cfg.minibatch_size))
    finally:
        envs.close()

    assert buffer.obs.shape == (4, 2, 3, 64, 64)
    assert buffer.actions.shape == (4, 2)
    assert next_obs.shape == (2, 3, 64, 64)
    assert advantages.shape == (4, 2)
    assert returns.shape == (4, 2)
    assert flat["obs"].shape == (8, 3, 64, 64)
    assert len(batches) == 2
