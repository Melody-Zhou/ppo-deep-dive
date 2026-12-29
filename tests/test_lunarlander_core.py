import json

import pytest
import torch

from ppo.core.buffer import RolloutBuffer
from ppo.core.config import PPOConfig
from ppo.core.envs import make_vec_env
from ppo.core.gae import compute_gae
from ppo.core.models import PolicyNet, ValueNet
from ppo.core.rollout import collect_rollout
from ppo.lunarlander.train import train


def test_vector_gae_matches_per_environment_computation():
    torch.manual_seed(0)
    T, N = 7, 4
    rewards = torch.randn(T, N)
    values = torch.randn(T, N)
    next_values = torch.randn(T, N)
    terminated = torch.zeros(T, N, dtype=torch.bool)
    truncated = torch.zeros(T, N, dtype=torch.bool)
    terminated[2, 0] = True
    truncated[4, 1] = True
    terminated[6, 3] = True

    adv, returns = compute_gae(
        rewards, values, next_values, terminated, truncated, gamma=0.99, gae_lambda=0.95
    )

    assert adv.shape == (T, N)
    assert returns.shape == (T, N)
    torch.testing.assert_close(returns, adv + values)

    gamma, gae_lambda = 0.99, 0.95
    for env_idx in range(N):
        expected = torch.zeros(T)
        last = 0.0
        for t in reversed(range(T)):
            done = terminated[t, env_idx] or truncated[t, env_idx]
            delta = (
                rewards[t, env_idx]
                + gamma * next_values[t, env_idx]
                - values[t, env_idx]
            )
            last = delta + gamma * gae_lambda * (0.0 if done else 1.0) * last
            expected[t] = last
        torch.testing.assert_close(adv[:, env_idx], expected, atol=1e-5, rtol=1e-5)


def test_rollout_buffer_flatten_and_minibatches_cover_all_samples():
    T, N, obs_dim = 5, 3, 8
    buffer = RolloutBuffer(
        obs=torch.randn(T, N, obs_dim),
        actions=torch.randint(0, 4, (T, N)),
        logprobs=torch.randn(T, N),
        rewards=torch.randn(T, N),
        values=torch.randn(T, N),
        next_values=torch.randn(T, N),
        terminated=torch.zeros(T, N, dtype=torch.bool),
        truncated=torch.zeros(T, N, dtype=torch.bool),
    )
    advantages = torch.randn(T, N)
    returns = torch.randn(T, N)

    flat = buffer.flatten(advantages, returns)
    assert flat["obs"].shape == (T * N, obs_dim)
    assert flat["actions"].shape == (T * N,)
    assert flat["advantages"].shape == (T * N,)

    batches = list(buffer.iter_minibatches(flat, minibatch_size=4))
    assert all(batch["obs"].shape[0] <= 4 for batch in batches)
    seen = torch.cat([batch["actions"] for batch in batches])
    assert sorted(seen.tolist()) == sorted(flat["actions"].tolist())


def test_vector_rollout_and_lunarlander_train_smoke(tmp_path):
    cfg = PPOConfig(
        seed=3,
        num_envs=2,
        num_steps=8,
        total_timesteps=32,
        update_epochs=1,
        minibatch_size=8,
        eval_every=1,
        eval_episodes=1,
        max_episode_steps=20,
        anneal_lr=False,
    )
    cfg.validate()

    envs = make_vec_env(cfg.env_id, cfg.num_envs, cfg.max_episode_steps)
    try:
        obs, _ = envs.reset(seed=cfg.seed)
        policy = PolicyNet(obs_dim=8, n_actions=4)
        value = ValueNet(obs_dim=8)
        buffer, next_obs = collect_rollout(envs, policy, value, obs, cfg.num_steps, cfg)
    finally:
        envs.close()

    assert buffer.obs.shape == (8, 2, 8)
    assert buffer.actions.shape == (8, 2)
    assert buffer.next_values.shape == (8, 2)
    assert next_obs.shape == (2, 8)
    assert torch.isfinite(buffer.values).all()
    assert torch.isfinite(buffer.next_values).all()

    history = train(cfg, out_dir=str(tmp_path), verbose=False)
    assert len(history["updates"]) == 2
    assert len(history["evals"]) == 2
    assert (tmp_path / "config.json").is_file()
    assert (tmp_path / "history.json").is_file()
    assert (tmp_path / "checkpoint.pt").is_file()
    saved = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert saved == history
    checkpoint = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert {"policy", "value", "config", "obs_dim", "n_actions"} <= set(checkpoint)


def test_vector_ppo_config_validation():
    invalid = [
        PPOConfig(num_envs=0),
        PPOConfig(num_steps=0),
        PPOConfig(total_timesteps=100),
        PPOConfig(update_epochs=0),
        PPOConfig(minibatch_size=0),
        PPOConfig(gamma=1.1),
        PPOConfig(gae_lambda=-0.1),
        PPOConfig(clip_coef=-0.1),
        PPOConfig(lr=0.0),
        PPOConfig(max_episode_steps=0),
    ]
    for cfg in invalid:
        with pytest.raises(ValueError):
            cfg.validate()
    with pytest.raises(ValueError):
        PPOConfig(bootstrap_mode="unknown").validate()
    with pytest.raises(ValueError):
        PPOConfig(target_kl=0.0).validate()
    PPOConfig(total_timesteps=1024, num_envs=4, num_steps=128).validate()

class FirstFeatureValue(torch.nn.Module):
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[:, 0]


class ConstantPolicy(torch.nn.Module):
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(obs.shape[0], 4, device=obs.device)


class FakeVecEnv:
    def __init__(self):
        self.step_calls = 0

    def step(self, actions):
        self.step_calls += 1
        # env 0 is truncated, env 1 continues, env 2 terminates.
        next_obs = torch.ones(3, 2).numpy() * 9.0
        rewards = torch.tensor([1.0, 1.0, 1.0]).numpy()
        terminated = torch.tensor([False, False, True]).numpy()
        truncated = torch.tensor([True, False, False]).numpy()
        final_obs = torch.zeros(3, 2).numpy()
        final_obs[0] = torch.tensor([7.0, 0.0]).numpy()
        final_obs[2] = torch.tensor([5.0, 0.0]).numpy()
        infos = {"final_obs": final_obs}
        return next_obs, rewards, terminated, truncated, infos


def test_collect_rollout_uses_final_obs_for_truncated_bootstrap():
    cfg = PPOConfig(num_envs=3, num_steps=1, total_timesteps=3, minibatch_size=1, eval_episodes=1)
    envs = FakeVecEnv()
    obs = torch.zeros(3, 2).numpy()
    buffer, next_obs = collect_rollout(
        envs, ConstantPolicy(), FirstFeatureValue(), obs, num_steps=1, cfg=cfg
    )

    # truncated -> final_obs value (7), normal -> next_obs value (9), terminated -> 0
    torch.testing.assert_close(buffer.next_values[0], torch.tensor([7.0, 9.0, 0.0]))
    # next rollout observation is the reset observation returned by the vector env
    torch.testing.assert_close(torch.as_tensor(next_obs), torch.ones(3, 2) * 9.0)
    assert envs.step_calls == 1

def test_collect_rollout_reset_obs_ablation_uses_reset_observation():
    cfg = PPOConfig(
        num_envs=3,
        num_steps=1,
        total_timesteps=3,
        minibatch_size=1,
        eval_episodes=1,
        bootstrap_mode="reset_obs",
    )
    buffer, next_obs = collect_rollout(
        FakeVecEnv(),
        ConstantPolicy(),
        FirstFeatureValue(),
        torch.zeros(3, 2).numpy(),
        num_steps=1,
        cfg=cfg,
    )
    # The controlled bug uses V(reset_obs)=9 for all three environments,
    # including the terminated one.
    torch.testing.assert_close(buffer.next_values[0], torch.tensor([9.0, 9.0, 9.0]))
    torch.testing.assert_close(torch.as_tensor(next_obs), torch.ones(3, 2) * 9.0)

def test_target_kl_early_stops_epochs(tmp_path):
    cfg = PPOConfig(
        seed=1,
        num_envs=2,
        num_steps=8,
        total_timesteps=16,
        update_epochs=4,
        minibatch_size=8,
        eval_every=10,
        eval_episodes=1,
        max_episode_steps=20,
        anneal_lr=False,
        target_kl=1e-9,
    )
    history = train(cfg, out_dir=str(tmp_path), verbose=False)
    assert any(update["early_stopped"] for update in history["updates"])
