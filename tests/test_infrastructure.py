import json
import math

import pytest
import torch
from torch import nn

from ppo.ppo_cartpole import Config, evaluate, evaluate_detailed, train


class ConstantPolicy(nn.Module):
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(2, device=obs.device)


def test_evaluate_detailed_returns_behavior_stats():
    policy = ConstantPolicy()
    stats = evaluate_detailed(
        policy,
        "CartPole-v1",
        seed=1,
        episodes=5,
        max_episode_steps=20,
    )

    assert stats["action_selection"] == "argmax"
    assert stats["action_counts"][0] == sum(stats["episode_lengths"])
    assert stats["action_counts"][1] == 0
    assert stats["action_proportions"] == [1.0, 0.0]
    assert stats["mean_episode_length"] == stats["mean_return"]
    assert math.isclose(stats["mean_policy_entropy"], math.log(2), rel_tol=1e-6)
    assert stats["terminated_episodes"] + stats["truncated_episodes"] == 5
    assert evaluate(policy, "CartPole-v1", seed=1, episodes=5, max_episode_steps=20) == stats["mean_return"]

    policy.eval()
    evaluate_detailed(policy, "CartPole-v1", seed=1, episodes=1, max_episode_steps=20)
    assert policy.training is False

    random_stats = evaluate_detailed(None, "CartPole-v1", seed=1, episodes=5)
    assert random_stats["action_selection"] == "random"
    assert sum(random_stats["action_counts"]) == sum(random_stats["episode_lengths"])
    assert math.isclose(sum(random_stats["action_proportions"]), 1.0)


def test_train_saves_config_history_and_checkpoint(tmp_path):
    cfg = Config(
        total_timesteps=64,
        num_steps=32,
        update_epochs=1,
        minibatch_size=16,
        eval_every=1,
        eval_episodes=2,
        max_episode_steps=20,
    )
    history = train(cfg, out_dir=str(tmp_path), verbose=False)

    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "history.json").exists()
    assert (tmp_path / "checkpoint.pt").exists()
    assert len(history["updates"]) == 2
    assert len(history["evals"]) == 2
    assert "explained_variance" in history["updates"][-1]
    assert "action_proportions" in history["evals"][-1]

    saved_history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert saved_history == history
    checkpoint = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert {"policy", "value", "config", "obs_dim", "n_actions"} <= set(checkpoint)


def test_raw_return_mode_runs():
    cfg = Config(
        total_timesteps=64,
        num_steps=32,
        update_epochs=1,
        minibatch_size=16,
        eval_every=1,
        eval_episodes=1,
        max_episode_steps=20,
        adv_mode="raw_return",
        norm_adv=False,
    )
    history = train(cfg, verbose=False)

    assert len(history["updates"]) == 2
    assert all(torch.isfinite(torch.tensor(row["pg_loss"])) for row in history["updates"])


def test_config_validation_rejects_invalid_values():
    invalid_configs = [
        Config(value_target="unknown"),
        Config(adv_mode="unknown"),
        Config(num_steps=0),
        Config(total_timesteps=10, num_steps=32),
        Config(update_epochs=0),
        Config(minibatch_size=0),
        Config(eval_every=0),
        Config(eval_episodes=0),
        Config(gamma=1.5),
        Config(gae_lambda=-0.1),
        Config(clip_coef=-0.2),
        Config(lr=0.0),
        Config(max_episode_steps=0),
    ]
    for cfg in invalid_configs:
        with pytest.raises(ValueError):
            cfg.validate()
    Config().validate()
