import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ppo.ppo_cartpole import (
    Config,
    PolicyNet,
    ValueNet,
    collect_rollout,
    make_env,
    set_seed,
)


class ConstantPolicy(nn.Module):
    """所有动作 logits 相同，log_prob 恒为 -log(1/n_actions)，方便精确断言。"""

    def __init__(self, n_actions: int = 2):
        super().__init__()
        self.n_actions = n_actions

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(obs.shape[0], self.n_actions, device=obs.device)


class FirstFeatureValue(nn.Module):
    """用 obs 的第一维作为 V(s)，让 next_values 的期望值可以直接手算。"""

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[:, 0]


class ScriptedEnv:
    """按预设脚本返回 step 结果，精确覆盖 terminated / truncated / reset 边界。"""

    def __init__(self, transitions, reset_obs):
        self.transitions = transitions
        self.reset_obs = np.asarray(reset_obs, dtype=np.float32)
        self.step_idx = 0
        self.reset_calls = 0

    def reset(self, seed=None):
        self.reset_calls += 1
        return self.reset_obs.copy(), {}

    def step(self, action):
        next_obs, reward, terminated, truncated = self.transitions[self.step_idx]
        self.step_idx += 1
        return (
            np.asarray(next_obs, dtype=np.float32),
            float(reward),
            bool(terminated),
            bool(truncated),
            {},
        )

    def close(self):
        pass


def test_cartpole_rollout_shapes_and_dtypes():
    cfg = Config(seed=1, device="cpu")
    set_seed(cfg.seed)
    env = make_env(cfg.env_id, cfg.seed)
    policy = PolicyNet(obs_dim=4, n_actions=2)
    value = ValueNet(obs_dim=4)

    data = collect_rollout(env, policy, value, num_steps=128, cfg=cfg)
    env.close()

    assert data.obs.shape == (128, 4)
    assert data.actions.shape == (128,)
    assert data.logprobs.shape == (128,)
    assert data.rewards.shape == (128,)
    assert data.values.shape == (128,)
    assert data.next_values.shape == (128,)
    assert data.terminated.shape == (128,)
    assert data.truncated.shape == (128,)

    assert data.actions.dtype == torch.int64
    assert data.terminated.dtype == torch.bool
    assert data.truncated.dtype == torch.bool
    assert data.actions.min() >= 0
    assert data.actions.max() < 2

    assert not data.logprobs.requires_grad
    assert not data.values.requires_grad
    assert not data.next_values.requires_grad


def test_cartpole_rollout_logprobs_and_values_match_models():
    cfg = Config(seed=1, device="cpu")
    set_seed(cfg.seed)
    env = make_env(cfg.env_id, cfg.seed)
    policy = PolicyNet(obs_dim=4, n_actions=2)
    value = ValueNet(obs_dim=4)

    data = collect_rollout(env, policy, value, num_steps=128, cfg=cfg)
    env.close()

    with torch.no_grad():
        logits = policy(data.obs)
        expected_logprobs = Categorical(logits=logits).log_prob(data.actions)
        expected_values = value(data.obs)

    # 采样时保存的 old_logprobs / values 必须和当前 policy / value 对同一 obs 的输出一致
    torch.testing.assert_close(data.logprobs, expected_logprobs, atol=1e-6, rtol=0)
    torch.testing.assert_close(data.values, expected_values, atol=1e-6, rtol=0)

    # 非终止步的 next_values[t] 应当等于 V(obs[t+1])
    done = data.terminated | data.truncated
    mask = ~done[:-1]
    assert mask.any()
    with torch.no_grad():
        next_step_values = value(data.obs[1:])
    torch.testing.assert_close(
        data.next_values[:-1][mask], next_step_values[mask], atol=1e-6, rtol=0
    )

    # terminated 步的 next_values 必须为 0（不 bootstrap）
    assert data.terminated.any()
    torch.testing.assert_close(
        data.next_values[data.terminated],
        torch.zeros(int(data.terminated.sum())),
        atol=0,
        rtol=0,
    )


def test_scripted_rollout_handles_terminated_truncated_bootstrap_and_reset():
    # t=0: terminated；t=1: truncated；t=2,3: 正常继续
    # reset_obs = [0, 0, 0, 0]，因此每局结束后下一局又从 0 开始。
    env = ScriptedEnv(
        transitions=[
            ([2.0, 0.0, 0.0, 0.0], 1.0, True, False),
            ([3.0, 0.0, 0.0, 0.0], 2.0, False, True),
            ([4.0, 0.0, 0.0, 0.0], 3.0, False, False),
            ([5.0, 0.0, 0.0, 0.0], 4.0, False, False),
        ],
        reset_obs=[0.0, 0.0, 0.0, 0.0],
    )
    data = collect_rollout(
        env,
        ConstantPolicy(n_actions=2),
        FirstFeatureValue(),
        num_steps=4,
        cfg=Config(device="cpu"),
    )

    # 即使中途 reset，也必须走满 num_steps，并且保存的是 reset 后的初始 obs
    expected_obs = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0, 0.0],
        ]
    )
    torch.testing.assert_close(data.obs, expected_obs)
    torch.testing.assert_close(data.rewards, torch.tensor([1.0, 2.0, 3.0, 4.0]))
    torch.testing.assert_close(data.values, torch.tensor([0.0, 0.0, 0.0, 4.0]))

    # next_values:
    #   t=0 terminated       -> 0（不 bootstrap）
    #   t=1 truncated        -> V(final_obs=[3,0,0,0]) = 3（bootstrap）
    #   t=2 未结束           -> V(next_obs=[4,0,0,0]) = 4
    #   t=3 未结束           -> V(next_obs=[5,0,0,0]) = 5
    torch.testing.assert_close(data.next_values, torch.tensor([0.0, 3.0, 4.0, 5.0]))
    assert torch.equal(
        data.terminated, torch.tensor([True, False, False, False])
    )
    assert torch.equal(
        data.truncated, torch.tensor([False, True, False, False])
    )

    # 开始时 reset 一次，t=0 terminated 后 reset 一次，t=1 truncated 后 reset 一次
    assert env.reset_calls == 3

    # 等概率策略下，无论采到哪个动作，logprob 都是 -log(2)
    torch.testing.assert_close(
        data.logprobs, torch.full((4,), -math.log(2)), atol=1e-6, rtol=0
    )
    assert data.actions.dtype == torch.int64
    assert torch.all((data.actions == 0) | (data.actions == 1))
