import torch

from ppo.ppo_cartpole import compute_gae, compute_mc_returns


def test_lambda_zero_equals_td_error():
    rewards = torch.tensor([1.0, 1.0, 1.0])
    values = torch.tensor([0.5, 0.5, 0.5])
    next_values = torch.tensor([0.5, 0.5, 0.0])  # terminated at t=2 -> no bootstrap
    terminated = torch.tensor([False, False, True])
    truncated = torch.tensor([False, False, False])

    adv, returns = compute_gae(
        rewards, values, next_values, terminated, truncated, gamma=0.9, gae_lambda=0.0
    )

    expected_delta = torch.tensor([0.95, 0.95, 0.5])
    torch.testing.assert_close(adv, expected_delta)
    torch.testing.assert_close(returns, expected_delta + values)


def test_lambda_one_equals_discounted_returns():
    rewards = torch.tensor([1.0, 2.0, 3.0])
    values = torch.tensor([0.1, 0.2, 0.3])
    next_values = torch.tensor([0.2, 0.3, 0.0])
    terminated = torch.tensor([False, False, True])
    truncated = torch.tensor([False, False, False])

    adv, returns = compute_gae(
        rewards, values, next_values, terminated, truncated, gamma=0.9, gae_lambda=1.0
    )

    # G_0 = 1 + 0.9*2 + 0.81*3 = 5.23, G_1 = 2 + 0.9*3 = 4.7, G_2 = 3
    expected_returns = torch.tensor([5.23, 4.7, 3.0])
    expected_adv = expected_returns - values
    torch.testing.assert_close(adv, expected_adv)
    torch.testing.assert_close(returns, expected_returns)


def test_truncated_bootstraps_and_cuts_recursion():
    # t=1 被 truncated（ceil 值 0.8 来自 V(final_obs)）；t=2 是下一局的 terminated
    rewards = torch.tensor([1.0, 1.0, 1.0])
    values = torch.tensor([0.5, 0.5, 0.5])
    next_values = torch.tensor([0.5, 0.8, 0.0])
    terminated = torch.tensor([False, False, True])
    truncated = torch.tensor([False, True, False])

    adv, returns = compute_gae(
        rewards, values, next_values, terminated, truncated, gamma=0.9, gae_lambda=0.95
    )

    # delta_2 = 1.0 - 0.5 = 0.5
    # delta_1 = 1.0 + 0.9*0.8 - 0.5 = 1.22；t=1 done -> adv_1 不接 adv_2
    # delta_0 = 1.0 + 0.9*0.5 - 0.5 = 0.95；adv_0 = 0.95 + 0.9*0.95*1.22 = 1.9931
    expected_adv = torch.tensor([1.9931, 1.22, 0.5])
    torch.testing.assert_close(adv, expected_adv, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(returns, expected_adv + values, atol=1e-5, rtol=1e-5)


def test_terminated_does_not_bootstrap():
    rewards = torch.tensor([1.0])
    values = torch.tensor([0.5])
    next_values = torch.tensor([0.0])  # terminated -> 0
    terminated = torch.tensor([True])
    truncated = torch.tensor([False])

    adv, returns = compute_gae(
        rewards, values, next_values, terminated, truncated, gamma=0.99, gae_lambda=0.95
    )

    torch.testing.assert_close(adv, torch.tensor([0.5]))
    torch.testing.assert_close(returns, torch.tensor([1.0]))


def test_compute_mc_returns_handles_empty_rollout():
    empty = torch.tensor([])
    returns = compute_mc_returns(
        empty,
        empty,
        empty.bool(),
        empty.bool(),
        gamma=0.99,
    )
    assert returns.shape == (0,)
