import math

import pytest
import torch

from ppo.ppo_cartpole import Config, ppo_loss


def pg_only_cfg():
    return Config(ent_coef=0.0, vf_coef=0.0, clip_coef=0.2)


def test_ratio_one_is_unclipped_mean():
    logp = torch.tensor([0.0, 0.0])
    old_logp = torch.tensor([0.0, 0.0])
    adv = torch.tensor([1.0, -1.0])
    values = torch.tensor([0.5, 0.5])
    returns = torch.tensor([1.0, 0.0])
    entropy = torch.tensor([0.5, 0.5])

    loss, metrics = ppo_loss(logp, old_logp, adv, values, returns, entropy, pg_only_cfg())

    torch.testing.assert_close(loss, -adv.mean())
    assert float(metrics["clip_fraction"]) == pytest.approx(0.0)
    assert float(metrics["approx_kl"]) == pytest.approx(0.0, abs=1e-6)


def test_positive_advantage_high_ratio_is_clipped():
    logp = torch.tensor([math.log(1.3)], requires_grad=True)
    old_logp = torch.tensor([0.0])
    adv = torch.tensor([2.0])
    zeros = torch.zeros(1)

    loss, metrics = ppo_loss(logp, old_logp, adv, zeros, zeros, zeros, pg_only_cfg())

    # min(2*1.3, 2*1.2) = 2.4 -> loss = -2.4
    torch.testing.assert_close(loss, torch.tensor(-2.4))
    assert float(metrics["clip_fraction"]) == pytest.approx(1.0)
    assert float(metrics["approx_kl"]) == pytest.approx(0.3 - math.log(1.3), abs=1e-6)

    loss.backward()
    assert logp.grad is not None
    torch.testing.assert_close(logp.grad, torch.tensor([0.0]), atol=1e-6, rtol=0)


def test_positive_advantage_low_ratio_not_clipped():
    logp = torch.tensor([math.log(0.7)], requires_grad=True)
    old_logp = torch.tensor([0.0])
    adv = torch.tensor([2.0])
    zeros = torch.zeros(1)

    loss, metrics = ppo_loss(logp, old_logp, adv, zeros, zeros, zeros, pg_only_cfg())

    # min(2*0.7, 2*0.8) = 1.4 -> loss = -1.4；未裁剪，梯度会把概率往上推
    torch.testing.assert_close(loss, torch.tensor(-1.4))
    assert float(metrics["clip_fraction"]) == pytest.approx(1.0)

    loss.backward()
    assert logp.grad is not None
    torch.testing.assert_close(logp.grad, torch.tensor([-1.4]), atol=1e-5, rtol=1e-5)
    assert logp.grad.item() < 0


def test_negative_advantage_low_ratio_is_clipped():
    logp = torch.tensor([math.log(0.7)], requires_grad=True)
    old_logp = torch.tensor([0.0])
    adv = torch.tensor([-2.0])
    zeros = torch.zeros(1)

    loss, metrics = ppo_loss(logp, old_logp, adv, zeros, zeros, zeros, pg_only_cfg())

    # min(-2*0.7, -2*0.8) = -1.6 -> loss = 1.6；被裁剪，梯度为 0
    torch.testing.assert_close(loss, torch.tensor(1.6))
    assert float(metrics["clip_fraction"]) == pytest.approx(1.0)

    loss.backward()
    assert logp.grad is not None
    torch.testing.assert_close(logp.grad, torch.tensor([0.0]), atol=1e-6, rtol=0)


def test_negative_advantage_high_ratio_not_clipped():
    logp = torch.tensor([math.log(1.3)], requires_grad=True)
    old_logp = torch.tensor([0.0])
    adv = torch.tensor([-2.0])
    zeros = torch.zeros(1)

    loss, metrics = ppo_loss(logp, old_logp, adv, zeros, zeros, zeros, pg_only_cfg())

    # min(-2*1.3, -2*1.2) = -2.6 -> loss = 2.6；未裁剪，梯度把概率往回推
    torch.testing.assert_close(loss, torch.tensor(2.6))
    assert float(metrics["clip_fraction"]) == pytest.approx(1.0)

    loss.backward()
    assert logp.grad is not None
    torch.testing.assert_close(logp.grad, torch.tensor([2.6]), atol=1e-5, rtol=1e-5)
    assert logp.grad.item() > 0


def test_use_clip_false_uses_unclipped_ratio():
    cfg = Config(ent_coef=0.0, vf_coef=0.0, clip_coef=0.2, use_clip=False)
    logp = torch.tensor([math.log(1.3)], requires_grad=True)
    old_logp = torch.tensor([0.0])
    adv = torch.tensor([2.0])
    zeros = torch.zeros(1)

    loss, metrics = ppo_loss(logp, old_logp, adv, zeros, zeros, zeros, cfg)

    # 未裁剪目标：-mean(1.3 * 2.0) = -2.6，梯度未被 clip 截断
    torch.testing.assert_close(loss, torch.tensor(-2.6))
    assert float(metrics["clip_fraction"]) == pytest.approx(1.0)
    loss.backward()
    torch.testing.assert_close(logp.grad, torch.tensor([-2.6]), atol=1e-5, rtol=1e-5)


def test_entropy_and_value_loss_composition():
    cfg = Config(ent_coef=0.01, vf_coef=0.5, clip_coef=0.2)
    logp = torch.tensor([0.0])
    old_logp = torch.tensor([0.0])
    adv = torch.tensor([0.0])
    values = torch.tensor([0.5])
    returns = torch.tensor([1.0])
    entropy = torch.tensor([0.7])

    loss, metrics = ppo_loss(logp, old_logp, adv, values, returns, entropy, cfg)

    expected_v_loss = 0.5 * (0.5 - 1.0) ** 2
    expected_loss = -0.01 * 0.7 + 0.5 * expected_v_loss
    torch.testing.assert_close(loss, torch.tensor(expected_loss))
    assert float(metrics["v_loss"]) == pytest.approx(expected_v_loss, abs=1e-6)
    assert float(metrics["entropy"]) == pytest.approx(0.7, abs=1e-6)
