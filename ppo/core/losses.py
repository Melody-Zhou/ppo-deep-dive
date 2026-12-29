"""PPO clipped surrogate objective and value/entropy losses."""

from __future__ import annotations

import torch


def ppo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    values: torch.Tensor,
    returns: torch.Tensor,
    entropy: torch.Tensor,
    cfg,
) -> tuple[torch.Tensor, dict]:
    """Compute PPO-clip loss and metrics.

    All per-sample tensors have shape ``(B,)``. Returns ``(loss, metrics)`` with
    ``pg_loss``, ``v_loss``, ``entropy``, ``approx_kl``, and ``clip_fraction``.
    """
    ratio = torch.exp(logprobs - old_logprobs)

    if cfg.use_clip:
        clip_adv = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * advantages
        pg_loss = -torch.mean(torch.min(ratio * advantages, clip_adv))
    else:
        pg_loss = -torch.mean(ratio * advantages)

    v_loss = 0.5 * torch.mean((values - returns) ** 2)
    ent_loss = torch.mean(entropy)
    loss = pg_loss - cfg.ent_coef * ent_loss + cfg.vf_coef * v_loss

    with torch.no_grad():
        approx_kl = torch.mean((ratio - 1.0) - torch.log(ratio))
        clip_fraction = torch.mean((torch.abs(ratio - 1.0) > cfg.clip_coef).float())

    metrics = {
        "pg_loss": pg_loss.item(),
        "v_loss": v_loss.item(),
        "entropy": ent_loss.item(),
        "approx_kl": approx_kl.item(),
        "clip_fraction": clip_fraction.item(),
    }
    return loss, metrics
