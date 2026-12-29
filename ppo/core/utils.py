"""Small shared utilities for seeding, schedules, and diagnostics."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def explained_variance(returns: torch.Tensor, values: torch.Tensor) -> float:
    """Return 1 - Var(returns - values) / Var(returns), guarding tiny variance."""
    if returns.numel() <= 1:
        return 0.0
    target_var = returns.var(unbiased=False)
    if float(target_var) <= 1e-6:
        return 0.0
    residual_var = (returns - values).var(unbiased=False)
    return float(1.0 - residual_var / target_var)


def linear_lr_schedule(initial_lr: float, update: int, num_updates: int) -> float:
    """Linearly decay learning rate from initial_lr toward zero by the last update."""
    if num_updates <= 1:
        return initial_lr
    fraction = 1.0 - (update - 1) / num_updates
    return max(initial_lr * fraction, 0.0)
