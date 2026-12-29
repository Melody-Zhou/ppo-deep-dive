"""Rollout collection for synchronized vectorized environments."""

from __future__ import annotations

import numpy as np
import torch
from gymnasium.vector import SyncVectorEnv
from torch.distributions import Categorical

from ppo.core.buffer import RolloutBuffer
from ppo.core.config import PPOConfig


def collect_rollout(
    envs: SyncVectorEnv,
    policy,
    value,
    obs: np.ndarray,
    num_steps: int,
    cfg: PPOConfig,
) -> tuple[RolloutBuffer, np.ndarray]:
    """Collect ``num_steps`` steps from each of ``num_envs`` environments.

    The environment uses ``AutoresetMode.SAME_STEP``: when an environment is
    done, the step returns its reset observation in ``next_obs`` and exposes the
    final pre-reset observation in ``infos["final_obs"]``. For value
    bootstrapping we therefore use:

    - terminated: next value = 0
    - truncated: next value = V(final_obs)
    - otherwise: next value = V(next_obs)

    ``cfg.bootstrap_mode="reset_obs"`` intentionally skips both the final_obs
    substitution and the terminated mask, using the auto-reset ``next_obs``
    directly. It exists only as a controlled bug for ablation studies.

    Returns ``(buffer, next_obs)``, where ``next_obs`` is the observation to pass
    to the next rollout collection call.
    """
    device = cfg.device
    num_envs = np.asarray(obs).shape[0]
    if num_envs != cfg.num_envs:
        raise ValueError(f"expected {cfg.num_envs} environments, got {num_envs}")

    obs_arr = np.asarray(obs, dtype=np.float32)
    obs_list: list[torch.Tensor] = []
    actions_list: list[torch.Tensor] = []
    logprobs_list: list[torch.Tensor] = []
    rewards_list: list[torch.Tensor] = []
    values_list: list[torch.Tensor] = []
    next_values_list: list[torch.Tensor] = []
    terminated_list: list[torch.Tensor] = []
    truncated_list: list[torch.Tensor] = []

    for _ in range(num_steps):
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=device)

        with torch.no_grad():
            logits = policy(obs_t)
            dist = Categorical(logits=logits)
            action = dist.sample()
            logprob = dist.log_prob(action)
            value_t = value(obs_t)

        next_obs, rewards, terminations, truncations, infos = envs.step(
            action.detach().cpu().numpy()
        )
        next_obs_arr = np.asarray(next_obs, dtype=np.float32).copy()
        term = np.asarray(terminations, dtype=bool)
        trunc = np.asarray(truncations, dtype=bool)
        done = term | trunc

        terminated_t = torch.as_tensor(term, dtype=torch.bool, device=device)
        truncated_t = torch.as_tensor(trunc, dtype=torch.bool, device=device)

        if cfg.bootstrap_mode == "correct":
            # Under SAME_STEP auto-reset, next_obs for done environments is the
            # reset observation. Use final_obs for value bootstrapping instead.
            final_obs = infos.get("final_obs") if isinstance(infos, dict) else None
            if final_obs is not None:
                for i in range(num_envs):
                    if done[i] and final_obs[i] is not None:
                        next_obs_arr[i] = np.asarray(final_obs[i], dtype=np.float32)

            if trunc.any():
                missing = [
                    i
                    for i in range(num_envs)
                    if trunc[i] and (final_obs is None or final_obs[i] is None)
                ]
                if missing:
                    raise RuntimeError(
                        "truncated environments are missing infos['final_obs'] for "
                        f"env indices {missing}; SAME_STEP auto-reset requires final_obs"
                    )

            next_obs_t = torch.as_tensor(next_obs_arr, dtype=torch.float32, device=device)
            with torch.no_grad():
                next_value_t = value(next_obs_t)
            next_value_t = torch.where(
                terminated_t,
                torch.zeros_like(next_value_t),
                next_value_t,
            )
        else:
            # Controlled bug ablation: treat the auto-reset next_obs as the
            # bootstrap state even for terminated/truncated environments.
            reset_obs_t = torch.as_tensor(
                next_obs_arr, dtype=torch.float32, device=device
            )
            with torch.no_grad():
                next_value_t = value(reset_obs_t)

        obs_list.append(obs_t)
        actions_list.append(action.detach().to(device=device, dtype=torch.long))
        logprobs_list.append(logprob.detach())
        rewards_list.append(
            torch.as_tensor(np.asarray(rewards, dtype=np.float32), device=device)
        )
        values_list.append(value_t.detach())
        next_values_list.append(next_value_t.detach())
        terminated_list.append(terminated_t)
        truncated_list.append(truncated_t)

        # Keep the reset observation returned by SAME_STEP for the next step.
        obs_arr = np.asarray(next_obs, dtype=np.float32)

    buffer = RolloutBuffer(
        obs=torch.stack(obs_list),
        actions=torch.stack(actions_list),
        logprobs=torch.stack(logprobs_list),
        rewards=torch.stack(rewards_list),
        values=torch.stack(values_list),
        next_values=torch.stack(next_values_list),
        terminated=torch.stack(terminated_list),
        truncated=torch.stack(truncated_list),
    )
    return buffer, obs_arr
