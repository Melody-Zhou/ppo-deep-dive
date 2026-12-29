"""Environment smoke test：环境与 API 冒烟检查。

在运行 PPO 之前确认：
- torch / gymnasium 版本与 CUDA 可用性
- CartPole / LunarLander 的 observation_space 与 action_space
- 随机策略的 CartPole 平均回报（基线）
- terminated vs truncated 的实际行为
- Gymnasium 单环境与 SyncVectorEnv 的 auto-reset / final_observation 行为

LunarLander 需要 gymnasium[box2d]，本项目已将其列入依赖。
"""

import gymnasium as gym
import numpy as np
import torch


def random_policy_avg(env_id="CartPole-v1", episodes=20, seed=0):
    env = gym.make(env_id)
    returns = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        ep_return = 0.0
        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += float(reward)
            if terminated or truncated:
                break
        returns.append(ep_return)
    env.close()
    return float(np.mean(returns)), returns


def probe_truncation():
    env = gym.make("CartPole-v1", max_episode_steps=10)
    obs, info = env.reset(seed=0)
    print("  initial info keys:", list(info.keys()))
    for step in range(1, 20):
        obs, reward, terminated, truncated, info = env.step(0)
        if terminated or truncated:
            print(f"  step {step}: terminated={terminated}, truncated={truncated}")
            print("  info keys:", list(info.keys()))
            if "final_observation" in info:
                final_obs = info["final_observation"]
                print(
                    "  final_observation:",
                    None if final_obs is None else np.asarray(final_obs).shape,
                    "| obs:",
                    np.asarray(obs).shape,
                )
            else:
                print("  'final_observation' not in info")
                print("  obs (returned by step):", np.asarray(obs).shape, np.asarray(obs))
            break
    env.close()


def make_cartpole_thunk(max_episode_steps=5):
    def thunk():
        return gym.make("CartPole-v1", max_episode_steps=max_episode_steps)

    return thunk


def print_final_observation(infos):
    if "final_observation" not in infos:
        print("    info has no 'final_observation'")
        return
    final_obs = infos["final_observation"]
    print("    final_observation type:", type(final_obs))
    try:
        for i, item in enumerate(final_obs):
            print(f"      [{i}]", None if item is None else np.asarray(item).shape)
    except TypeError:
        print("    final_observation:", getattr(final_obs, "shape", None), final_obs)


def probe_vector_env():
    from gymnasium.vector import AutoresetMode, SyncVectorEnv

    for mode in [AutoresetMode.NEXT_STEP, AutoresetMode.SAME_STEP]:
        print(f"  -- autoreset_mode={mode} --")
        envs = SyncVectorEnv([make_cartpole_thunk(5) for _ in range(2)], autoreset_mode=mode)
        obs, infos = envs.reset(seed=0)
        print("  reset obs shape:", np.asarray(obs).shape, "| reset infos keys:", list(infos.keys()))
        for step in range(1, 8):
            actions = np.array([0, 0])
            obs, rewards, terminations, truncations, infos = envs.step(actions)
            print(
                f"  step {step}: obs={np.asarray(obs).shape}, rewards={np.asarray(rewards).tolist()}, "
                f"terminations={np.asarray(terminations).tolist()}, "
                f"truncations={np.asarray(truncations).tolist()}"
            )
            if np.any(terminations) or np.any(truncations) or infos:
                print("    info keys:", list(infos.keys()))
                if "final_obs" in infos:
                    final_obs = infos["final_obs"]
                    print(
                        "    final_obs:",
                        type(final_obs).__name__,
                        [None if x is None else np.asarray(x).shape for x in final_obs],
                    )
                if "final_observation" in infos:
                    print_final_observation(infos)
        envs.close()


if __name__ == "__main__":
    print("torch:", torch.__version__, "| cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
    print("gymnasium:", gym.__version__)

    for env_id in ["CartPole-v1", "LunarLander-v3"]:
        try:
            env = gym.make(env_id)
            print(f"{env_id}: obs={env.observation_space}, action={env.action_space}")
            env.close()
        except Exception as exc:  # noqa: BLE001 - 冒烟阶段要看到具体错误
            print(f"{env_id}: ERROR {exc!r}")

    mean_return, returns = random_policy_avg()
    print(f"CartPole random policy, 20 episodes: mean={mean_return:.2f}")
    print("  returns:", returns)

    print("\n[truncation probe: CartPole max_episode_steps=10]")
    probe_truncation()

    print("\n[SyncVectorEnv probe: 2 个 CartPole max_episode_steps=5]")
    probe_vector_env()
