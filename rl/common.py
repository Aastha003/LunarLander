"""Shared utilities: seeding, environment construction, reward variants and evaluation."""
import random

import gymnasium as gym
import numpy as np
import torch

ENV_ID = "LunarLander-v3"

# Conditions used for the robustness test (E5). None of these are seen during training.
ROBUSTNESS_CONDITIONS = {
    "nominal": {},
    "wind_5": {"enable_wind": True, "wind_power": 5.0, "turbulence_power": 0.0},
    "wind_10": {"enable_wind": True, "wind_power": 10.0, "turbulence_power": 0.0},
    "wind_15": {"enable_wind": True, "wind_power": 15.0, "turbulence_power": 0.0},
    "turbulence": {"enable_wind": True, "wind_power": 0.0, "turbulence_power": 1.5},
    "gravity_-8": {"gravity": -8.0},
    "gravity_-11.9": {"gravity": -11.9},  # Gymnasium requires gravity > -12
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SparseReward(gym.Wrapper):
    """Keeps only the terminal +/-100 and the +/-10 leg-contact terms of LunarLander's reward.

    Removes the distance/velocity/angle shaping and the fuel costs. The original reward is
    still passed through in info["orig_reward"] so evaluation always uses the standard score.
    """

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._legs = obs[6] + obs[7]
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        legs = obs[6] + obs[7]
        sparse = 10.0 * (legs - self._legs)
        self._legs = legs
        if term:
            sparse += 100.0 if r > 50 else -100.0  # the env adds +100 on rest, -100 on crash/out of bounds
        info["orig_reward"] = r
        return obs, float(sparse), term, trunc, info


def make_env(reward: str = "shaped", render_mode=None, **env_kwargs):
    env = gym.make(ENV_ID, render_mode=render_mode, **env_kwargs)
    if reward == "sparse":
        env = SparseReward(env)
    return env


def is_success(env) -> bool:
    """True if the lander came to rest between the flags (|x| <= 0.2 in state units) without crashing.

    Leg-contact flags are not required: Box2D can clear one once the lander body goes to sleep.
    """
    u = env.unwrapped
    if u.game_over or u.lander is None:
        return False
    x = (u.lander.position.x - 10.0) / 10.0  # VIEWPORT_W / SCALE / 2 == 10
    return (not u.lander.awake) and abs(x) <= 0.2


@torch.no_grad()
def evaluate(policy_fn, n_episodes: int, seed_start: int, env_kwargs=None, n_parallel: int = 10):
    """Runs deterministic episodes and returns per-episode stats.

    policy_fn maps a (N, 8) float32 numpy array to N integer actions.
    Episodes are run n_parallel at a time so the network is called on a batch.
    """
    env_kwargs = env_kwargs or {}
    results = []
    next_ep = 0
    while next_ep < n_episodes:
        k = min(n_parallel, n_episodes - next_ep)
        envs = [make_env(**env_kwargs) for _ in range(k)]
        obs = np.stack([e.reset(seed=seed_start + next_ep + i)[0] for i, e in enumerate(envs)])
        ret = np.zeros(k); length = np.zeros(k, dtype=int)
        main = np.zeros(k, dtype=int); side = np.zeros(k, dtype=int)
        done = np.zeros(k, dtype=bool); success = np.zeros(k, dtype=bool)
        while not done.all():
            acts = policy_fn(obs.astype(np.float32))
            for i, e in enumerate(envs):
                if done[i]:
                    continue
                a = int(acts[i])
                o, r, term, trunc, _ = e.step(a)
                obs[i] = o; ret[i] += r; length[i] += 1
                main[i] += a == 2; side[i] += a in (1, 3)
                if term or trunc:
                    done[i] = True
                    success[i] = term and is_success(e)
        for i in range(k):
            results.append(dict(ret=ret[i], len=length[i], success=bool(success[i]),
                                main_fires=main[i], side_fires=side[i]))
            envs[i].close()
        next_ep += k
    return results
