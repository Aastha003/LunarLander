"""Stable-Baselines3 reference runs with the same hyperparameters, used to check the from-scratch agents.

    python sb3_reference.py --algo dqn --seed 0
"""
import argparse
import json
import os
import time

import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env

from rl.common import evaluate, make_env
from rl.dqn import DQN_DEFAULTS as D
from rl.ppo import PPO_DEFAULTS as P
from train import TEST_SEED_BASE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--out", default="results/sb3")
    a = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.time()
    if a.algo == "dqn":
        model = DQN("MlpPolicy", make_env(), learning_rate=D["lr"], buffer_size=D["buffer_size"],
                    learning_starts=D["learning_starts"], batch_size=D["batch_size"], gamma=D["gamma"],
                    train_freq=D["train_freq"], gradient_steps=1, target_update_interval=D["target_update"],
                    exploration_fraction=D["eps_fraction"], exploration_final_eps=D["eps_end"],
                    max_grad_norm=D["grad_clip"], policy_kwargs=dict(net_arch=[256, 256]), seed=a.seed, device="cpu")
        # Note: SB3's DQN is vanilla (not Double) DQN.
    else:
        lin = lambda f: f * P["lr"]
        model = PPO("MlpPolicy", make_vec_env(make_env, n_envs=P["n_envs"], seed=a.seed), learning_rate=lin,
                    n_steps=P["n_steps"], batch_size=P["minibatch"], n_epochs=P["n_epochs"], gamma=P["gamma"],
                    gae_lambda=P["gae_lambda"], clip_range=P["clip"], ent_coef=P["ent_coef"], seed=a.seed, device="cpu")
    model.learn(a.steps)
    wall = time.time() - t0
    pol = lambda o: model.predict(o, deterministic=True)[0]
    res = evaluate(pol, 100, TEST_SEED_BASE + 1000 * a.seed)
    out = dict(algo=a.algo, seed=a.seed, train_time_s=wall,
               test_mean=sum(r["ret"] for r in res) / len(res),
               test_success=sum(r["success"] for r in res) / len(res))
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, f"sb3_{a.algo}_s{a.seed}.json"), "w"), indent=2)
    print(out)


if __name__ == "__main__":
    main()
