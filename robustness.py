"""E5: evaluate trained E1 policies, without retraining, under wind, turbulence and changed gravity.

    python robustness.py --runs results/runs --episodes 50
"""
import argparse
import glob
import json
import os

import pandas as pd
import torch

from rl.common import ROBUSTNESS_CONDITIONS, evaluate
from rl.dqn import QNet
from rl.ppo import ActorCritic


def load_policy(run_dir):
    meta = json.load(open(os.path.join(run_dir, "config.json")))
    if meta["algo"] == "dqn":
        net = QNet(hidden=meta["config"]["hidden"]); fwd = lambda x: net(x)
    else:
        net = ActorCritic(hidden=meta["config"]["hidden"]); fwd = lambda x: net.actor(x)
    net.load_state_dict(torch.load(os.path.join(run_dir, "final.pt")))
    net.eval()

    def policy(obs):
        with torch.no_grad():
            return fwd(torch.as_tensor(obs)).argmax(1).numpy()
    return meta, policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--extra", default="results/tuning", help="also test the 1M-step validation policies")
    ap.add_argument("--out", default="results/robustness.csv")
    a = ap.parse_args()
    torch.set_num_threads(1)
    rows = []
    dirs = sorted(glob.glob(os.path.join(a.runs, "*_full_shaped_s*")))
    dirs += sorted(glob.glob(os.path.join(a.extra, "*_full_shaped_s*"))) if a.extra else []
    for d in dirs:
        meta, pol = load_policy(d)
        for cond, kw in ROBUSTNESS_CONDITIONS.items():
            res = pd.DataFrame(evaluate(pol, a.episodes, 2_000_000 + 1000 * meta["seed"], env_kwargs=kw))
            rows.append(dict(algo=meta["algo"], seed=meta["seed"], steps=meta["steps"], condition=cond,
                             mean_return=res.ret.mean(), success=res.success.mean()))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
