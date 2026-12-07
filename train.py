"""Train one agent and save its learning curve, final test results and checkpoints.

Examples:
    python train.py --algo dqn --seed 100
    python train.py --algo ppo --seed 100 --variant no_adv_norm
    python train.py --algo dqn --seed 100 --reward sparse
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from rl.common import evaluate, set_seed
from rl.dqn import DQN_DEFAULTS, train_dqn
from rl.ppo import PPO_DEFAULTS, train_ppo

VARIANTS = {
    "dqn": {"full": {}, "no_target": {"target_network": False}, "no_double": {"double_q": False}},
    "ppo": {"full": {}, "no_adv_norm": {"adv_norm": False}, "clip_0.1": {"clip": 0.1}, "clip_0.3": {"clip": 0.3}},
}
EVAL_SEED_BASE = 10_000      # evaluation during training
TEST_SEED_BASE = 1_000_000   # held-out seeds for the final 100-episode test


class EvalCallback:
    def __init__(self, every, n_episodes):
        self.every, self.n, self.next, self.eval_time = every, n_episodes, every, 0.0

    def due(self, step):
        return step >= self.next

    def __call__(self, step, policy_fn, elapsed):
        self.next += self.every
        t = time.time()
        res = evaluate(policy_fn, self.n, EVAL_SEED_BASE + step)
        self.eval_time += time.time() - t
        rets = [r["ret"] for r in res]
        row = dict(step=step, eval_mean=np.mean(rets), eval_std=np.std(rets),
                   eval_success=np.mean([r["success"] for r in res]),
                   train_time=elapsed - self.eval_time)
        print(f"step {step:>8d}  eval {row['eval_mean']:8.1f}  success {row['eval_success']:.2f}  "
              f"t {row['train_time']:6.0f}s", flush=True)
        return row


class CheckpointCallback:
    def __init__(self, path, steps):
        self.path, self.steps = path, sorted(steps)

    def __call__(self, step, net):
        if self.steps and step >= self.steps[0]:
            torch.save(net.state_dict(), os.path.join(self.path, f"ckpt_{self.steps.pop(0)}.pt"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--variant", default="full")
    p.add_argument("--reward", choices=["shaped", "sparse"], default="shaped")
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--eval_every", type=int, default=10_000)
    p.add_argument("--eval_episodes", type=int, default=10)
    p.add_argument("--test_episodes", type=int, default=100)
    p.add_argument("--out", default="results/runs")
    a = p.parse_args()

    torch.set_num_threads(1)
    set_seed(a.seed)
    cfg = dict(DQN_DEFAULTS if a.algo == "dqn" else PPO_DEFAULTS)
    cfg.update(VARIANTS[a.algo][a.variant])
    name = f"{a.algo}_{a.variant}_{a.reward}_s{a.seed}"
    out = os.path.join(a.out, name)
    os.makedirs(out, exist_ok=True)
    meta = dict(algo=a.algo, variant=a.variant, reward=a.reward, seed=a.seed, steps=a.steps, config=cfg)
    json.dump(meta, open(os.path.join(out, "config.json"), "w"), indent=2)

    ev = EvalCallback(a.eval_every, a.eval_episodes)
    ck = CheckpointCallback(out, [50_000, 200_000, 500_000])
    fn = train_dqn if a.algo == "dqn" else train_ppo
    policy, net, log, wall = fn(cfg, a.steps, a.seed, a.reward, ev, ck)
    torch.save(net.state_dict(), os.path.join(out, "final.pt"))
    pd.DataFrame(log).to_csv(os.path.join(out, "curve.csv"), index=False)

    test = pd.DataFrame(evaluate(policy, a.test_episodes, TEST_SEED_BASE + 1000 * a.seed))
    test.to_csv(os.path.join(out, "test.csv"), index=False)
    summary = dict(meta, train_time_s=wall - ev.eval_time, test_mean=test.ret.mean(),
                   test_success=test.success.mean(), test_main_fires=test.main_fires.mean(),
                   test_side_fires=test.side_fires.mean(), test_len=test.len.mean())
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2, default=float)
    print(f"DONE {name}: test {summary['test_mean']:.1f}, success {summary['test_success']:.2f}, "
          f"train time {summary['train_time_s']:.0f}s")


if __name__ == "__main__":
    main()
