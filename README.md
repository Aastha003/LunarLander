# Value-Based vs. Policy-Gradient Agents for Lunar Landing

Part 2 code for the RL project: from-scratch **Double DQN** and **PPO + GAE** agents (PyTorch) trained on
Gymnasium's `LunarLander-v3`, compared on final return, landing success, sample efficiency, wall-clock time,
seed variance and robustness to unseen wind, turbulence and gravity.

## Repository layout

| Path | What it is |
|---|---|
| `rl/common.py` | Seeding, environment construction, sparse-reward wrapper, success detection, batched evaluation |
| `rl/dqn.py` | Double DQN: replay buffer, target network, Huber loss, epsilon-greedy (ablation switches for target net / Double Q) |
| `rl/ppo.py` | PPO: separate actor/critic, GAE, clipped surrogate, entropy bonus, LR annealing, truncation bootstrapping |
| `train.py` | Trains one agent; writes `config.json`, `curve.csv`, `test.csv`, `summary.json`, checkpoints |
| `sb3_reference.py` | Stable-Baselines3 runs with the same hyperparameters, to check the from-scratch code |
| `robustness.py` | E5: evaluates trained policies under wind, turbulence and gravity changes |
| `analysis.py` | IQM, bootstrap confidence intervals, probability of improvement, Welch's t-test, all figures |
| `record_demo.py` | Records labelled demo videos (learning progression + robustness failures) |
| `scripts/run_all.sh`, `scripts/jobs.txt` | Runs every experiment, then robustness and analysis |
| `results/` | All run outputs (`runs/`, `tuning/`, `sb3/`) and aggregate tables |
| `figures/`, `videos/` | Generated plots and demo videos |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11+
pip install -r requirements.txt
# ffmpeg is needed only for record_demo.py (e.g. `sudo apt install ffmpeg` or `brew install ffmpeg`)
```

## Reproducing the results

```bash
# one run (about 7 min for DQN, 1.5 min for PPO at 500k steps on one CPU core)
python train.py --algo dqn --seed 100 --steps 500000
python train.py --algo ppo --seed 100 --steps 500000

# everything in scripts/jobs.txt, two runs at a time, then robustness + analysis
bash scripts/run_all.sh 2

# demo video (defaults: DQN seed 102, PPO seed 102, PPO 1M validation run)
python record_demo.py
```

Other options: `--variant` (`no_target`, `no_double` for DQN; `no_adv_norm`, `clip_0.1`, `clip_0.3` for PPO),
`--reward sparse`, `--eval_every`, `--eval_episodes`, `--test_episodes`.

Seeds: tuning/validation used seed 0; the main experiment uses seeds 100–104; the final 100-episode test uses
held-out environment seeds (`1,000,000 + 1000 × seed`) never used in training.

## Evaluation protocol

* Every 10,000 environment steps: 10 deterministic episodes on separate evaluation seeds (greedy action for DQN,
  most likely action for PPO). These form the learning curves.
* After training: 100 test episodes on held-out seeds. **Success** = the lander comes to rest, both legs down,
  between the flags.
* Across seeds: interquartile mean (IQM) with 95% bootstrap confidence intervals and probability of improvement
  (Agarwal et al., 2021); Welch's t-test as a secondary check.
* Robustness: 50 episodes per condition: wind power 5/10/15, turbulence 1.5, gravity −8 and −12.

## Headline results (500k steps, 5 seeds each)

| | Double DQN | PPO |
|---|---|---|
| Final test return, IQM [95% CI] | 229.5 [198.3, 264.8] | −61.8 [−131.5, −19.2] |
| Landing success | 79.8% | 0% (hovers until the time limit) |
| Steps to first 200 evaluation (median) | 130k | not reached |
| Training time (1 CPU core) | 7.2 min | 1.6 min |

In the 1M-step validation runs, PPO also solves the task (first 200 at 860k steps, 92% landings). Full tables,
hypothesis verdicts and **every change from the Part 1 plan, with reasons**, are in [`RESULTS.md`](RESULTS.md).
The presentation narration is in [`SCRIPT.md`](SCRIPT.md); the demo video is `videos/demo_full.mp4`.
