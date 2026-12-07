"""Aggregate all runs: IQM with bootstrap CIs, hypothesis tests, tables and figures.

    python analysis.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RUNS, FIG, RES = "results/runs", "figures", "results"
RNG = np.random.default_rng(0)
C = {"dqn": "#257de0", "ppo": "#f47230"}
SLOTS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 15, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def iqm(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return stats.trim_mean(x, 0.25) if n >= 4 else x.mean()


def boot_ci(x, fn=iqm, n=5000):
    x = np.asarray(x, float)
    b = [fn(RNG.choice(x, len(x))) for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def prob_improvement(x, y, n=2000):
    """P(a random run of X scores higher than a random run of Y), ties count half (Agarwal et al., 2021)."""
    f = lambda a, b: np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :]))
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = [f(RNG.choice(x, len(x)), RNG.choice(y, len(y))) for _ in range(n)]
    return f(x, y), np.percentile(b, [2.5, 97.5])


def load():
    rows, curves = [], []
    for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        s = json.load(open(os.path.join(d, "summary.json")))
        c = pd.read_csv(os.path.join(d, "curve.csv"))
        s.update(auc=c.eval_mean.mean(),
                 steps_to_200=c.step[c.eval_mean >= 200].min() if (c.eval_mean >= 200).any() else np.nan,
                 # a "collapse" = evaluation return falls by more than 100 points from one check to the next
                 collapses=int((c.eval_mean.diff() < -100).sum()),
                 final_curve=c.eval_mean.tail(5).mean())
        rows.append({k: v for k, v in s.items() if k != "config"})
        for k in ("algo", "variant", "reward", "seed"):
            c[k] = s[k]
        curves.append(c)
    return pd.DataFrame(rows), pd.concat(curves)


def curve_band(ax, cv, color, label, smooth=3):
    piv = cv.pivot_table(index="step", columns="seed", values="eval_mean")
    piv = piv.rolling(smooth, min_periods=1).mean()
    steps = piv.index.values / 1e6
    mid = piv.apply(iqm, axis=1)
    ci = np.array([boot_ci(r.values, n=400) for _, r in piv.iterrows()])
    ax.fill_between(steps, ci[:, 0], ci[:, 1], color=color, alpha=0.18, lw=0)
    ax.plot(steps, mid, color=color, lw=2, label=f"{label} (n={piv.shape[1]})")


def finish(ax, title, ylabel="Evaluation return (IQM)", ylim=(-400, 300)):
    ax.axhline(200, color=INK2, ls="--", lw=1)
    ax.text(0.01, 205, "solved = 200", color=INK2, fontsize=11, transform=ax.get_yaxis_transform())
    ax.set_xlabel("Environment steps (millions)"); ax.set_ylabel(ylabel); ax.set_title(title, loc="left")
    ax.set_ylim(*ylim); ax.legend(loc="lower right")


def group_stats(df):
    out = []
    for key, g in df.groupby(["algo", "variant", "reward"]):
        lo, hi = boot_ci(g.test_mean)
        out.append(dict(algo=key[0], variant=key[1], reward=key[2], n=len(g),
                        mean=g.test_mean.mean(), iqm=iqm(g.test_mean), ci_lo=lo, ci_hi=hi, std=g.test_mean.std(),
                        success=g.test_success.mean(), success_iqm=iqm(g.test_success),
                        solved_seeds=int((g.test_mean >= 200).sum()),
                        steps_to_200_median=g.steps_to_200.median(), reached_200=int(g.steps_to_200.notna().sum()),
                        auc=g.auc.mean(), collapses_per_run=g.collapses.mean(),
                        train_min=g.train_time_s.mean() / 60, main_fires=g.test_main_fires.mean(),
                        side_fires=g.test_side_fires.mean(), ep_len=g.test_len.mean()))
    return pd.DataFrame(out)


def main():
    os.makedirs(FIG, exist_ok=True)
    df, cv = load()
    df.to_csv(f"{RES}/all_runs.csv", index=False)
    gs = group_stats(df)
    gs.round(3).to_csv(f"{RES}/group_stats.csv", index=False)
    print(gs.round(2).to_string())
    report = {}

    e1 = df[(df.variant == "full") & (df.reward == "shaped")]
    d, p = e1[e1.algo == "dqn"], e1[e1.algo == "ppo"]
    if len(d) and len(p):
        pi, pci = prob_improvement(d.test_mean, p.test_mean)
        t = stats.ttest_ind(d.test_mean, p.test_mean, equal_var=False)
        report["E1"] = dict(P_dqn_better=pi, P_ci=list(pci), welch_t=t.statistic, welch_p=t.pvalue,
                            std_dqn=d.test_mean.std(), std_ppo=p.test_mean.std(),
                            levene_p=stats.levene(d.test_mean, p.test_mean).pvalue,
                            steps200_mwu_p=stats.mannwhitneyu(d.steps_to_200.fillna(2e6), p.steps_to_200.fillna(2e6)).pvalue)

        # Fig 1: E1 learning curves
        fig, ax = plt.subplots(figsize=(9, 5))
        for a in ("dqn", "ppo"):
            curve_band(ax, cv[(cv.algo == a) & (cv.variant == "full") & (cv.reward == "shaped")], C[a], "Double DQN" if a == "dqn" else "PPO")
        finish(ax, "E1: Learning curves (IQM across seeds, 95% bootstrap CI)")
        ax.set_xlim(0, 0.5)
        fig.savefig(f"{FIG}/e1_learning_curves.png"); plt.close(fig)

        # Fig 2: per-seed final test return and success
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
        for i, (col, lab, ylim) in enumerate((("test_mean", "Final test return (100 episodes)", (-200, 300)),
                                               ("test_success", "Landing success rate", (0, 1.05)))):
            ax = axs[i]
            for j, a in enumerate(("dqn", "ppo")):
                v = e1[e1.algo == a][col].values
                x = j + RNG.uniform(-0.12, 0.12, len(v))
                ax.scatter(x, v, s=60, color=C[a], edgecolor="white", lw=1.5, zorder=3)
                m = iqm(v); lo, hi = boot_ci(v)
                ax.errorbar(j + 0.3, m, yerr=[[m - lo], [hi - m]], fmt="D", color=INK, ms=7, capsize=5, lw=1.5)
                ax.text(j + 0.38, m, f"IQM {m:.0f}" if col == "test_mean" else f"IQM {m:.0%}", va="center", fontsize=11, color=INK)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Double DQN", "PPO"]); ax.set_xlim(-0.4, 1.9)
            ax.set_ylim(*ylim); ax.set_title(lab, loc="left", fontsize=13)
            if col == "test_mean":
                ax.axhline(200, color=INK2, ls="--", lw=1)
            else:
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        fig.suptitle("E1: Final performance per seed (dots) with IQM and 95% CI", x=0.01, ha="left", fontweight="bold")
        fig.tight_layout(); fig.savefig(f"{FIG}/e1_final_scores.png"); plt.close(fig)

        # Fig 3: efficiency — steps to 200 and wall-clock time
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
        budget = int(e1.steps.max())
        for j, a in enumerate(("dqn", "ppo")):
            g = e1[e1.algo == a]
            v = g.steps_to_200.dropna().values / 1e3
            if len(v):
                axs[0].scatter(j + RNG.uniform(-0.12, 0.12, len(v)), v, s=60, color=C[a], edgecolor="white", lw=1.5, zorder=3)
                axs[0].hlines(np.median(v), j - 0.25, j + 0.25, color=INK, lw=2)
                axs[0].text(j + 0.28, np.median(v), f"median {np.median(v):.0f}k\n({len(v)}/{len(g)} seeds)", va="center", fontsize=11)
            else:
                axs[0].text(j, budget / 1e3 * 0.5, f"never reached\nin {budget // 1000}k steps\n(0/{len(g)} seeds)",
                            ha="center", va="center", fontsize=11, color=INK)
            tm = g.train_time_s / 60
            axs[1].bar(j, tm.mean(), color=C[a], width=0.55)
            axs[1].errorbar(j, tm.mean(), yerr=tm.std(), color=INK, capsize=5)
            axs[1].text(j, tm.mean() + tm.std() + 0.2, f"{tm.mean():.1f} min", ha="center", fontsize=11)
        axs[0].set_ylim(0, budget / 1e3); axs[0].set_title("Steps until eval return first hits 200", loc="left", fontsize=13)
        axs[0].set_ylabel("Thousands of env steps")
        axs[1].set_title(f"Training time for {budget // 1000}k steps (1 CPU core)", loc="left", fontsize=13)
        axs[1].set_ylabel("Minutes")
        for ax in axs:
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Double DQN", "PPO"]); ax.set_xlim(-0.5, 1.9)
        axs[1].grid(axis="x", visible=False)
        fig.tight_layout(); fig.savefig(f"{FIG}/e1_efficiency.png"); plt.close(fig)

    # Fig: 1M-step validation runs (seed 0)
    vdirs = sorted(glob.glob("results/tuning/*_full_shaped_s0"))
    if vdirs:
        fig, ax = plt.subplots(figsize=(9, 5))
        val = {}
        for d in vdirs:
            m = json.load(open(os.path.join(d, "summary.json")))
            c = pd.read_csv(os.path.join(d, "curve.csv"))
            first = c.step[c.eval_mean >= 200].min()
            val[m["algo"]] = dict(test_mean=m["test_mean"], test_success=m["test_success"], first_200=first,
                                  train_min=m["train_time_s"] / 60)
            lab = "Double DQN" if m["algo"] == "dqn" else "PPO"
            ax.plot(c.step / 1e6, c.eval_mean.rolling(3, min_periods=1).mean(), color=C[m["algo"]], lw=2,
                    label=f"{lab}: first hits 200 at {first / 1e3:.0f}k steps")
        ax.axvline(0.5, color=INK2, lw=1, ls=":")
        ax.text(0.51, -370, "E1 budget (500k)", color=INK2, fontsize=11)
        finish(ax, "Validation runs to 1M steps (seed 0, one run each)", ylabel="Evaluation return (10 episodes)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
        fig.savefig(f"{FIG}/validation_1m.png"); plt.close(fig)
        report["validation_1M"] = val

    # Fig 4/5: ablations
    for a, variants, labels, name in (
            ("dqn", ["full", "no_target", "no_double"], ["Double DQN (full)", "No target network", "No Double Q"], "e2_dqn_ablation"),
            ("ppo", ["full", "no_adv_norm", "clip_0.1", "clip_0.3"], ["PPO (full, clip 0.2)", "No advantage norm", "Clip 0.1", "Clip 0.3"], "e3_ppo_ablation")):
        sub = cv[(cv.algo == a) & (cv.reward == "shaped")]
        if sub.variant.nunique() < 2:
            continue
        fig, ax = plt.subplots(figsize=(9, 5))
        for i, (v, lab) in enumerate(zip(variants, labels)):
            s = sub[sub.variant == v]
            if v == "full":  # same seeds as the ablations for a matched comparison
                s = s[s.seed.isin(sub[sub.variant != "full"].seed.unique())]
            if len(s):
                curve_band(ax, s, SLOTS[i], lab)
        finish(ax, ("E2: DQN ablation" if a == "dqn" else "E3: PPO ablation") + " (IQM, 95% CI)")
        fig.savefig(f"{FIG}/{name}.png"); plt.close(fig)

    # Fig 6: sparse reward
    sp = cv[cv.reward == "sparse"]
    if len(sp):
        fig, ax = plt.subplots(figsize=(9, 5))
        for a in ("dqn", "ppo"):
            s = sp[sp.algo == a]
            if len(s):
                curve_band(ax, s, C[a], ("Double DQN" if a == "dqn" else "PPO") + ", sparse reward")
            sh = cv[(cv.algo == a) & (cv.variant == "full") & (cv.reward == "shaped") & cv.seed.isin(s.seed.unique())]
            piv = sh.pivot_table(index="step", columns="seed", values="eval_mean").rolling(3, min_periods=1).mean()
            ax.plot(piv.index / 1e6, piv.apply(iqm, axis=1), color=C[a], lw=1.5, ls=":",
                    label=("Double DQN" if a == "dqn" else "PPO") + ", shaped (same seeds)")
        finish(ax, "E4: Sparse vs. shaped reward (scored with the standard reward)")
        fig.savefig(f"{FIG}/e4_sparse_reward.png"); plt.close(fig)

    # Fig 7: robustness
    if os.path.exists(f"{RES}/robustness.csv"):
        rb = pd.read_csv(f"{RES}/robustness.csv")
        rb["group"] = rb.algo.str.upper().str.replace("DQN", "Double DQN") + np.where(rb.steps >= 1_000_000, " 1M (seed 0)", " 500k (5 seeds)")
        order = ["nominal", "wind_5", "wind_10", "wind_15", "turbulence", "gravity_-8", "gravity_-11.9"]
        nice = ["Nominal", "Wind 5", "Wind 10", "Wind 15", "Turbulence", "Gravity −8", "Gravity −11.9"]
        agg = rb.groupby(["group", "condition"]).agg(success=("success", "mean"), ret=("mean_return", "mean"),
                                                     n=("seed", "count")).reset_index()
        agg.to_csv(f"{RES}/robustness_summary.csv", index=False)
        report["E5"] = agg.round(3).to_dict(orient="records")
        groups = [("Double DQN 500k (5 seeds)", SLOTS[0]), ("Double DQN 1M (seed 0)", "#8fbcf0"), ("PPO 1M (seed 0)", SLOTS[1])]
        fig, ax = plt.subplots(figsize=(12, 4.8))
        w = 0.27
        for j, (gname, col) in enumerate(groups):
            g = agg[agg.group == gname].set_index("condition").reindex(order)
            x = np.arange(len(order)) + (j - 1) * w
            ax.bar(x, g.success, w - 0.03, color=col, label=gname)
            for xi, sv in zip(x, g.success):
                ax.text(xi, sv + 0.02, f"{sv:.0%}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(nice)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.set_ylim(0, 1.15)
        ax.set_ylabel("Landing success rate"); ax.grid(axis="x", visible=False)
        ax.set_title("E5: Landing success under conditions never seen in training (50 episodes each)", loc="left")
        ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1))
        fig.savefig(f"{FIG}/e5_robustness.png"); plt.close(fig)

    # SB3 reference
    sb = [json.load(open(f)) for f in glob.glob(f"{RES}/sb3/*.json")]
    if sb:
        report["SB3"] = pd.DataFrame(sb).groupby("algo").agg(mean=("test_mean", "mean"), std=("test_mean", "std"),
                                                             n=("seed", "count"), success=("test_success", "mean")).round(2).to_dict()

    json.dump(report, open(f"{RES}/report.json", "w"), indent=2, default=float)
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
