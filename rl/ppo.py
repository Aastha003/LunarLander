"""PPO with GAE written from scratch in PyTorch (Schulman et al., 2016; 2017)."""
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from .common import make_env

PPO_DEFAULTS = dict(
    lr=3e-4, anneal_lr=True, gamma=0.999, gae_lambda=0.98, n_envs=16, n_steps=1024,
    n_epochs=4, minibatch=64, clip=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
    hidden=64, adv_norm=True,  # adv_norm and clip are varied in the E3 ablation
)


def layer(i, o, std=np.sqrt(2)):
    l = nn.Linear(i, o)
    nn.init.orthogonal_(l.weight, std)
    nn.init.zeros_(l.bias)
    return l


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs (8 -> 64 -> 64, tanh)."""

    def __init__(self, obs_dim=8, n_actions=4, hidden=64):
        super().__init__()
        self.actor = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
                                   layer(hidden, n_actions, 0.01))
        self.critic = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(),
                                    layer(hidden, 1, 1.0))

    def dist(self, x):
        return torch.distributions.Categorical(logits=self.actor(x))

    def value(self, x):
        return self.critic(x).squeeze(-1)


class PPOAgent:
    def __init__(self, cfg):
        self.cfg = cfg
        self.net = ActorCritic(hidden=cfg["hidden"])
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"], eps=1e-5)

    def act(self, obs_batch):
        """Deterministic policy used for evaluation: the most likely action."""
        with torch.no_grad():
            return self.net.actor(torch.as_tensor(obs_batch)).argmax(1).numpy()


def train_ppo(cfg, total_steps, seed, reward, eval_cb, ckpt_cb):
    c = cfg
    envs = gym.vector.SyncVectorEnv([lambda: make_env(reward=reward) for _ in range(c["n_envs"])],
                                    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    envs.action_space.seed(seed)
    agent = PPOAgent(c)
    N, T = c["n_envs"], c["n_steps"]
    obs_buf = torch.zeros(T, N, 8); act_buf = torch.zeros(T, N, dtype=torch.long)
    logp_buf = torch.zeros(T, N); rew_buf = torch.zeros(T, N)
    done_buf = torch.zeros(T, N); val_buf = torch.zeros(T, N)
    obs, _ = envs.reset(seed=seed)
    obs = torch.as_tensor(obs, dtype=torch.float32)
    n_updates = total_steps // (N * T)
    step, log, ep_rets = 0, [], []
    run_ret = np.zeros(N)
    t0 = time.time()
    for upd in range(n_updates):
        if c["anneal_lr"]:
            for g in agent.opt.param_groups:
                g["lr"] = c["lr"] * (1.0 - upd / n_updates)
        # ---- collect a rollout ----
        for t in range(T):
            with torch.no_grad():
                d = agent.net.dist(obs)
                a = d.sample()
                v = agent.net.value(obs)
            o2, r, term, trunc, info = envs.step(a.numpy())
            r = r.astype(np.float32)
            run_ret += r
            # Bootstrap through time-limit truncation using the value of the true final observation.
            if trunc.any():
                fo = np.stack([info["final_obs"][i] if trunc[i] else o2[i] for i in range(N)]).astype(np.float32)
                with torch.no_grad():
                    fv = agent.net.value(torch.as_tensor(fo)).numpy()
                r = r + c["gamma"] * fv * trunc
            for i in np.where(term | trunc)[0]:
                ep_rets.append(run_ret[i]); run_ret[i] = 0.0
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, a, d.log_prob(a), v
            rew_buf[t] = torch.as_tensor(r)
            done_buf[t] = torch.as_tensor((term | trunc).astype(np.float32))
            obs = torch.as_tensor(o2, dtype=torch.float32)
            step += N
            if eval_cb.due(step):
                row = eval_cb(step, agent.act, time.time() - t0)
                row.update(train_ret=np.mean(ep_rets[-20:]) if ep_rets else np.nan, lr=agent.opt.param_groups[0]["lr"])
                log.append(row)
            ckpt_cb(step, agent.net)
        # ---- generalized advantage estimation ----
        with torch.no_grad():
            next_v = agent.net.value(obs)
        adv = torch.zeros(T, N); last = torch.zeros(N)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else val_buf[t + 1]
            nonterm = 1.0 - done_buf[t]
            delta = rew_buf[t] + c["gamma"] * nv * nonterm - val_buf[t]
            last = delta + c["gamma"] * c["gae_lambda"] * nonterm * last
            adv[t] = last
        ret = adv + val_buf
        # ---- clipped-surrogate updates ----
        b_obs, b_act, b_logp = obs_buf.reshape(-1, 8), act_buf.reshape(-1), logp_buf.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        B = N * T
        for _ in range(c["n_epochs"]):
            perm = torch.randperm(B)
            for s in range(0, B, c["minibatch"]):
                mb = perm[s:s + c["minibatch"]]
                d = agent.net.dist(b_obs[mb])
                ratio = (d.log_prob(b_act[mb]) - b_logp[mb]).exp()
                A = b_adv[mb]
                if c["adv_norm"]:
                    A = (A - A.mean()) / (A.std() + 1e-8)
                pg = -torch.min(ratio * A, ratio.clamp(1 - c["clip"], 1 + c["clip"]) * A).mean()
                vf = 0.5 * (agent.net.value(b_obs[mb]) - b_ret[mb]).pow(2).mean()
                loss = pg + c["vf_coef"] * vf - c["ent_coef"] * d.entropy().mean()
                agent.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.net.parameters(), c["max_grad_norm"])
                agent.opt.step()
    envs.close()
    return agent.act, agent.net, log, time.time() - t0
