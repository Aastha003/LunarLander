"""Double DQN written from scratch in PyTorch (Mnih et al., 2015; van Hasselt et al., 2016)."""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import make_env

DQN_DEFAULTS = dict(
    lr=6.3e-4, gamma=0.99, batch_size=128, buffer_size=50_000, learning_starts=1_000,
    train_freq=4, target_update=250, eps_start=1.0, eps_end=0.05, eps_fraction=0.12,
    grad_clip=10.0, hidden=256,
    double_q=True, target_network=True,  # switched off one at a time in the E2 ablation
)


class QNet(nn.Module):
    def __init__(self, obs_dim=8, n_actions=4, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, size, obs_dim=8):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros(size, np.int64)
        self.rew = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.size, self.ptr, self.full = size, 0, False

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.done[i] = o, a, r, o2, d
        self.ptr = (i + 1) % self.size
        self.full = self.full or self.ptr == 0

    def sample(self, n, rng):
        idx = rng.integers(0, self.size if self.full else self.ptr, n)
        return (torch.from_numpy(self.obs[idx]), torch.from_numpy(self.act[idx]),
                torch.from_numpy(self.rew[idx]), torch.from_numpy(self.next_obs[idx]),
                torch.from_numpy(self.done[idx]))


class DQNAgent:
    def __init__(self, cfg):
        self.cfg = cfg
        self.q = QNet(hidden=cfg["hidden"])
        self.q_target = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg["lr"])

    def act(self, obs_batch):
        with torch.no_grad():
            return self.q(torch.as_tensor(obs_batch)).argmax(1).numpy()

    def update(self, batch):
        c = self.cfg
        o, a, r, o2, d = batch
        with torch.no_grad():
            # Without a target network the bootstrap uses the online network itself.
            tgt_net = self.q_target if c["target_network"] else self.q
            if c["double_q"]:
                a2 = self.q(o2).argmax(1, keepdim=True)           # online net selects
                q_next = tgt_net(o2).gather(1, a2).squeeze(1)    # target net evaluates
            else:
                q_next = tgt_net(o2).max(1).values
            y = r + c["gamma"] * (1.0 - d) * q_next
        q_sa = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_sa, y)  # Huber loss
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), c["grad_clip"])
        self.opt.step()
        return loss.item(), q_sa.mean().item()


def train_dqn(cfg, total_steps, seed, reward, eval_cb, ckpt_cb):
    """Trains one DQN agent. eval_cb(step, agent) and ckpt_cb(step, agent) are called by the runner."""
    rng = np.random.default_rng(seed)
    env = make_env(reward=reward)
    env.action_space.seed(seed)
    agent = DQNAgent(cfg)
    buf = ReplayBuffer(cfg["buffer_size"])
    obs, _ = env.reset(seed=seed)
    log = []
    ep_ret, ep_rets, losses, qvals = 0.0, [], [], []
    t0 = time.time()
    eps_steps = cfg["eps_fraction"] * total_steps
    for step in range(1, total_steps + 1):
        eps = max(cfg["eps_end"], cfg["eps_start"] - (cfg["eps_start"] - cfg["eps_end"]) * step / eps_steps)
        a = env.action_space.sample() if rng.random() < eps else int(agent.act(obs[None])[0])
        o2, r, term, trunc, _ = env.step(a)
        buf.add(obs, a, r, o2, float(term))  # time-limit truncation is not a true terminal
        obs, ep_ret = o2, ep_ret + r
        if term or trunc:
            ep_rets.append(ep_ret); ep_ret = 0.0
            obs, _ = env.reset()
        if step >= cfg["learning_starts"] and step % cfg["train_freq"] == 0:
            l, qm = agent.update(buf.sample(cfg["batch_size"], rng))
            losses.append(l); qvals.append(qm)
        if cfg["target_network"] and step % cfg["target_update"] == 0:
            agent.q_target.load_state_dict(agent.q.state_dict())
        if eval_cb.due(step):
            row = eval_cb(step, agent.act, time.time() - t0)
            row.update(eps=eps, train_ret=np.mean(ep_rets[-20:]) if ep_rets else np.nan,
                       loss=np.mean(losses) if losses else np.nan,
                       mean_q=np.mean(qvals) if qvals else np.nan)
            losses, qvals = [], []
            log.append(row)
        ckpt_cb(step, agent.q)
    env.close()
    return agent.act, agent.q, log, time.time() - t0
