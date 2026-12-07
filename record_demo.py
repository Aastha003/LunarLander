"""Record labelled demo clips of trained agents and join them into one demo video.

    python record_demo.py --dqn results/runs/dqn_full_shaped_s101 --ppo results/runs/ppo_full_shaped_s103
"""
import argparse
import json
import os
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from rl.common import ROBUSTNESS_CONDITIONS, is_success, make_env
from rl.dqn import QNet
from rl.ppo import ActorCritic

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def policy_from(run_dir, ckpt):
    meta = json.load(open(os.path.join(run_dir, "config.json")))
    net = QNet() if meta["algo"] == "dqn" else ActorCritic()
    net.load_state_dict(torch.load(os.path.join(run_dir, ckpt)))
    fwd = net if meta["algo"] == "dqn" else net.actor
    return lambda o: int(fwd(torch.as_tensor(o[None], dtype=torch.float32)).argmax(1)[0])


def label(frame, title, sub):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    try:
        f1, f2 = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 16)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    d.rectangle([0, 0, img.width, 58], fill=(15, 18, 30))
    d.text((12, 6), title, fill=(255, 255, 255), font=f1)
    d.text((12, 34), sub, fill=(190, 200, 220), font=f2)
    return np.asarray(img)


@torch.no_grad()
def episode(pol, seed, title, env_kwargs=None, max_frames=600):
    env = make_env(render_mode="rgb_array", **(env_kwargs or {}))
    o, _ = env.reset(seed=seed)
    frames, ret, t = [], 0.0, 0
    while True:
        o, r, term, trunc, _ = env.step(pol(o))
        ret += r; t += 1
        if t <= max_frames:
            frames.append(label(env.render(), title, f"step {t:4d}   return {ret:7.1f}"))
        if term or trunc:
            break
    outcome = "LANDED" if term and is_success(env) else ("CRASHED" if term else "TIMED OUT (hovering)")
    end = label(env.render(), title, f"{outcome}   final return {ret:.1f}")
    frames += [end] * 40  # hold the last frame
    env.close()
    return frames


def write(frames, path, fps=50):
    h, w, _ = frames[0].shape
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                          "-pix_fmt", "yuv420p", "-crf", "23", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dqn", default="results/runs/dqn_full_shaped_s102", help="a 500k-step DQN run")
    ap.add_argument("--ppo", default="results/runs/ppo_full_shaped_s102", help="a 500k-step PPO run")
    ap.add_argument("--ppo1m", default="results/tuning/ppo_full_shaped_s0", help="the 1M-step PPO validation run")
    ap.add_argument("--out", default="videos")
    ap.add_argument("--seed", type=int, default=7, help="environment seed for the demo episodes")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s = a.seed
    segments = [  # (file name, run, checkpoint, title, env conditions, episode seed)
        ("1_dqn_50k", a.dqn, "ckpt_50000.pt", "Double DQN after 50k steps", None, s),
        ("2_dqn_200k", a.dqn, "ckpt_200000.pt", "Double DQN after 200k steps", None, s),
        ("3_dqn_500k", a.dqn, "final.pt", "Double DQN after 500k steps (final)", None, s),
        ("4_ppo_500k", a.ppo, "final.pt", "PPO after 500k steps (final)", None, s),
        ("5_ppo_1m", a.ppo1m, "final.pt", "PPO after 1M steps (validation run)", None, s),
        ("6_dqn_wind15", a.dqn, "final.pt", "Double DQN, unseen wind 15", ROBUSTNESS_CONDITIONS["wind_15"], s + 1),
        ("7_dqn_gravity", a.dqn, "final.pt", "Double DQN, unseen gravity -11.9", ROBUSTNESS_CONDITIONS["gravity_-11.9"], s + 1),
    ]
    clips = []
    for fname, run, ck, title, kw, ep_seed in segments:
        fr = episode(policy_from(run, ck), ep_seed, title, kw)
        write(fr, os.path.join(a.out, f"{fname}.mp4"))
        clips += fr
        print(fname, len(fr), "frames", flush=True)
    write(clips, os.path.join(a.out, "demo_full.mp4"))
    print("demo_full.mp4:", len(clips) / 50, "seconds")


if __name__ == "__main__":
    main()
