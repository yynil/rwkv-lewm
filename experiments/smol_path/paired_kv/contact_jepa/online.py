"""Re-evaluate six real commands on each push from the recent RGB history."""

import argparse
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import gymnasium as gym
import expert
from bank import PAST, FUTURE, LENGTH, anchor, contact, atomic_json, sha
from closed import PIN, PANELS, reduce
from controller import ContactPolicy, effects
from fit import ContactWorld

DEPTHS = np.array([1.8, 3.9, 7.0, 12.0, 18.0, 26.0])


def clip(v):
    return np.clip(v.real, 0, 512) + 1j * np.clip(v.imag, 0, 512)


def prepare(histories, sites):
    # Coordinates, observed past commands and the site to approach. No target.
    c, u, p, issued = np.asarray(histories).transpose(2, 0, 1)
    now = p[:, -1]
    body = u[:, -1]
    rel = (now - c[:, -1]) / body
    site, n, g = contact(rel)
    frame = body * n
    base = anchor(site, n, g)
    dp = (p - now[:, None]) * frame[:, None].conj()
    dc = (c - c[:, -1:]) * frame[:, None].conj()
    da = np.angle(u * body[:, None].conj()) * LENGTH
    x = np.concatenate(
        [
            np.broadcast_to(base[:, None], (len(now), PAST + 1, 6)),
            np.stack([dp.real, dp.imag, dc.real, dc.imag, da], axis=-1) / 30,
        ],
        axis=-1,
    )
    target = clip(
        c[:, -1:]
        + body[:, None]
        * (expert.CONTACT[sites, None] + expert.NORMAL[sites, None] * DEPTHS)
    )
    first = clip(
        now[:, None]
        + 2.7 * (target - now[:, None])
        - 0.35 * (issued[:, -2:-1] - p[:, -2:-1])
    )
    plans = np.empty((*first.shape, PAST + FUTURE), complex)
    plans[:, :, :PAST] = issued[:, None, :PAST]
    plans[:, :, PAST] = first
    plans[:, :, PAST + 1 :] = target[:, :, None]
    move = (plans - now[:, None, None]) * frame[:, None, None].conj() / 40
    actions = np.stack([move.real, move.imag], axis=-1)
    return (
        np.repeat(x, len(DEPTHS), axis=0),
        actions.reshape(-1, PAST + FUTURE, 2),
        first,
        frame,
    )


@torch.no_grad()
def choose(world, queries, h):
    histories, sites, d, theta = zip(*queries)
    x, a, commands, frame = prepare(histories, np.asarray(sites))
    raw = world(
        torch.as_tensor(x, dtype=torch.float32, device="cuda"),
        torch.as_tensor(a, dtype=torch.float32, device="cuda"),
    )[0]
    pred = raw.view(len(sites), len(DEPTHS), FUTURE, 3).cpu().numpy()
    # The desired translation and rotation enter here, after the forward pass.
    shift = np.array(d) * frame.conj()
    target = np.stack([shift.real, shift.imag, np.array(theta) * LENGTH], axis=-1)
    cost = np.square(pred[:, :, :h] - target[:, None, None]).sum(-1).mean(-1)
    assert np.isfinite(cost).all()
    idx = cost.argmin(1)
    ix = np.arange(len(idx))
    return commands[ix, idx], idx


class Run:
    def __init__(self, seed, table):
        self.env = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
        assert self.env.spec.max_episode_steps == 300
        self.rgb, _ = self.env.reset(seed=seed)
        self.policy = ContactPolicy(table)
        self.past = []
        self.cover = []

    def observe(self):
        self.cmd = self.policy.act(self.rgb)
        r = self.policy.trace
        if not r:
            return None
        if not self.past:
            self.past = [(r["c"], r["u"], r["a"], r["a"])] * PAST
        self.past = self.past[-PAST:] + [(r["c"], r["u"], r["a"], 0j)]
        if r["state"] == "push":
            return self.past, r["k"], r["d"] * r["u"], r["theta"]

    def act(self, choice=None):
        if choice is not None:
            self.cmd = np.asarray([choice.real, choice.imag], np.float32)
            self.policy.issued = choice
        if self.past:
            self.past[-1] = (*self.past[-1][:3], complex(*self.cmd))
        assert self.env.action_space.contains(self.cmd)
        self.rgb, _, done, cut, info = self.env.step(self.cmd)
        self.cover.append(float(info["coverage"]))
        assert done == (self.cover[-1] > 0.95) == info["is_success"]
        if done or cut:
            self.env.close()
            i90 = next((i for i, v in enumerate(self.cover) if v >= 0.9), None)
            return [
                int(done),
                len(self.cover),
                max(self.cover),
                int(i90 is not None),
                int(i90 is not None and min(self.cover[i90:]) < 0.9),
            ]


def run(world, table, root, panel, h, factory=Run, bounds=None):
    first, n = PANELS[panel] if bounds is None else bounds
    stats = []
    bins = np.zeros(len(DEPTHS), int)
    start = time.monotonic()
    # Limit live Pymunk instances and preserve the reset order.
    for base in range(first, first + n, 100):
        envs = [factory(s, table) for s in range(base, base + 100)]
        pending = dict(enumerate(envs))
        rows = {}
        while pending:
            batch = {}
            for i, env in pending.items():
                request = env.observe()
                if request is not None:
                    batch[i] = request
            choices = {}
            if batch:
                best, k = choose(world, list(batch.values()), h)
                choices = dict(zip(batch, best, strict=True))
                bins += np.bincount(k, minlength=len(DEPTHS))
            for i, env in list(pending.items()):
                result = env.act(choices.get(i))
                if result is not None:
                    rows[i] = result
                    del pending[i]
        stats.extend([rows[i]] for i in range(len(envs)))
        print(panel, h, len(stats), round(time.monotonic() - start, 1), flush=True)
    rec = reduce(np.array(stats), ["online"])["online"]
    for k in ("learned_only", "other_only"):
        rec.pop(k)
    rec["depth_histogram"] = bins.tolist()
    rec["horizons"] = h
    atomic_json(root / f"online{h}-{panel}.json", rec)
    print(rec, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    p.add_argument("--h", type=int, default=4, choices=[1, 4])
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    assert sha(expert.__file__) == PIN
    ck = torch.load(
        args.root / "last.pt", map_location="cpu", mmap=True, weights_only=True
    )
    world = ContactWorld()
    world.load_state_dict(ck["model"], strict=True)
    world.cuda().eval()
    table = effects(np.load(args.root / "responses.npy"))
    for panel in args.panels:
        run(world, table, args.root, panel, args.h)
