"""For each first nonterminal 90% visit, switch once to the frozen visual controller.
Do not condition on eventual success, regression, reward, or the remaining time.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from forks import expert, gym, replay, rgb, state_row
from reward import Scale, potential


def run(job):
    inp, out, ref = job
    if out.exists():
        assert len(json.loads(out.read_text())) == 32
        return 32
    z = dict(np.load(inp, allow_pickle=False))
    assert len(z["hit"]) == 32 and str(z["trajectory_sha"]) == ref
    scale = Scale(**json.loads(str(z["scale"])))
    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    results = []
    try:
        off = 0
        for i, ln in enumerate(z["lengths"]):
            n = int(ln)
            s = z["state"][off + i : off + i + n + 1]
            a = z["action"][off : off + n]
            off += n
            enters = np.flatnonzero(s[:-1, 8] >= 0.90)
            if not len(enters):
                results.append(None)
                continue
            t = int(enters[0])
            b = t // 8
            step = b * 8
            h = min(300, step + 8)
            assert s[t, 8] <= 0.95
            win = bool(z["hit"][i])
            ot = n if win else 301
            co = float(z["advantage"][b, i] if "advantage" in z else z["win_weight"][i])
            val = float(z["reward"][b, i])
            replay(env, z["seeds"][i], a[:t], s[t])
            ctl = expert.Rules()
            series = [s[t]]
            modes = []
            err = None
            for k in range(t, 300):
                cmd = ctl.act(rgb(env))
                if k == t:
                    err = ctl.trace.get("e")
                _, _, hit, tr, info = env.step(cmd)
                modes.append(ctl.state)
                series.append(state_row(env, info, info["coverage"]))
                if hit or tr:
                    break
            nt = k + 1 if hit else 301
            post = np.array(series)
            edge = post[min(h, nt) - t, 8]
            assert bool(hit) == bool(post[-1, 8] > 0.95) and (nt <= 300 or k == 299)
            q = potential(np.concatenate((s[:t], post[: h + 1 - t])), scale)
            rnew = float((1 if nt <= h else (0 if h == 300 else q[-1].sum())) - q[step].sum())
            c = float(s[min(h, n), 8])
            peak = float(s[t : min(h, n) + 1, 8].max())
            results.append(
                {
                    "i": i,
                    "t": t,
                    "remain": h - t,
                    "seed": int(z["seeds"][i]),
                    "batch": inp.stem,
                    "before": float(s[step, 8]),
                    "arr": float(s[t, 8]),
                    "e": err,
                    "first": modes[0],
                    "h": h,
                    "ot": ot,
                    "nt": nt,
                    "r": val,
                    "coef": co,
                    "peak": peak,
                    "c": c,
                    "edge": float(edge),
                    "rn": rnew,
                }
            )
        assert off == len(z["action"])
    finally:
        env.close()
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(results, allow_nan=False))
    tmp.replace(out)
    return 32


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+", type=Path)
    p.add_argument("--scratch", type=Path, default="scratch")
    p.add_argument("--out", type=Path, default="landing")
    p.add_argument("-j", type=int, default=7)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    jobs = []
    for dataset in args.datasets:
        for r in json.loads(dataset.read_text()):
            name = f"{r['arm']}_{r['run']}_{r['j']:03d}"
            inp = args.scratch / (name + ".npz")
            with np.load(inp, allow_pickle=False) as z:
                ref = str(z["trajectory_sha"])
                assert int(z["round"]) == r["j"]
            jobs.append((inp, args.out / (name + ".json"), ref))
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.j) as ex:
        for k, count in enumerate(ex.map(run, jobs), 1):
            if k == 1 or k % 40 == 0 or k == len(jobs):
                print(k, count * k, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
