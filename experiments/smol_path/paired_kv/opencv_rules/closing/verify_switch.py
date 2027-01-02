"""Second pass. Run a single RGB episode up to and through a visual handover.
As a separate control, hold the current measured XY at an oracle crossing.
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
import expert
from replay import data, rgb_err, check_prefix


def play(block):
    seed, first, k = block
    logged = json.loads(Path("fork400.json").read_bytes())
    records = {(r["seed"], r["row"]["seed"]): r for r in logged}
    e = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
    p = gym.make("gym_pusht/PushT-v0", obs_type="state")
    out = []
    for row, s, a, imgs in data(*block):
        scene = row["seed"]
        r = records[seed, scene]
        frame, info = e.reset(seed=scene)
        ctl = None
        trigger = None
        for t in range(300):
            if ctl is None:
                assert np.array_equal(imgs[t], frame)
                if t % 8 == 0 and rgb_err(frame) < 9:
                    ctl = expert.Rules()
                    trigger = t
            cmd = ctl.act(frame) if ctl is not None else a[t]
            frame, _, hit, tt, info = e.step(cmd)
            if hit or tt:
                break
        if trigger is not None:
            assert (
                r["visual"]["start"] == trigger
                and r["visual"]["hit"] == hit
                and r["visual"]["steps"] == t + 1 - trigger
            )
            assert abs(r["visual"]["final"] - info["coverage"]) < 1e-9
        else:
            assert (
                r["visual"] is None and row["success"] == hit and row["steps"] == t + 1
            )
        x = dict(seed=seed, scene=scene, trigger=trigger, result=bool(hit))
        if r["oracle"]:
            j = row["first90"]
            check_prefix(p, scene, a, s, imgs, j, False)
            target = s[j, 3:5].clip(0, 512).astype("float32")
            for i in range(8):
                _, _, stop, tr, inf = p.step(target)
                if stop or tr:
                    break
            x["hold8"] = bool(stop)
        out.append(x)
    e.close()
    p.close()
    return out


if __name__ == "__main__":
    jobs = [(a, b, k) for a in (1000, 2000) for b in (1000, 73000) for k in range(10)]
    res = []
    with ProcessPoolExecutor(max_workers=7) as ex:
        for i, x in enumerate(ex.map(play, jobs)):
            res += x
            if i % 10 == 0:
                print(i, len(res), flush=True)
    assert len(res) == 400
    with Path("verify_switch.json").open("x") as out:
        json.dump(res, out, allow_nan=False)
    print(
        "episodes",
        len(res),
        "wins",
        sum(x["result"] for x in res),
        "switches",
        sum(x["trigger"] is not None for x in res),
        "hold wins",
        sum(x.get("hold8", False) for x in res),
    )
