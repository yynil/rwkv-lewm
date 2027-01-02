"""Ablate individual lines of the pinned RGB controller. No model archive required."""

from types import ModuleType
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import cv2
import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np
import expert

FROZEN = "bcd26b8e1e4eeac8153112f1126ba5d84cd0252762bb8310f27e404937178285"
assert (
    __debug__
    and hashlib.sha256(Path(expert.__file__).read_bytes()).hexdigest() == FROZEN
)
cv2.setNumThreads(1)
v = Path(expert.__file__).read_text()
variants = {"base": expert, "shift": expert}
for tag, old, new in [
    (
        "ranking",
        "score = quality / max(e, 0.1)",
        "score = ((d * NORMAL.conj()).real / NORM) / max(e, 0.1)",
    ),
    ("depth", "0.86 * quality[k] * NORM[k]", "0.86 * (d*NORMAL[k].conjugate()).real"),
    ("no_torque", "+ LEVER * theta", "+ 0.0 * theta"),
    (
        "no_lag",
        "(self.issued - self.last_p) * 0.35",
        "(self.issued - self.last_p) * 0.0",
    ),
    ("no_cap", "advance = min(advance, 3.9)", "advance = advance"),
    ("no_release", "if self.stale > 13:", "if self.stale > 1000:"),
]:
    assert v.count(old) == 1
    obj = ModuleType(tag)
    exec(compile(v.replace(old, new), tag, "exec"), obj.__dict__)
    variants[tag] = obj


def variant_one(block):
    first, k = block
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
    assert env.spec.max_episode_steps == 300
    res = []
    for seed in range(first + 10 * k, first + 10 * k + 10):
        for name, mod in variants.items():
            policy = mod.Rules()
            frame, _ = env.reset(seed=seed)
            scores = []
            for j in range(300):
                if name == "shift":
                    frame = cv2.copyMakeBorder(
                        frame[:, :-1], 0, 0, 1, 0, cv2.BORDER_REPLICATE
                    )
                out = policy.act(frame)
                assert env.action_space.contains(out)
                frame, _, hit, tr, info = env.step(out)
                scores.append(float(info["coverage"]))
                assert hit == (scores[-1] > 0.95)
                if hit or tr:
                    break
            ix = next((j + 1 for j, z in enumerate(scores) if z >= 0.9), None)
            res.append(
                dict(
                    panel=first,
                    scene=seed,
                    name=name,
                    n=len(scores),
                    success=bool(hit),
                    first90=ix,
                    peak=max(scores),
                    slip=bool(ix and min(scores[ix - 1 :]) < 0.9),
                )
            )
    env.close()
    return res


if __name__ == "__main__":
    t = time.monotonic()
    jobs = [(first, k) for first in (1000, 73000) for k in range(10)]
    res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, x in enumerate(ex.map(variant_one, jobs)):
            res += x
            if i % 4 == 0:
                print(i + 1, round(time.monotonic() - t, 2), flush=True)
    assert len(res) == 1600
    with Path("variants.json").open("x") as out:
        json.dump(res, out, allow_nan=False)
    for tag in variants:
        for first in (1000, 73000):
            subset = [r for r in res if r["name"] == tag and r["panel"] == first]
            print(
                tag,
                first,
                len(subset),
                sum(r["success"] for r in subset),
                np.mean([r["n"] for r in subset]),
                sum(r["first90"] is not None for r in subset),
                sum(r["slip"] for r in subset),
            )
    print("Done", round(time.monotonic() - t, 2))
