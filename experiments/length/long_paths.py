"""Unbroken PushT simulation. One reset per candidate; never continue through termination."""

from pathlib import Path
import json
import hashlib
import numpy as np
from simulation import PushT
import sys
from pair import atomic, writejson
from windows import digest

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "runs/paths"
STEPS = 256
STRIDE = 5
SEED = 42873


def cases(d):
    # 3 independent seeds per held-out initial-state family. No validation success filtering.
    ids = d.episodes["val"]
    groups = np.unique(d.family[ids])
    assert len(groups) == 37 and not np.intersect1d(d.family[d.episodes["train"]], groups).size
    result = []
    for g in groups:
        pool = ids[d.family[ids] == g]
        for rep, ep in enumerate(
            np.random.default_rng(SEED + int(g)).choice(pool, 3, replace=False)
        ):
            result.append(
                dict(
                    family=int(g),
                    rep=rep,
                    episode=int(ep),
                    start=int(d.starts[ep]),
                    seed=SEED + 10000 * int(g) + 100 * rep,
                )
            )
    return result


def simulate(d, case, attempt, render=True):
    seed = case["seed"] + attempt
    rng = np.random.default_rng(seed)
    start = d.phys[case["start"]].copy()
    # Static marker and simulator termination test; the controller never sees the goal.
    goal = np.array([256.0, 380.0, 256.0, 256.0, np.pi / 4, 0.0, 0.0])
    e = PushT(with_target=True)
    try:
        e.reset(seed=seed, options=dict(variation=[], state=start, goal_state=goal))
        q = e._get_obs()
        path = [q.copy()]
        images = [e.render().copy()] if render else []
        actions = []
        contacts = []
        noise = np.zeros(2)
        timer = 0
        for t in range(STEPS * STRIDE):
            # A stochastic exploration policy. Alternate repositioning and pushing toward
            # the interior; change direction and travel distance independently of models.
            if timer == 0:
                block = q[2:4]
                theta = rng.uniform(-np.pi, np.pi)
                v = 1.3 * (256 - block) + 165 * np.array([np.cos(theta), np.sin(theta)])
                v = v / max(np.linalg.norm(v), 1.0e-6)
                start_at = np.clip(block - v * rng.uniform(98, 150), 28, 484)
                end_at = np.clip(block + v * rng.uniform(65, 150), 28, 484)
                duration = int(rng.integers(14, 26))
                timer = duration + int(rng.integers(21, 29))
                speed = rng.uniform(17, 32)
            target = start_at if timer > duration else end_at
            if timer > duration:
                rel = q[:2] - q[2:4]
                radius = np.linalg.norm(rel)
                rotation = np.arctan2(rel[1], rel[0])
                bearing = np.arctan2(-v[1], -v[0])
                turn = (bearing - rotation + np.pi) % (2 * np.pi) - np.pi
                if abs(turn) > 0.45:
                    rotation += np.clip(turn, -0.35, 0.35) if radius > 112 else 0
                    target = np.clip(
                        q[2:4] + 135 * np.array([np.cos(rotation), np.sin(rotation)]), 25, 487
                    )
            delta = target - q[:2]
            noise = 0.64 * noise + rng.normal(0, 2.8, 2)
            control = (delta * min(1, speed / max(np.linalg.norm(delta), 1.0e-6)) + noise) / 100
            control = np.clip(control, -1, 1).astype(np.float32)
            obs, _, hit, truncated, info = e.step(control)
            q = obs["state"]
            if hit or truncated or not np.isfinite(q).all() or np.any((q[:4] < 0) | (q[:4] > 512)):
                return None
            actions.append(control)
            contacts.append(info["n_contacts"])
            timer -= 1
            if (t + 1) % STRIDE == 0:
                path.append(q.copy())
                if render:
                    images.append(e.render().copy())
        path = np.array(path)
        actions = np.array(actions).reshape(STEPS, 10)
        contacts = np.array(contacts).reshape(STEPS, STRIDE).sum(1)
        movement = np.linalg.norm(np.diff(path[:, 2:4], axis=0), axis=1)
        # Avoid a trivial all-static object, without selecting on model performance.
        if movement.sum() < 80 or not contacts.any() or movement.reshape(4, 64).sum(1).min() < 10:
            return None
        assert path.shape == (257, 7) and actions.shape == (256, 10)
        return dict(phys=path, actions=actions, contacts=contacts, pixels=np.asarray(images))
    finally:
        e.close()


def generate(d, root=DATA, limit=None):
    root.mkdir(exist_ok=True, parents=True)
    tasks = cases(d)[:limit]
    spec = dict(
        data=d.info,
        steps=STEPS,
        stride=STRIDE,
        tasks=tasks,
        simulator=hashlib.sha256(
            Path(sys.modules[PushT.__module__].__file__).read_bytes()
        ).hexdigest(),
        policy=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    if (root / "spec.json").exists():
        assert json.loads((root / "spec.json").read_text()) == spec
    else:
        writejson(root / "spec.json", spec)
    result = []
    for i, task in enumerate(tasks):
        file = root / f"{i:03}.npz"
        if not file.exists():
            for attempt in range(100):
                trial = simulate(d, task, attempt, False)
                if trial is not None:
                    break
            else:
                raise RuntimeError(task)
            path = simulate(d, task, attempt, True)
            assert all(np.array_equal(path[k], trial[k]) for k in ("phys", "actions", "contacts"))
            assert path["pixels"].shape == (257, 224, 224, 3)
            atomic(file, lambda f: np.savez_compressed(f, attempt=attempt, **path))
        with np.load(file) as p:
            meta = dict(
                **task,
                attempt=int(p["attempt"]),
                file=file.name,
                sha=hashlib.sha256(file.read_bytes()).hexdigest(),
                action_hash=digest(p["actions"]),
                contacts=int((p["contacts"] > 0).sum()),
                travel=float(np.linalg.norm(np.diff(p["phys"][:, 2:4], axis=0), axis=1).sum()),
            )
        result.append(meta)
        if i % 10 == 0:
            print("generated", i + 1, len(tasks), meta, flush=True)
    writejson(root / "manifest.json", result)
    return result


if __name__ == "__main__":
    from push_data import Push
    import os

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    generate(Push())
