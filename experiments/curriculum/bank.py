"""Separate, disjoint simulator banks, based on length/long_paths.py."""
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from simulation import PushT
from pair import atomic, writejson
from windows import digest

ROOT = Path(__file__).resolve().parent
BANK = ROOT / "runs/bank"
STRIDE = 5
CONFIG = {"train": (1536, 256, 7400000), "test": (111, 512, 8700000)}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tasks(d, split):
    count, length, seed = CONFIG[split]
    ids = d.episodes["train" if split == "train" else "val"]
    families = np.unique(d.family[ids])
    assert len(families) == (148 if split == "train" else 37)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(families)
    result = []
    for fam in families:
        n = count // len(families) + int(fam in shuffled[:count % len(families)])
        for k, i in enumerate(rng.choice(ids[d.family[ids] == fam], n, replace=False)):
            j = len(result)
            result.append(dict(family=int(fam), episode=int(i), start=int(d.starts[i]),
                               seed=seed+512*j, file=f"{j:04}.npz", steps=length, rep=k))
    assert len(result) == count
    return result


def simulate(d, case, attempt, render=True):
    steps = case["steps"]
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
        for t in range(steps * STRIDE):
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
        actions = np.array(actions).reshape(steps, 10)
        contacts = np.array(contacts).reshape(steps, STRIDE).sum(1)
        movement = np.linalg.norm(np.diff(path[:, 2:4], axis=0), axis=1)
        # Avoid a trivial all-static object, without selecting on model performance.
        if movement.sum() < 80 or not contacts.any() or movement.reshape(-1, 64).sum(1).min() < 10:
            return None
        assert path.shape == (steps + 1, 7) and actions.shape == (steps, 10)
        return dict(phys=path, actions=actions, contacts=contacts, pixels=np.asarray(images))
    finally:
        e.close()


def build(job):
    target, case, start = job
    file = target / case["file"]
    if not file.exists():
        if shutil.disk_usage(target).free < 45 * 1024**3:
            raise OSError("Reserved free space for current experiments")
        d = SimpleNamespace(phys={case["start"]:start})
        for attempt in range(512):
            trial = simulate(d, case, attempt, False)
            if trial is not None:
                break
        else:
            raise RuntimeError(case)
        path = simulate(d, case, attempt, True)
        assert path is not None
        assert all(np.array_equal(path[k], trial[k]) for k in ("phys","actions","contacts"))
        atomic(file, lambda f: np.savez_compressed(f, attempt=attempt, seed=case["seed"], **path))
    with np.load(file) as p:
        pixels = p["pixels"]
        assert int(p["seed"]) == case["seed"]
        assert pixels.shape == (case["steps"]+1,224,224,3) and pixels.dtype==np.uint8
        movement = np.linalg.norm(np.diff(p["phys"][:,2:4],axis=0),axis=1)
        assert movement.reshape(-1,64).sum(1).min()>=10 and p["contacts"].any()
        return dict(**case, sha=sha(file), attempt=int(p["attempt"]), action_hash=digest(p["actions"]),
                    travel=float(movement.sum()),contacts=int((p["contacts"]>0).sum()))


def generate():
    from push_data import Push
    assert os.getenv("CUDA_VISIBLE_DEVICES") == "" and __debug__
    BANK.mkdir(exist_ok=True,parents=True)
    if (BANK/"complete.json").exists(): return
    d = Push()
    torch = sys.modules["torch"]
    torch.set_num_threads(1)
    jobs = {k:tasks(d,k) for k in CONFIG}
    assert not set(r["family"] for r in jobs["train"]) & set(r["family"] for r in jobs["test"])
    spec = dict(data=d.info, jobs=jobs, code=sha(Path(__file__)), stride=STRIDE,
                simulator=sha(Path(sys.modules[PushT.__module__].__file__)))
    receipt = BANK/"spec.json"
    if receipt.is_file():
        assert json.loads(receipt.read_text()) == spec
    else:
        writejson(receipt,spec)
    import multiprocessing as mp
    # Fork only after isolating CUDA and constraining math libraries to one thread.
    with ProcessPoolExecutor(3,mp_context=mp.get_context("fork")) as pool:
        hashes = set()
        for k,rows in jobs.items():
            target = BANK/k
            target.mkdir(exist_ok=True)
            done = []
            for row in pool.map(build, ((target,r,d.phys[r["start"]]) for r in rows)):
                assert row["action_hash"] not in hashes
                hashes.add(row["action_hash"])
                done.append(row)
                if len(done)%10 == 0 or len(done) in (1,len(rows)):
                    progress=dict(split=k,count=len(done),total=len(rows),time=time.time())
                    writejson(BANK/"progress.json",progress)
                    print(progress,flush=True)
            writejson(target/"manifest.json",done)
    writejson(BANK/"complete.json",dict(spec=sha(receipt),**{k:sha(BANK/k/"manifest.json") for k in jobs}))


if __name__=="__main__":
    with (ROOT/"logs/generator.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        generate()
