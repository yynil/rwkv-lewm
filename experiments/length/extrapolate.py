"""One shared evaluation device and trajectory bank across all train lengths and architectures."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import frozen as f
from hybrid_models import ARMS, RUN as WHOLE
from long_paths import DATA, STEPS
from pair import atomic, writejson
from validation import calibration
from windows import digest

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
POINTS = (1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def tensor(x, dev):
    return torch.as_tensor(x, dtype=torch.float32, device=dev)


def sha(p):
    with p.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def step(m, x, u, s):
    y, s = m.dynamics(x[:, None], s, cond=m.action_encoder(u[:, None]))
    return m.pred_proj(y)[:, 0], s, y[:, 0]


def autoregressive(m, initial, controls, state=None):
    # No reference to future images, latents, labels, or any teacher-forced state.
    seq = []
    x = initial
    for u in controls.unbind(1):
        x, state, _ = step(m, x, u, state)
        seq.append(x)
    return torch.stack(seq, 1)


def teacher(m, z, controls, wrong=None):
    state = None
    one, contexts, shuffled, reset = [], [], [], []
    levels = {}
    for j in range(controls.size(1)):
        if wrong is not None:
            reset.append(step(m, z[:, j], controls[:, j], None)[2])
            shuffled.append(step(m, z[:, j], wrong[:, j], state)[0])
        out, state, y = step(m, z[:, j], controls[:, j], state)
        one.append(out)
        contexts.append(y)
        for kind, name in [("R", "matrix_rms"), ("K", "kv_rms")]:
            parts = [
                layer[:1] if kind == "R" else layer
                for layer in state
                if (len(layer) == 3) == (kind == "R")
            ]
            if parts:
                values = [x.float().square().flatten(1).mean(1) for layer in parts for x in layer]
                levels.setdefault(name, []).append(torch.stack(values).mean(0).sqrt())
    result = dict(observed=torch.stack(one, 1), context=torch.stack(contexts, 1))
    if shuffled:
        result["reset"] = torch.stack(reset, 1)
        result["wrong_obs"] = torch.stack(shuffled, 1)
    result.update({k: torch.stack(v, 1) for k, v in levels.items()})
    return result


def train_readers(m, d, dev, tiny):
    tr, ii = calibration(d)
    if tiny:
        tr, ii = tr[:16], ii[:64]
    _, z = f.encode(m, d.frames, ii, dev, lambda **k: None)
    one = f.ridge(z, f.physical(d, ii))
    memories = []
    for j in range(0, len(tr), 128):
        ix = tr[j : j + 128]
        x = tensor(z.reshape(-1, 4, 192)[j : j + 128], dev)
        u = tensor(d.action[ix[:, None] + np.arange(15)].reshape(-1, 3, 10), dev)
        y = m.dynamics(x[:, :3], cond=m.action_encoder(u))[0][:, -1]
        memories.append(torch.cat((x[:, 3], y), 1).cpu().numpy())
    # Ground truth through t only. No future actions in the current-state readout.
    frames = np.concatenate(memories)
    targets = f.physical(d, tr + 15)
    current = (f.ridge(frames, targets), f.ridge(frames[:, :192], targets))
    return one, current, digest(tr)


def measure(m, z, u, phys, reader, current, points=POINTS):
    # The bank is family-major with three trajectories per family.
    wrong = u.roll(len(u) // 2, 0)
    result = teacher(m, z[:, :-1], u, wrong)
    result["free"] = autoregressive(m, z[:, 0], u)
    result["wrong_free"] = autoregressive(m, z[:, 0], wrong)
    result["persist_obs"] = z[:, :-1]
    result["persist_free"] = z[:, :1].expand_as(z[:, 1:])
    result["real_z"] = z[:, 1:]
    y = result.pop("context")
    metrics = {}

    def add(mode, values):
        for key, x in values.items():
            metrics[mode + "__" + key] = np.asarray(x, dtype=np.float64)

    for k in ("matrix_rms", "kv_rms"):
        if k in result:
            add("observed", {k: result.pop(k).cpu().numpy()})
    target = phys[:, 1:]
    combined, single = current
    for name, context in (("tracking", y), ("tracking_reset", result.pop("reset"))):
        features = torch.cat([z[:, 1:], context], 2).cpu().numpy()
        add(name, f.errors(combined(features), target))
    add("tracking_image", f.errors(single(z[:, 1:].cpu().numpy()), target))
    add("static_obs", f.errors(phys[:, :-1], target))
    add("static_free", f.errors(phys[:, :1], target))
    for key, x in result.items():
        add(
            key,
            dict(
                **f.errors(reader(x.cpu().numpy()), target),
                mse=(x - z[:, 1:]).square().mean(2).cpu().numpy(),
            ),
        )
    # All histories now end at the EXACT SAME physical transition. Use single-token
    # evaluation throughout, so changing context length cannot change kernel batching.
    same = []
    for length in points:
        if length == u.size(1):
            last = result["observed"][:, -1]
        else:
            state = None
            for t in range(u.size(1) - length, u.size(1)):
                last, state, _ = step(m, z[:, t], u[:, t], state)
        same.append(last)
    last = torch.stack(same, 1)
    add(
        "same_end",
        dict(
            **f.errors(reader(last.cpu().numpy()), target[:, -1:]),
            mse=(last - z[:, -1:]).square().mean(2).cpu().numpy(),
        ),
    )
    # Remove observations for the final 16 steps, continuing with predicted Z only.
    if u.size(1) > 16:
        state = None
        for j in range(u.size(1) - 16):
            _, state, _ = step(m, z[:, j], u[:, j], state)
        for name, s in (("blind", state), ("blind_reset", None)):
            pred = autoregressive(m, z[:, -17], u[:, -16:], s)
            add(name, f.errors(reader(pred.cpu().numpy()), target[:, -16:]))
    assert all(np.isfinite(v).all() for v in metrics.values()), "non-finite extrapolation"
    return metrics


def bank(d, manifest, root):
    family = np.array([row["family"] for row in manifest])
    assert np.all(family != np.roll(family, len(family) // 2))
    actions, states = [], []
    for row in manifest:
        file = root / row["file"]
        assert sha(file) == row["sha"]
        with np.load(file) as p:
            assert digest(p["actions"]) == row["action_hash"]
            actions.append(p["actions"])
            states.append(p["phys"])
    u = np.stack(actions).astype(np.float32).reshape(-1, STEPS * 5, 2)
    mu, sd = [np.array(d.info["action_" + k], np.float32) for k in ["mean", "std"]]
    phys = f.physical(SimpleNamespace(phys=np.stack(states)), slice(None))
    return family, ((u - mu) / sd).reshape(len(u), STEPS, 10), phys


def encode_bank(m, dev, manifest, root):
    all_z = []
    for row in manifest:
        with np.load(root / row["file"]) as data:
            images = data["pixels"]
        z = torch.cat([f.image(m, images[j : j + 128], dev)[1] for j in range(0, len(images), 128)])
        all_z.append(z)
    return torch.stack(all_z)


@torch.no_grad()
def evaluate(d, cap, arm, weights):
    dev = "cuda"
    torch.use_deterministic_algorithms(True)
    out = RUN / "evaluation"
    out.mkdir(exist_ok=True)
    manifest = read(DATA / "manifest.json")
    assert len(manifest) == 111
    tag = f"{cap}-{arm}"
    dest = out / f"{tag}.npz"
    meta = out / f"{tag}.json"
    spec = dict(
        weights=sha(weights),
        paths=sha(DATA / "manifest.json"),
        cap=cap,
        arm=arm,
        code=sha(Path(__file__)),
        probe=sha(Path(f.__file__)),
    )
    if meta.is_file():
        row = read(meta)
        assert row["spec"] == spec and row["hash"] == sha(dest)
        return
    writejson(out / "progress.json", dict(stage="evaluating", model=tag))
    family, actions, phys = bank(d, manifest, DATA)
    m = f.load_model(weights, arm, dev)
    before = f.fingerprint(m)
    reader, current, tr = train_readers(m, d, dev, False)
    z = encode_bank(m, dev, manifest, DATA)
    assert z.shape == (111, 257, 192)
    metrics = measure(m, z, tensor(actions, dev), phys, reader, current)
    assert f.fingerprint(m) == before
    atomic(dest, lambda file: np.savez(file, family=family, **metrics))
    writejson(meta, dict(spec=spec, hash=sha(dest), probe_train=tr, n=111, steps=256))
    print("scored", tag, flush=True)


def main():
    from pairing import verify
    from push_data import Push

    d = Push()
    writejson(RUN / "pairing.json", verify(WHOLE, RUN))
    for cap, path in (("whole", WHOLE), ("8", RUN / "cap8"), ("16", RUN / "cap16")):
        cfg = read(path / "config.json")
        assert (
            cfg["data"] == d.info
            and cfg["arms"] == list(ARMS)
            and cfg["history"] == ("whole episode" if cap == "whole" else int(cap))
        )
        for arm in ARMS:
            evaluate(d, cap, arm, path / f"cal-10-{arm}.pt")
    writejson(RUN / "evaluation/progress.json", dict(stage="scored", models=9))
