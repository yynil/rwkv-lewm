"""Intervene only on the remaining-time input to four frozen round-48 critics."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from replay_update import SimulatorActor, front, q, reconstruct, rl, rl_state, st, tr


@torch.no_grad()
def run(root):
    torch.cuda.set_per_process_memory_fraction(0.135)
    tr.torch = torch
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    q.check()
    st.seed_current(1000)
    world = q.World()
    actor = SimulatorActor(world, front.Front())
    reference = "D-2000"
    path = root / "parents" / reference / "round-00049.npz"
    z = dict(np.load(root / "events" / f"{reference}_49.npz"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == str(z["trajectory_sha"])
    batch = reconstruct(actor, dict(np.load(path)))
    args = [batch[k] for k in ("v", "w", "p")]
    budget = rl.remaining_budget(batch["count"])
    keep = z["count"] > 0
    t, i = np.where(keep)
    bases = np.r_[0, np.cumsum(z["lengths"] + 1)[:-1]]
    near = z["state"][bases[i] + 8 * t, 8] >= 0.9
    table = []
    for name in ("D-1000", "Drep-1000", "D-2000", "Drep-2000"):
        state = torch.load(
            root / "parents" / name / "step-00048.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        assert state["step"] == 48 and state["fingerprint"] == rl_state.fingerprint(
            state, tr.digest
        )
        value = rl.Value(clock=True).cuda().eval()
        value.load_state_dict(state["value"])

        def predict(clock, value=value):
            return value(*args, clock).cpu().numpy()[keep] + z["baseline"][keep]

        if name == reference:
            np.testing.assert_allclose(predict(budget), z["pre_update"][keep], atol=0.001, rtol=0)
        early, late = [predict(torch.full_like(budget, b / 300.0)) for b in (204, 12)]
        for subset, mask in [("all", np.ones_like(near)), ("near", near)]:
            delta = (early - late)[mask]
            row = {
                "name": name,
                "subset": subset,
                "n": int(mask.sum()),
                "early": float(early[mask].mean()),
                "late": float(late[mask].mean()),
                "mean": float(delta.mean()),
                "p95_abs": float(np.quantile(np.abs(delta), 0.95)),
                "max_abs": float(abs(delta).max()),
            }
            table.append(row)
            print(row)
    (root / "report" / "clock.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
