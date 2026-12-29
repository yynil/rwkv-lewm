"""Disposable CUDA replay and failure checks. No access to production outputs."""
import gc
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from screen import trial, update, w, base, fast, initial, io
from audit_screen import ROOT, run_dir, read, SEED, gate


def clean(r):
    return {k:v for k,v in r.items() if k not in ("wall_s", "peak_MiB", "reserved_MiB", "sadl_h_grad")}


def check(arm, root):
    ids, anchor = next(w.cur.schedule(1))
    data = w.batch(ids[:4], 64, anchor, w.manifests()["train"])
    with base.experiment(arm) as policy, fast.schedule(policy):
        state = w.make(SEED)
        stamp = initial(state)
        ref = w.update(state, data, True)
        del state
    with base.experiment(arm):
        state = w.make(SEED)
        assert initial(state) == stamp
        actual = update(state, data, True)
        assert clean(actual) == {k:v for k,v in clean(ref).items()
                                 if k not in ("visual_chunk","fixed_position_ids")}
        del state
    print(arm, "0.01 exact parent parity")
    baseline = run_dir(root, arm, "0.01")
    baseline.mkdir(parents=True)
    cfg = read(run_dir(ROOT, arm, "0.01")/"world.json")["spec"]
    row = dict(ref, step=1, ids=data.ids.tolist(), anchor=anchor, length=64, epoch=1, batch=1)
    # Replay the historical baseline format for the first nine updates.
    assert row.pop("visual_chunk") == cfg["initial_chunk"]
    assert row.pop("fixed_position_ids") is False
    w.atomic(baseline/"world.json", dict(spec=cfg, rows=[row,dict(row, step=2, batch=2)]))
    assert not gate(root, weights=False)
    grads = []
    for label in ("0.03", "0.10"):
        out = run_dir(root, arm, label)
        out.mkdir(parents=True)
        with trial(arm, label, root):
            state = w.make(SEED)
            spec = w.config(SEED)
            assert read(out/"init.json")["fingerprint"] == stamp and spec["sadl"] == float(label)
            assert not w.restore(out, state, spec)
            result = w.update(state, data, True)
            grads.append(result["sadl_h_grad"])
            assert abs(result["loss"] - ref["loss"] - (float(label)-.01)*ref["sadl_raw"]) < 1e-6
            assert result["active_visual"] == result["changed_visual"] == 197
            print(arm, label, "grad", grads[-1], "raw", result["sadl_raw"], "weighted", result["sadl"])
            if label == "0.03":
                del state
                continue
            io.persist(io.freeze(out, state, spec, [dict(row, **result)]))
            expected = w.update(state, data, False)
            sig = state[3].get_state()
            try:
                w.restore(out, state, dict(spec, sadl=.03))
            except AssertionError:
                pass
            else:
                raise AssertionError("wrong weight accepted")
            assert len(w.restore(out, state, spec)) == 1
            replay = w.update(state, data, False)
            assert clean(replay) == clean(expected) and torch.equal(sig, state[3].get_state())
            del state
            print(arm, "exact resumed update and SIGReg, rejected wrong weight")
    assert grads[0] > 0 and abs(grads[1]/grads[0] - .1/.03) < 1e-4
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    assert __debug__ and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as td:
        for arm in sys.argv[1:] or ("full", "hybrid"):
            check(arm, Path(td))
