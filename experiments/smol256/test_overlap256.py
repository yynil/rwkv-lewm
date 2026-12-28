"""CPU-only verification of prefetch order, snapshot isolation and write failure."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import torch

from overlap256 import pipeline, prepare, w


def same(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            same(x, y)
    else:
        assert a == b


def verify(path):
    torch.set_num_threads(1)
    load = w.batch
    original = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    ref = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    cfg = original["spec"]
    model = SimpleNamespace(state_dict=lambda: original["model"])
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))])
    opt.state_dict = lambda: original["opt"]
    gen = SimpleNamespace(get_state=lambda: original["sig_rng"])
    state = (model, opt, None, gen)
    batches = list(w.cur.schedule(1))
    manifest = w.manifests()["train"]
    rows = list(original["rows"])
    assert len(rows) == 18
    torch.set_rng_state(original["rng"])
    with tempfile.TemporaryDirectory() as tmp, \
            patch.object(w, "restore", return_value=rows), \
            patch.object(torch.cuda, "get_device_name", return_value="CPU test"), \
            patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(uuid="test")), \
            patch.object(torch.cuda, "get_rng_state", return_value=original["gpu"]), pipeline():
        out = Path(tmp)
        w.restore(out, state, cfg)
        def consume(i):
            ids, a = batches[i]
            return w.batch(ids, 64, a, manifest)
        first = consume(18)
        del first
        opt.step()
        rows.append(dict(rows[-1], step=19, batch=19, ids=batches[18][0].tolist()))
        w.commit(out, state, cfg, rows)
        ref["step"] = 19
        ref["rows"].append(dict(rows[-1]))
        assert torch.equal(torch.get_rng_state(), original["rng"])
        rows[-1]["step"] = -1
        next(iter(original["model"].values())).zero_()
        next(iter(original["opt"]["state"].values()))["step"].zero_()
        actual = consume(19)
        opt.step()
        result = torch.load(out / "world-last.pt", map_location="cpu", weights_only=True, mmap=True)
        same(result, ref)
        assert json.loads((out/"world.json").read_text())["rows"] == ref["rows"]
        print("Snapshot matches, including Adam, buffers, rows and all RNG states")
        ids, a = batches[19]
        baseline, load_s = prepare(load, (ids, 64, a, 1), manifest)
        assert torch.equal(actual.pixels, baseline.pixels) and torch.equal(actual.actions, baseline.actions)
        assert actual.anchor == baseline.anchor
        print("Identical pixels, actions and anchor. Serial data time", load_s)
        with patch("overlap256.persist", side_effect=OSError("injected")):
            rows.append(dict(rows[-1], step=20))
            w.commit(out, state, cfg, rows)
            try:
                opt.step()
            except OSError as exc:
                assert str(exc) == "injected"
            else:
                raise AssertionError("failed write went undetected")
        same(torch.load(out/"world-last.pt", weights_only=True, mmap=True, map_location="cpu"), ref)
        print("Failure stopped the next optimizer step and preserved PT")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
