"""Disposable CUDA tests for both sides of the step-10 checkpoint transition."""
from pathlib import Path
import tempfile
import sys
import torch

from fast256 import SWITCH, base, schedule, w


def check(arm):
    torch.set_num_threads(1)
    seed = 1000
    with tempfile.TemporaryDirectory() as tmp, base.experiment(arm) as policy:
        out = Path(tmp)
        model = w.make(seed)
        manifest = w.manifests()["train"]
        batches = iter(w.cur.schedule(1))

        def next_batch():
            ids, anchor = next(batches)
            return w.batch(ids[:4], 64, anchor, manifest)

        rows = [w.update(model, next_batch(), i == 0) for i in range(SWITCH-1)]
        w.commit(out, model, w.config(seed), rows)
        with schedule(policy):
            cfg = w.config(seed)
            assert w.restore(out, model, cfg) == rows
            result = w.update(model, next_batch(), False)
            assert result["visual_chunk"] == 64 and result["changed_visual"] == 197
            rows.append(result)
            w.commit(out, model, cfg, rows)
            b = next_batch()
            expected = w.update(model, b, True)
            weights = {k: v.cpu() for k, v in model[0].state_dict().items()}
            sig = model[-1].get_state()
            assert w.restore(out, model, cfg) == rows
            actual = w.update(model, b, True)
            assert all(torch.equal(v.cpu(), weights[k]) for k, v in model[0].state_dict().items())
            assert torch.equal(sig, model[-1].get_state())
            for key in expected.keys() - {"wall_s", "peak_MiB", "reserved_MiB"}:
                assert expected[key] == actual[key], key
            print(arm, "exact step 11 after resume", actual["loss"])


if __name__ == "__main__":
    check(sys.argv[1])
