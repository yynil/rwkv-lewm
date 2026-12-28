"""Run one immutable diagnostic shard. Only the original supervisor may certify a run."""

import sys
import time
from pathlib import Path

from controllers import DATA, digest, read
from device import ROOT, lease


def run(index, epoch):
    import numpy as np
    import probes_abc as probes
    import torch
    from pair import writejson

    small = epoch == 8
    assert (small and index == 3) or (epoch == 10 and index in range(3))
    arm = "ABC"[index % 3]
    assert (ROOT / "results/tworoom.verified").is_file()
    f = probes.f
    torch.manual_seed(f.SEED)
    d = probes.Push()
    cfg = read(DATA / "config.json")
    sig = probes.signature()
    native = "../stateful_cuda/build/x070.so"
    assert {k for k in sig.keys() | cfg["code"].keys() if sig.get(k) != cfg["code"].get(k)} == {
        native
    }
    assert d.info == cfg["data"] and cfg["arms"] == list(probes.ARMS)
    assert cfg["stride"] == f.S and cfg["epochs"] == 10 and not cfg["truncated"]
    files = {a: DATA / f"cal-{epoch:02}-{a}.pt" for a in probes.ARMS}
    weights = {a: digest(path) for a, path in files.items()}
    if not small:
        assert weights == read(DATA / "final.json")["weights"]
    frames, anchors, donor, stats = f.select(d, small)
    if not small:
        assert stats["train"]["n"] == 93425 and stats["val"]["n"] == 24139
        assert len(stats["val"]["families"]) == 29
    spec = dict(
        small=small,
        device="cuda",
        epoch=epoch,
        config=cfg,
        split=stats,
        seed=f.SEED,
        history=f.P,
        future=f.F,
        checkpoint=weights,
        code={
            k: digest(probes.ROOT / k)
            for k in ("probes_abc.py", "../diagnostics/frozen.py", "report_abc.py", "env.sh")
        },
    )
    out = ROOT / "results" / f"frozen-{epoch:02}"
    out.mkdir(exist_ok=True, parents=True)

    def progress(stage, **kw):
        row = dict(
            arm=arm,
            stage=stage,
            updated=time.time(),
            peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20),
            **kw,
        )
        print(row, flush=True)
        writejson(out / f"progress-{arm}.json", row)

    with torch.no_grad():
        start = time.monotonic()
        progress("load")
        m = f.load_model(files[arm], "Hybrid", "cuda")
        before = f.fingerprint(m)
        if small:
            f.check_causality(m, d, "Hybrid", frames["val"], anchors["val"], donor, "cuda")
        encoded, hist = {}, {}
        for k in f.SPLITS:
            hz = encoded[k] = f.encode(
                m, d.frames, frames[k], "cuda", lambda **kw: progress("images_" + k, **kw)
            )
            hist[k], preds = f.collect(
                m,
                d,
                "Hybrid",
                frames[k],
                hz[1],
                anchors[k],
                donor if k == "val" else None,
                "cuda",
                lambda **kw: progress("dynamics_" + k, **kw),
            )
            assert all(np.isfinite(v).all() for v in [*hist[k].values(), *preds.values()])
        progress("scoring")
        result = f.score(d, frames, anchors, encoded, hist, preds)
        assert result["families"] == stats["val"]["families"]
        del encoded, hist, preds, hz
        transfer = f.transfer(m, "cuda", small, lambda **kw: progress("TwoRoom", **kw))
        assert before == f.fingerprint(m) and digest(files[arm]) == weights[arm]
    writejson(out / f"spec-{arm}.json", spec)
    writejson(out / f"scores-{arm}.json", result)
    writejson(out / f"transfer-{arm}.json", transfer)
    elapsed = time.monotonic() - start
    progress("arm_done", seconds=elapsed)
    writejson(
        out / f"done-{arm}.json",
        dict(
            state_sha256=before,
            seconds=elapsed,
            arm=arm,
            native=sig[native],
            source=digest(Path(__file__)),
            gpu=torch.cuda.get_device_name(),
            device=index,
            files={k: digest(out / f"{k}-{arm}.json") for k in ("spec", "scores", "transfer")},
        ),
    )


if __name__ == "__main__":
    index, epoch = map(int, sys.argv[1:])
    with lease(index):
        run(index, epoch)
