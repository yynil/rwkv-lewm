"""Parallel cap16 arms. Each process owns a full batch, no gradient averaging."""

import contextlib
import fcntl
import hashlib
import json
import multiprocessing as mp
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from device import ROOT, lease

LENGTH = ROOT.parent / "length"
DEST = LENGTH / "runs/cap16"
OK = ROOT / "results/paired-ok.json"


def read(path):
    return json.loads(path.read_text())


def source():
    return {
        k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in ("paired_train.py", "device.py")
    }


def setup(test):
    from length_models import Three
    from push_data import Push

    d = SimpleNamespace(info=read(LENGTH / "results/fixture.json")["data"]) if test else Push()
    return d, Three(d, "cuda", 16)


def update(i, p, raw, check):
    import hybrid_models as h

    keys = ("models", "opts", "reg", "stream")
    with (
        patch.multiple(p, **{k: [getattr(p, k)[i]] for k in keys}),
        patch.object(h, "ARMS", (h.ARMS[i],)),
    ):
        result = p.step(raw, check)
    return result, p.stream[i].get_state().numpy()


def validate(i, d, p, epoch):
    import hybrid_eval as ev
    import torch

    with patch.multiple(ev, ARMS=(ev.ARMS[i],), RUN=DEST), torch.random.fork_rng(devices=[0]):
        ev.validate(d, SimpleNamespace(models=[p.models[i]]), epoch)


def child(i, conn, test):
    with conn, lease(i):
        import torch.multiprocessing

        d, p = setup(test)
        conn.send(p.spec)
        while True:
            cmd, arg = conn.recv()
            if cmd == "close":
                return
            if cmd == "step":
                raw, check, (cpu, cuda) = arg
                torch.set_rng_state(torch.from_numpy(cpu))
                torch.cuda.set_rng_state(torch.from_numpy(cuda))
                out = update(i, p, raw, check)
                del raw, arg
            elif cmd == "save":
                torch.save(
                    (p.models[i].state_dict(), p.opts[i].state_dict(), p.stream[i].get_state()),
                    arg / str(i),
                )
                out = None
            elif cmd == "restore":
                out = p.restore(arg)
            elif cmd == "val":
                out = validate(i, d, p, arg)
            else:
                raise ValueError(cmd)
            conn.send(out)


class Bundle:
    def __init__(self, conns, p, d):
        self.conns, self.p, self.d = conns, p, d
        self.spec, self.models = p.spec, p.models
        assert all(x == p.spec for x in self.receive())

    def send(self, cmd, arg):
        for c in self.conns:
            c.send((cmd, arg))

    def receive(self):
        for c in self.conns:
            if not c.poll(1800):
                raise TimeoutError("arm stalled")
            yield c.recv()

    def step(self, raw, check=False, initial=False):
        import numpy as np
        from hybrid_models import ARMS

        raw.pixels.share_memory_()
        raw.actions.share_memory_()
        self.send("step", (raw, check, [s.numpy() for s in self.p.rng()]))
        local, state = update(2, self.p, raw, check)
        rows = {}
        for part, other in self.receive():
            assert np.array_equal(state, other)
            rows.update(part)
        rows.update(local)
        assert tuple(rows) == tuple(ARMS)
        if initial:
            for k in ("sig", "persistence", "H_energy", "Z_energy", "sadl_raw"):
                assert all(r[k] == rows[ARMS[0]][k] for r in rows.values())
        return rows

    def collect(self):
        import torch

        with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
            self.send("save", Path(folder))
            for i, _ in enumerate(self.receive()):
                model, opt, stream = torch.load(
                    Path(folder) / str(i), map_location="cpu", weights_only=True
                )
                self.p.models[i].load_state_dict(model)
                self.p.opts[i].load_state_dict(opt)
                self.p.stream[i].set_state(stream)

    def save(self, path, progress):
        self.collect()
        self.p.save(path, progress)

    def restore(self, path):
        self.send("restore", path)
        cursor = self.p.restore(path)
        assert all(x == cursor for x in self.receive())
        return cursor

    def validation(self, d, bundle, epoch):
        assert d is self.d and bundle is self
        self.send("val", epoch)
        validate(2, d, self.p, epoch)
        list(self.receive())


@contextlib.contextmanager
def bundle(test):
    ctx = mp.get_context("spawn")
    actors = []
    try:
        for i in range(2):
            a, b = ctx.Pipe()
            proc = ctx.Process(target=child, args=(i, b, test), daemon=True)
            proc.start()
            b.close()
            actors.append((proc, a))
        with lease(2):
            d, p = setup(test)
            yield Bundle([c for _, c in actors], p, d)
    finally:
        for proc, c in actors:
            with contextlib.suppress(OSError):
                c.send(("close", None))
            c.close()
            proc.join(8)
            if proc.is_alive():
                proc.terminate()
                proc.join()


def verify(b, ref):
    from accept_length import check_math, data, fingerprint
    from pair import writejson

    assert ref["spec"] == b.spec
    times = []
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as folder:
        path = Path(folder) / "last.pt"
        for j in (0, 1, 1):
            x = data(j, "cuda")
            start = time.monotonic()
            rows = b.step(x, True, not j)
            times.append(time.monotonic() - start)
            check_math(rows)
            print("step", j, times[-1], flush=True)
            for a, row in rows.items():
                for k, v in row.items():
                    if k not in ("wall_s", "peak_MiB", "reserved_MiB"):
                        assert v == ref[("first", "second")[j]][a][k], (
                            a,
                            k,
                            v,
                            ref[("first", "second")[j]][a][k],
                        )
            if not j:
                b.save(path, dict(step=1))
            else:
                b.collect()
                sha = fingerprint(b.p)
                assert sha == ref["replay"], sha
                if len(times) == 2:
                    assert b.restore(path) == dict(step=1)
    writejson(
        OK,
        dict(
            replay=sha,
            seconds=times,
            source=source(),
            peak={a: r["peak_MiB"] for a, r in rows.items()},
        ),
    )


def training(b, receipt):
    import experiment as ex
    from length_models import code
    from pair import writejson

    assert b.d.info == receipt["data"] and code() == receipt["code"]
    assert b.spec == read(LENGTH / "results/cuda-16.json")["spec"]
    # A private module proxy keeps the per-device validation routine intact.
    DEST.mkdir(parents=True, exist_ok=True)
    with patch.multiple(
        ex, RUN=DEST, plot=lambda: None, evaluation=SimpleNamespace(validate=b.validation)
    ):
        ex.training(b.d, b)
    for arm in b.spec["arms"]:
        for bn in ("raw", "cal"):
            v = read(DEST / f"val-10-{arm}-{bn}.json")
            assert v["carry"]["n"] == v["slide"]["n"] == 396021
        assert (DEST / f"cal-10-{arm}.pt").stat().st_size > 0
    writejson(
        DEST / "execution.json",
        dict(parallel=read(OK), devices=dict(zip(b.spec["arms"], range(3)))),
    )
    writejson(
        DEST / "complete.json", dict(cap=16, steps=1170, epochs=10, gpu=b.spec["gpu"], code=code())
    )


def main(mode):
    assert __debug__ and mode in ("verify", "train")
    test = mode == "verify"
    with (LENGTH / "logs/worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref = read(LENGTH / "results/cuda-16.json")
        receipt = None
        if not test:
            from handoff import valid_receipt

            receipt = read(LENGTH / "results/release.json")
            assert valid_receipt(receipt)
            if (DEST / "complete.json").exists():
                return
            assert read(OK)["source"] == source() and read(OK)["replay"] == ref["replay"]
        with bundle(test) as b:
            if test:
                verify(b, ref)
            else:
                training(b, receipt)


if __name__ == "__main__":
    main(sys.argv[1])
