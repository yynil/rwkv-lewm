"""Opt-in paired experiment. This entry point never edits phase2 state."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import subprocess
import time

from episodes import BATCH, order, batch
from matched import ROOT, Matched
from pair import writejson
from push_data import Push


def loader(ds, ids, skip):
    it = iter(ids[i : i + BATCH] for i in range(skip * BATCH, len(ids), BATCH))
    with ThreadPoolExecutor(max_workers=1) as executor:

        def submit():
            x = next(it, None)
            return executor.submit(batch, ds, x) if x is not None else None

        pending = submit()
        while pending is not None:
            data = pending.result()
            pending = submit()
            yield data


def reconcile(log, step):
    # Only the uncommitted suffix of this dedicated experiment can be replayed.
    with log.open("a+b") as f:
        f.seek(0)
        for i in range(step):
            if json.loads(f.readline())["step"] != i + 1:
                raise RuntimeError("checkpoint/log mismatch")
        pos = f.tell()
        trailing = f.read()
        if trailing:
            log.with_name(f"replayed-{time.time_ns()}.jsonl").write_bytes(trailing)
            f.truncate(pos)
            os.fsync(f.fileno())


def run(out, chunk, limit):
    ds = Push()
    n = (len(ds.episodes["train"]) + BATCH - 1) // BATCH
    p = Matched(ds, chunk)
    last = out / "last.pt"
    log = out / "train.jsonl"
    if last.exists():
        progress = p.restore(last)
        step = progress["step"]
        if divmod(step, n) != (progress["epoch"] - 1, progress["next_batch"]):
            raise RuntimeError("invalid cursor")
    else:
        if log.exists() or (out / "config.json").exists():
            raise RuntimeError("incomplete run without checkpoint, use a new run directory")
        step = 0
        progress = dict(epoch=1, next_batch=0, step=0)
        p.save(last, progress)
        writejson(out / "config.json", p.spec)
    reconcile(log, step)
    print("cursor", progress, flush=True)
    if step >= limit:
        return
    with log.open("a", buffering=1) as f:
        for epoch in range(step // n + 1, 11):
            ids = order(ds, epoch)
            skip = step % n
            start = time.monotonic()
            for i, raw in enumerate(loader(ds, ids, skip), skip + 1):
                assert i <= n and step == (epoch - 1) * n + i - 1
                rows = p.step(raw, check=i == 1, initial=step == 0)
                step += 1
                cursor = dict(step=step, epoch=step // n + 1, next_batch=step % n)
                row = dict(
                    epoch=epoch,
                    batch=i,
                    step=step,
                    episodes=raw.ids.tolist(),
                    counts=raw.counts,
                    frames=len(raw.pixels),
                    transitions=len(raw.actions),
                    seconds=time.monotonic() - start,
                    arms=rows,
                )
                f.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    epoch,
                    i,
                    step,
                    round(row["seconds"], 3),
                    {k: round(v["pred"], 6) for k, v in rows.items()},
                    flush=True,
                )
                if i in (1, 2, n) or i % 10 == 0 or step == limit:
                    f.flush()
                    os.fsync(f.fileno())
                    p.save(last, cursor)
                    if i == n:
                        os.link(last, out / f"epoch-{epoch:02d}.pt")
                    writejson(out / "progress.json", cursor)
                if step == limit:
                    break
                start = time.monotonic()
            if step == limit:
                break
    if step == 10 * n:
        writejson(out / "complete.json", cursor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--until-step", type=int, default=10**9)
    args = ap.parse_args()
    if args.chunk < 1 or args.until_step < 1:
        ap.error("positive chunk and step required")
    out = ROOT / "runs" / "pusht-full-tb8-3072"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "complete.json").exists():
            return
        if (
            subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", "rwkv-pusht-phase2"]
            ).returncode
            == 0
        ):
            raise SystemExit("Phase 2 still running")
        if subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
        ).strip():
            raise SystemExit("GPU busy")
        run(out, args.chunk, args.until_step)


if __name__ == "__main__":
    main()
