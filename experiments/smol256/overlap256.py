"""Single-batch read ahead and single-flight atomic world checkpoints."""
import argparse
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

import torch
import fast256 as fast
from fast256 import base, w
import common

clock = time.monotonic


def freeze(out, state, cfg, rows):
    """Run the existing checkpoint builder on the training thread, including all RNG reads."""
    assert w.base.checkpoint is common.checkpoint
    blobs = {}

    def collect(path, obj, binary=True):
        assert obj["step"] == len(rows) and path.parent == out
        if binary:
            buf = io.BytesIO()
            torch.save(obj, buf)
            blobs[path] = buf.getvalue()
        else:
            blobs[path] = json.dumps(obj, indent=2, allow_nan=False).encode()

    with patch.object(common, "save", collect):
        w.base.commit(out, state, cfg, rows)
    assert list(blobs) == [out / "world-last.pt", out / "world.json"]
    return blobs


def persist(blobs):
    """Publish PT before JSON. The parent's restore regenerates JSON from PT."""
    start = clock()
    for path, data in blobs.items():
        tmp = path.with_suffix(".incomplete")
        with tmp.open("wb") as stream:
            if stream.write(data) != len(data):
                raise OSError("short checkpoint write")
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return clock() - start


def prepare(load, job, manifest):
    ids, length, anchor, _ = job
    start = clock()
    batch = load(ids, length, anchor, manifest)
    return batch, clock() - start


@contextmanager
def pipeline():
    load, validate, restore = w.batch, w.validate, w.restore
    jobs = [(ids, length, anchor, epoch)
            for epoch, length in enumerate(w.cur.LENGTHS, 1)
            for ids, anchor in w.cur.schedule(epoch)]
    assert len(jobs) == 264
    pos = 0
    pending = ahead = None
    hook = None
    info = {}
    device = torch.cuda.get_device_name()
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    code = w.sha(__file__)

    def drain():
        nonlocal pending
        if pending is not None:
            task, pending = pending, None
            task.result()

    def before_step(*args):
        # No second optimizer step until the previous update is durable.
        start = clock()
        drain()
        info["writer_wait_s"] = clock() - start

    def resume(out, state, cfg):
        nonlocal pos, hook
        records = restore(out, state, cfg)
        pos = len(records)
        assert hook is None
        hook = state[1].register_step_pre_hook(before_step)
        return records

    def batch(ids, length, anchor, manifest):
        nonlocal ahead, pos
        actual, t, a, epoch = jobs[pos]
        assert (actual == ids).all() and (length, anchor) == (t, a)
        info.clear()
        info.update(start_unix=time.time(), prefetched=ahead is not None)
        start = clock()
        if ahead is None:
            value, sec = prepare(load, jobs[pos], manifest)
        else:
            value, sec = ahead.result()
            ahead = None
        info.update(load_s=sec, load_wait_s=clock()-start)
        pos += 1
        if pos < len(jobs) and jobs[pos][3] == epoch:
            ahead = reader.submit(prepare, load, jobs[pos], manifest)
        return value

    def publish(out, blobs, record):
        record["write_s"] = persist(blobs)
        record["durable_unix"] = time.time()
        if record["epoch_end"]:
            record["commit_s"] += record["write_s"]
        record["total_s"] = record["seconds"] + record["commit_s"]
        w.atomic(out / f"timing-{record['step']:03}.json", record)
        print("timing", record, flush=True)

    def commit(out, state, cfg, rows):
        nonlocal pending
        assert pos == len(rows) and pending is None and "writer_wait_s" in info
        start = clock()
        blobs = freeze(out, state, cfg, rows)
        row = rows[-1]
        record = {key: row[key] for key in ("step", "epoch", "batch", "length", "seconds",
                                           "wall_s", "peak_MiB", "reserved_MiB")}
        record.update(info, device_uuid=uuid, device=device, seed=cfg["seed"], layout=cfg["layout"],
                      image_size=256, frames=cfg["batch"]*(row["length"]+1), io_sha=code,
                      epoch_end=ahead is None, snapshot_s=clock()-start)
        record["commit_s"] = record["snapshot_s"]
        pending = writer.submit(publish, out, blobs, record)
        if ahead is None:
            drain()

    def check(*args):
        assert ahead is None
        drain()
        with patch.object(w, "batch", load):
            return validate(*args)

    with ThreadPoolExecutor(1, thread_name_prefix="rgb") as reader, \
            ThreadPoolExecutor(1, thread_name_prefix="durable") as writer, \
            patch.object(w, "batch", batch), patch.object(w, "restore", resume), \
            patch.object(w, "commit", commit), patch.object(w, "validate", check):
        try:
            yield
        finally:
            if hook is not None:
                hook.remove()
            drain()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=base.LAYOUT)
    parser.add_argument("rank", type=int, choices=range(4))
    args = parser.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with base.experiment(args.arm) as policy, fast.schedule(policy), pipeline():
        w.train(args.rank)


if __name__ == "__main__":
    main()
