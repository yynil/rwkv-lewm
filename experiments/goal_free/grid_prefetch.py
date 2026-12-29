"""Read the existing, signed 4x4 grids in a deterministic window order."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import time
import numpy as np
import torch
from long_horizon import windows, LENGTH


def identity(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def groups(rows, epoch, batch):
    items = windows(rows, epoch)
    return [items[j : j + batch] for j in range(0, len(items) - batch + 1, batch)]


def host_batch(rows, ids, mu, std, feature_path, visual_spec, *, pin=True, length=LENGTH):
    x, a = [], []
    for i, j in ids:
        r = rows[i]
        assert 0 <= j <= r["length"] - length
        obj = torch.load(
            feature_path(r["source"]), weights_only=True, mmap=True, map_location="cpu"
        )
        assert obj["source"] == r["source"] and obj["identity"] == r["identity"]
        assert obj["spec"] == visual_spec
        x.append(obj["grid"][j : j + length + 1])
        a.append(obj["actions"][j : j + length])
    n = len(ids)
    out = torch.empty((length + 1, n, 16, 768), dtype=torch.bfloat16, pin_memory=pin)
    assert all(t.shape == (length + 1, 16, 768) and t.dtype == out.dtype for t in x)
    torch.stack(x, dim=1, out=out)
    actions = torch.empty((length, n, 18), dtype=torch.float32, pin_memory=pin)
    actions.copy_((torch.stack(a, dim=1) - mu) / std)
    return out.flatten(0, 1), actions


class Pipeline:
    """One CUDA process per rank. Supply rank-local chunks and check the finite flag.

    The path callback resolves a source descriptor to a trusted torch.save archive.
    Close the iterator and pipeline before tearing down the process group.
    """

    def __init__(self, rows, mu, std, rank, feature_path, visual_spec, length=LENGTH):
        self.feature_path, self.visual_spec = feature_path, visual_spec
        self.rows, self.mu, self.std = rows, mu.cpu(), std.cpu()
        self.rank, self.length = rank, length
        self.stream = torch.cuda.Stream(device=rank)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="so100-grid")

    def load(self, ids):
        torch.cuda.set_device(self.rank)
        t = time.perf_counter()
        with torch.cuda.stream(self.stream):
            x, a = host_batch(
                self.rows,
                ids,
                self.mu,
                self.std,
                self.feature_path,
                self.visual_spec,
                length=self.length,
            )
            cpu = time.perf_counter() - t
            x = x.to(self.rank, non_blocking=True)
            a = a.to(self.rank, non_blocking=True)
            ok = torch.isfinite(x).all() & torch.isfinite(a).all()
            ready = self.stream.record_event()
        return x, a, ok, ready, cpu

    def wait(self, result):
        x, a, ok, ready, cpu = result
        stream = torch.cuda.current_stream(self.rank)
        stream.wait_event(ready)
        for v in (x, a, ok):
            v.record_stream(stream)
        return x, a, ok, cpu

    def batches(self, chunks, overlap=True):
        if not chunks:
            return
        # Capture the first training graph separately, before starting the worker.
        future = self.pool.submit(self.load, chunks[0]) if overlap else None
        for j, ids in enumerate(chunks):
            t = time.perf_counter()
            value = future.result() if overlap else self.load(ids)
            if overlap and j + 1 < len(chunks):
                future = self.pool.submit(self.load, chunks[j + 1])
            else:
                future = None
            item = self.wait(value)
            del value
            yield (*item, time.perf_counter() - t)
            del item

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.pool.shutdown(wait=True)
        self.stream.synchronize()
