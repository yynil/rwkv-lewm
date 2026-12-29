"""Reusable parts of the 128-step validation and asynchronous checkpoint path."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import tempfile

import torch
from torch.utils._pytree import tree_map


class Replay:
    """Replay the stationary state transition after the two-position local history fills."""

    @torch.no_grad()
    def __init__(self, model, value, state, action, *, predict, flat):
        if model.training:
            raise ValueError("Use fixed BN and dropout settings for validation")
        self.model = model
        self.flat = flat
        self.value = value.clone()
        self.state = tuple(tuple(t.clone() for t in layer) for layer in state)
        self.action = action.clone()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            predict(model, self.value, self.state, self.action)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            y, updated = predict(model, self.value, self.state, self.action)
            self.value.copy_(y)
            for dst, src in zip(self.flat(self.state), self.flat(updated), strict=True):
                assert dst.shape == src.shape
                dst.copy_(src)

    @torch.no_grad()
    def reset(self, value, state):
        if value.shape != self.value.shape:
            raise ValueError("A different batch shape needs its own graph")
        self.value.copy_(value)
        for dst, src in zip(self.flat(self.state), self.flat(state), strict=True):
            if dst.shape != src.shape:
                raise ValueError("Local history must be full before replay")
            dst.copy_(src)

    @torch.no_grad()
    def step(self, action):
        """Returns a view of the output buffer. Clone it before retaining a history."""
        if self.model.training or action.shape != self.action.shape:
            raise ValueError("Replay requires evaluation mode and a fixed action shape")
        self.action.copy_(action)
        self.graph.replay()
        return self.value


def freeze(value):
    """Copy a tree of tensors and immutable scalars before training resumes."""
    return tree_map(
        lambda v: v.detach().to(device="cpu", copy=True) if torch.is_tensor(v) else v, value
    )


def atomic_save(path, snapshot):
    """Commit a snapshot on the destination filesystem, including its directory entry."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            torch.save(snapshot, f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


class EpochWriter:
    """Rank zero only. Pass a verifier that raises on an invalid checkpoint.

    Submit one complete state tree including all rank RNGs after the last update.
    Poll during validation/training. Close before exporting final weights.
    """

    def __init__(self, path, verify):
        self.path = Path(path)
        self.verify = verify
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="epoch-writer")
        self.work = None
        self.saved = None

    def _write(self, snapshot):
        atomic_save(self.path, snapshot)
        step = snapshot["step"]
        self.verify(self.path, step)
        return step

    def submit(self, checkpoint):
        self.poll(wait=True)
        if self.saved is not None and checkpoint["step"] <= self.saved:
            raise ValueError("Non-increasing checkpoint step")
        self.work = self.pool.submit(self._write, freeze(checkpoint))

    def poll(self, wait=False):
        if self.work is not None and (wait or self.work.done()):
            self.saved = self.work.result()
            self.work = None
        return self.saved

    def close(self):
        try:
            self.poll(wait=True)
        finally:
            self.pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
