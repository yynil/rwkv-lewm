"""Synchronized timing of one matrix recurrence, including the input and terminal adjoints."""

import argparse
import statistics
import time

import torch
from dynamics import scan as reference
from stateful import scan as fused
from validation_scan import fresh, sample, write

LENGTHS = (1, 3, 8, 16, 25, 32, 64)


def measure(kind, train, args, dy, ds):
    func = {"eager": reference, "fused": fused}[kind]
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start.record()
    begin = time.perf_counter()
    if train:
        y, s = func(*args)
        _grads = torch.autograd.grad((y, s), args, (dy, ds))
    else:
        with torch.no_grad():
            y, s = func(*args)
    end.record()
    end.synchronize()
    ms = (time.perf_counter() - begin) * 1000
    return dict(
        ms=ms,
        gpu_ms=start.elapsed_time(end),
        base_MiB=base / 2**20,
        extra_MiB=(torch.cuda.max_memory_allocated() - base) / 2**20,
    )


def summarize(T, kind, train, runs, warm=3):
    timed = runs[warm:]
    row = dict(
        length=T, impl=kind, mode="fwd+bwd" if train else "inference", warm=warm, repeats=len(timed)
    )
    for key in ("ms", "gpu_ms", "extra_MiB", "base_MiB"):
        x = [r[key] for r in timed]
        row[key] = max(x) if key.endswith("MiB") else statistics.median(x)
    row["tokens_s"] = 128 * T * 1000 / row["ms"]
    row["samples"] = timed
    return row


def standalone(warm=2, repeats=6):
    torch.use_deterministic_algorithms(True)
    rows = []
    for t in LENGTHS:
        inputs = fresh(sample(128, t))
        for train in [True, False]:
            runs = {"eager": [], "fused": []}
            for i in range(warm + repeats):
                for kind in list(runs) if i % 2 == 0 else list(reversed(runs)):
                    runs[kind].append(measure(kind, train, *inputs))
            for kind, values in runs.items():
                row = summarize(t, kind, train, values, warm)
                print(t, kind, train, row["ms"], row["extra_MiB"])
                rows.append(row)
        del inputs
    write("standalone.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=6)
    options = parser.parse_args()
    if options.warm < 1 or options.repeats < 5:
        parser.error("use at least one warmup and five measurements")
    standalone(options.warm, options.repeats)
