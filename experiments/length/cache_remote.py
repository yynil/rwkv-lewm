"""Build only the original lossless PushT pixel cache, no CUDA and no optimizer."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
import fcntl
from push_data import Push, DATA, N, H5, shard
from pair import writejson

if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    with Path("logs/cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not H5.is_file():
            time.sleep(10)
        d = Push()
        assert d.info == json.loads(Path("results/fixture.json").read_text())["data"]
        spans = [(i, min(i + 50000, N)) for i in range(0, N, 50000)]
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(shard, spans))
        for start, end in spans:
            for i in (start, end - 1):
                assert d.frames.get(i).shape == (224, 224, 3)
        writejson(DATA / "pixels.json", spans)
        writejson(Path("results/cache_ready.json"), d.info)
