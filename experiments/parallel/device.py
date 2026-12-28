"""Lease one explicitly selected, idle physical 4090. No polling CUDA contexts."""

import contextlib
import fcntl
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def query(index, kind, keys):
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-" + kind + "=" + keys,
            "--format=csv,noheader,nounits",
        ],
        timeout=15,
        text=True,
    ).strip()


@contextlib.contextmanager
def lease(index):
    assert __debug__ and index in range(4)
    (ROOT / "logs").mkdir(exist_ok=True)
    with (ROOT / "logs" / f"device-{index}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        name, uuid, free, load = [
            x.strip()
            for x in query(index, "gpu", "name,uuid,memory.free,utilization.gpu").split(",")
        ]
        if (
            "4090" not in name
            or int(free) < 21000
            or int(load) > 10
            or query(index, "compute-apps", "pid")
            or shutil.disk_usage(ROOT).free < 35 * 2**30
        ):
            raise RuntimeError(f"device {index} busy or insufficient space")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        import torch

        assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 9)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        yield name
