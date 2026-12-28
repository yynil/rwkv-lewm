"""Fail-closed handoff. No ML imports, CUDA context, polling of training tensors or old job writes."""

import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "diagnostics/runs/pusht-frozen-s3072"
RUN = ROOT / "runs/pusht-intent-s3072"
UNIT = "rwkv-diagnostics-pusht.service"
STATUS = ROOT / "logs/queue.json"
ARMS = ("Full", "RWKV", "Hybrid")


def read(p):
    return json.loads(p.read_text())


def command(*args):
    return subprocess.check_output(args, text=True, timeout=15).strip()


def ready(old=OLD):
    props = command(
        "systemctl", "--user", "show", UNIT, "-p", "ActiveState", "-p", "Result", "-p", "LoadState"
    )
    state = dict(x.split("=", 1) for x in props.splitlines())
    if state != {"ActiveState": "inactive", "Result": "success", "LoadState": "loaded"}:
        return f"diagnostics {state}"
    try:
        final = read(old / "complete.json")
        spec = read(old / "spec.json")
        if (
            final["small"]
            or spec["small"]
            or final["device"] != "cuda"
            or spec["device"] != "cuda"
            or final["epoch"] != 10
            or spec["epoch"] != 10
            or tuple(final["arms"]) != ARMS
            or tuple(spec["config"]["arms"]) != ARMS
            or spec["split"]["val"]["n"] != 24139
            or final["spec"] != hashlib.sha256((old / "spec.json").read_bytes()).hexdigest()
        ):
            return "not the final frozen run"
        if read(old / "progress.json")["stage"] != "complete":
            return "diagnostics pending"
        for a in ARMS:
            if not read(old / f"done-{a}.json")["state_sha256"]:
                return "frozen model check missing"
            x = read(old / f"scores-{a}.json")
            t = read(old / f"transfer-{a}.json")
            if (
                sum(x["counts"]) != 24139
                or len(x["families"]) != 29
                or any(len(x[k]["carry"]["block_px"]) != 29 for k in ("future", "history"))
                or t["val"]["n"] != 1862
                or len(t["by_episode"]["carry"]) != 1862
            ):
                return "diagnostics incomplete"
        for name in ("paired.csv", "curves.png", "controls.png"):
            if not (old / name).stat().st_size:
                return "diagnostic report pending"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return f"diagnostic artifacts pending {exc}"
    return upstream_ready()


def upstream_ready():
    # Reuse all prior training, validation, CEM, process and GPU checks, read-only.
    src = ROOT.parent / "diagnostics/gate.py"
    spec = importlib.util.spec_from_file_location("frozen_queue", src)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    return gate.ready()


def status(stage, reason=None):
    row = dict(stage=stage, reason=reason, updated=time.time(), pid=os.getpid(), old_unit=UNIT)
    if (OLD / "progress.json").exists():
        row["diagnostics"] = read(OLD / "progress.json")
    if (RUN / "progress.json").exists():
        row["ablation"] = read(RUN / "progress.json")
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2))
    os.replace(tmp, STATUS)


def wait(stage):
    good = 0
    while good < 2:
        try:
            why = ready()
        except (ValueError, OSError, subprocess.SubprocessError) as e:
            why = str(e)
        good = 0 if why else good + 1
        if good < 2:
            status("waiting for " + stage, why or "confirming idle")
            time.sleep(60 if why else 10)
    status(stage)


def main():
    if sys.argv[1:] == ["--check"]:
        print(ready() or "ready")
        return
    if sys.argv[1:] or os.getenv("CUDA_VISIBLE_DEVICES") != "0" or not __debug__:
        raise RuntimeError("use the ablation service")
    with (ROOT / "logs/service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN / "complete.json").exists():
            return
        for stage in ("preflight", "train_eval"):
            wait(stage)
            try:
                subprocess.run(
                    [sys.executable, "-u", "train_abc.py", stage],
                    check=True,
                    pass_fds=(lock.fileno(),),
                    env={**os.environ, "ABC_LOCK": str(lock.fileno())},
                )
            except subprocess.CalledProcessError as e:
                status("failed " + stage, str(e))
                raise
        assert (RUN / "complete.json").exists()
        status("complete")


if __name__ == "__main__":
    main()
