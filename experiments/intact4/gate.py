"""Fail-closed handoff. No ML imports, CUDA context, polling of training tensors or old job writes."""

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "phase2/runs/pusht-h3-3072"
RUN = ROOT / "runs/pusht-intact4-s3072"
UNIT = "rwkv-pusht-phase2.service"
STATUS = ROOT / "logs/queue.json"
ARMS = ("T", "TS", "R", "RS", "RS6")


def read(p):
    return json.loads(p.read_text())


def command(*args):
    return subprocess.check_output(args, text=True, timeout=15).strip()


def ready(old=OLD):
    if not (RUN / "migration.json").exists() and old == OLD:
        return "missing migration record"
    if old == OLD and command("systemctl", "--user", "show", "rwkv-intact6-pusht.service", "-p", "ActiveState", "--value") != "inactive":
        return "six-arm service still active"
    props = command(
        "systemctl", "--user", "show", UNIT, "-p", "ActiveState", "-p", "Result", "-p", "LoadState"
    )
    state = dict(x.split("=", 1) for x in props.splitlines())
    if state != {"ActiveState": "inactive", "Result": "success", "LoadState": "loaded"}:
        return f"phase2 {state}"
    try:
        train = read(old / "train_complete.json")
        if train["epochs"] != 10 or train["steps"] != 123880:
            return "incomplete five-arm training"
        if not (old / "epoch-10.pt").stat().st_size:
            return "empty epoch checkpoint"
        for a in ARMS:
            for bn in ("raw", "cal"):
                row = read(old / f"val-10-{a}-{bn}.json")
                if (
                    row["arm"] != a
                    or row["epoch"] != 10
                    or row["bn"] != bn
                    or row["slide"]["n"] != 396021
                ):
                    return "incomplete validation"
                if a.startswith("R") and row["carry"]["n"] != 396021:
                    return "incomplete streaming validation"
        final = read(old / "complete.json")
        keys = {
            a + "-" + m
            for a in ARMS
            for m in (("slide", "carry", "reset") if a.startswith("R") else ("slide",))
        }
        if final["n"] != 111 or set(final["means"]) != keys:
            return "incomplete CEM"
        if not read(old / "paired-offline.json") or not (old / "final.png").stat().st_size:
            return "report pending"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return f"phase2 artifacts pending {exc}"
    pids = command(
        "nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"
    )
    if pids:
        return "GPU compute processes present " + pids
    free = int(
        command("nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits")
    )
    if free < 21000:
        return f"GPU free {free} MiB"
    if shutil.disk_usage(ROOT).free < 35 * 2**30:
        return "less than 35 GiB free on experiment disk"
    return None


def status(stage, reason=None):
    row = dict(stage=stage, reason=reason, updated=time.time(), pid=os.getpid(), old_unit=UNIT)
    if (OLD / "progress.json").exists():
        row["phase2"] = read(OLD / "progress.json")
    if (RUN / "progress.json").exists():
        row["four"] = read(RUN / "progress.json")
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
        raise RuntimeError("use the intact4 service")
    with (ROOT / "logs/service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN / "complete.json").exists():
            return
        for stage in ("preflight", "train_eval"):
            wait(stage)
            try:
                subprocess.run(
                    [sys.executable, "-u", "experiment.py", stage],
                    check=True,
                    pass_fds=(lock.fileno(),),
                    env={**os.environ, "INTACT_LOCK": str(lock.fileno())},
                )
            except subprocess.CalledProcessError as e:
                status("failed " + stage, str(e))
                raise
        assert (RUN / "complete.json").exists()
        status("complete")


if __name__ == "__main__":
    main()
