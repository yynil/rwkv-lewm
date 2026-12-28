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
OLD = ROOT.parent / "hybrid/runs/pusht-hybrid-s3072"
RUN = ROOT / "runs/pusht-frozen-s3072"
UNIT = "rwkv-hybrid-pusht.service"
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
        return f"hybrid {state}"
    try:
        train = read(old / "train_complete.json")
        if train["epochs"] != 10 or train["steps"] != 1170:
            return "incomplete three-arm training"
        if not (old / "epoch-10.pt").stat().st_size:
            return "empty epoch checkpoint"
        for a in ARMS:
            if not (old / f"cal-10-{a}.pt").stat().st_size:
                return "missing calibrated checkpoint"
            for bn in ("raw", "cal"):
                row = read(old / f"val-10-{a}-{bn}.json")
                if (
                    row["arm"] != a
                    or row["epoch"] != 10
                    or row["bn"] != bn
                    or row["calibration_windows"] != 8192
                    or row["slide"]["n"] != 396021
                ):
                    return "incomplete validation"
                if row["carry"]["n"] != 396021:
                    return "incomplete streaming validation"
            if len(read(old / f"direct-10-{a}.json")["rows"]) != 111:
                return "incomplete Direct"
        variants = {a + "-" + m for a in ARMS for m in ("slide", "carry", "reset")}
        for key in variants:
            result = read(old / f"offline-{key}.json")
            if [result[h]["n"] for h in ("1", "3", "5", "10")] != [396021, 373599, 336229, 242804]:
                return "incomplete offline"
        if len(read(old / "paired-offline.json")) != 9:
            return "missing offline contrasts"
        keys = {c + "/" + key for c in ("direct", "cem") for key in variants}
        final = read(old / "complete.json")
        if final["epochs"] != 10 or not (old / "curves.png").stat().st_size:
            return "report pending"
        controllers = read(old / "controllers.json")
        if any(final[k] != v for k, v in controllers.items()):
            return "controller report mismatch"
        if (
            controllers["n"] != 111
            or set(controllers["means"]) != keys
            or len(controllers["paired"]) != 27
        ):
            return "incomplete CEM"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return f"hybrid artifacts pending {exc}"
    apps = command(
        "nvidia-smi",
        "-i",
        "0",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    )
    for line in apps.splitlines():
        pid, name, used = [x.strip() for x in line.split(",")]
        # Remote desktop may retain a small CUDA context after all training exits.
        desktop = "/usr/share/rustdesk/rustdesk"
        if not (
            name == desktop
            and int(used) <= 1024
            and os.readlink(f"/proc/{int(pid)}/exe") == desktop
        ):
            return f"GPU compute process present {pid}"
    load = int(
        command(
            "nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"
        )
    )
    if load > 10:
        return f"GPU utilization {load}%"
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
        row["hybrid"] = read(OLD / "progress.json")
    if (RUN / "progress.json").exists():
        row["diagnostics"] = read(RUN / "progress.json")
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
        raise RuntimeError("use the diagnostics service")
    with (ROOT / "logs/service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN / "complete.json").exists():
            return
        for stage in ("preflight", "evaluate"):
            wait(stage)
            try:
                subprocess.run(
                    [sys.executable, "-u", "diagnose.py", stage],
                    check=True,
                    pass_fds=(lock.fileno(),),
                    env={**os.environ, "DIAG_LOCK": str(lock.fileno())},
                )
            except subprocess.CalledProcessError as e:
                status("failed " + stage, str(e))
                raise
        assert (RUN / "complete.json").exists()
        status("complete")


if __name__ == "__main__":
    main()
