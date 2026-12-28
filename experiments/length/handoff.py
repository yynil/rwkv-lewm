"""Stand-alone CPU queue. No ML imports or device allocations in the waiting supervisor."""

import fcntl
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "ablation/runs/pusht-intent-s3072"
RUN = ROOT / "runs"
RELEASE = ROOT / "results/release.json"
REMOTE = os.environ.get("PUSHT_SSH_TARGET", "")
FOLDER = os.environ.get("PUSHT_REMOTE_ROOT", "")
if REMOTE or FOLDER:
    if not (re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", REMOTE)
            and re.fullmatch(r"/[A-Za-z0-9_./-]+", FOLDER) and ".." not in Path(FOLDER).parts):
        raise ValueError("Set both a valid SSH target and an absolute project path")
REMOTE_UNIT = "rwkv_length_16"
SSH = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=6",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=2",
    REMOTE,
]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def call(*args, timeout=30):
    return sp.check_output(args, text=True, timeout=timeout).strip()


def idle():
    for line in call(
        "nvidia-smi",
        "-i",
        "0",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ).splitlines():
        pid, name, mem = [i.strip() for i in line.split(",")]
        if (
            name != "/usr/share/rustdesk/rustdesk"
            or int(mem) > 1024
            or os.readlink(f"/proc/{pid}/exe") != name
        ):
            return "GPU0 busy " + pid
    name, free, util = call(
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=name,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ).split(",")
    expected = "4090" if ROOT.parents[1] == Path(FOLDER) else "3090 Ti"
    if expected not in name or int(free) < 21000 or int(util) > 10:
        return f"{name} free={free}, load={util}"
    if shutil.disk_usage(ROOT).free < 35 * 2**30:
        return "disk space"
    return None


def valid_receipt(row):
    return (
        row["epochs"] == 10
        and row["steps"] == 1170
        and row["stage"] == "ablation_and_probes_complete"
        and row["models"] == ["A", "B", "C"]
        and row["data"] == read(ROOT / "results/fixture.json")["data"]
    )


def predecessor(old=PARENT):
    state = dict(
        k.split("=", 1)
        for k in call(
            "systemctl",
            "--user",
            "show",
            "rwkv-ablation-pusht.service",
            "-p",
            "ActiveState",
            "-p",
            "Result",
            "-p",
            "LoadState",
        ).splitlines()
    )
    if state != {"ActiveState": "inactive", "Result": "success", "LoadState": "loaded"}:
        return f"INTACT ablation {state}"
    try:
        end = read(old / "complete.json")
        train = read(old / "train_complete.json")
        if (
            train["steps"] != 1170
            or train["epochs"] != 10
            or end["epochs"] != 10
            or end["n"] != 111
            or len(end["means"]) != 7
            or len(end["paired"]) != 9
        ):
            return "ablation results pending"
        if (
            any(end[k] != v for k, v in read(old / "controllers.json").items())
            or len(read(old / "paired-offline.json")) != 3
        ):
            return "controller or offline report incomplete"
        fr = old / "frozen"
        done = read(fr / "complete.json")
        if (
            done["small"]
            or done["device"] != "cuda"
            or done["epoch"] != 10
            or done["arms"] != ["A", "B", "C"]
            or done["spec"] != hashlib.sha256((fr / "spec.json").read_bytes()).hexdigest()
        ):
            return "ablation probes pending"
        for arm in done["arms"]:
            if (
                not read(fr / f"done-{arm}.json")["state_sha256"]
                or read(old / f"val-10-{arm}-cal.json")["carry"]["n"] != 396021
            ):
                return "incomplete arm " + arm
        if not all(
            p.stat().st_size
            for p in [
                old / "last.pt",
                old / "curves.png",
                fr / "curves.png",
                fr / "controls.png",
                fr / "paired.csv",
            ]
        ):
            return "empty artifact"
        if len(read(RUN / "paths/manifest.json")) != 111:
            return "trajectory bank pending"
    except (KeyError, ValueError, OSError, TypeError) as exc:
        return "artifacts pending " + str(exc)
    # Chain the existing acceptance checks for the Hybrid study and frozen diagnostics.
    spec = importlib.util.spec_from_file_location(
        "ablation_queue", ROOT.parent / "ablation/gate.py"
    )
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    return prior.ready()


def announce(stage, reason=None):
    row = dict(stage=stage, reason=reason, time=time.time(), pid=os.getpid())
    for cap in (8, 16):
        p = RUN / f"cap{cap}/progress.json"
        if p.exists():
            row[f"cap{cap}"] = read(p)
    write(ROOT / "logs/queue.json", row)
    print(time.ctime(), stage, reason, flush=True)


def release():
    tests = [read(ROOT / f"results/cpu-{cap}.json") for cap in [8, 16]]
    code = tests[0]["spec"]["length_code"]
    assert all(x["spec"]["length_code"] == code and x["replay"] for x in tests)
    assert all(hashlib.sha256((ROOT / k).read_bytes()).hexdigest() == v for k, v in code.items())
    row = dict(
        stage="ablation_and_probes_complete",
        epochs=10,
        steps=1170,
        models=["A", "B", "C"],
        data=read(PARENT / "config.json")["data"],
        code=code,
        upstream=hashlib.sha256((PARENT / "complete.json").read_bytes()).hexdigest(),
    )
    assert valid_receipt(row)
    if RELEASE.exists():
        assert read(RELEASE) == row
    else:
        write(RELEASE, row)


def remote(cmd, timeout=40):
    return call(*SSH, f"cd {FOLDER} && " + cmd, timeout=timeout)


def sync(final=False):
    target = RUN / "cap16"
    target.mkdir(exist_ok=True)
    flags = ["--include=*.json", "--include=train.jsonl"]
    if final:
        flags += ["--include=cal-10-*.pt"]
    # Never mirror complete.json until all weight files have arrived.
    args = ["rsync", "-a", "--timeout=60", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=6"]
    src = REMOTE + ":" + FOLDER + "/experiments/length/runs/cap16/"
    call(
        *args, "--exclude=complete.json", *flags, "--exclude=*", src, str(target) + "/", timeout=300
    )
    if final:
        call(*args, src + "complete.json", str(target) + "/", timeout=40)


def remote_tick():
    # The lease is recorded locally BEFORE launching anything remotely.
    status = remote("""if test -f experiments/length/runs/cap16/complete.json; then echo finished
elif tmux has-session -t '=rwkv_length_16' 2>/dev/null; then echo running
elif test -f experiments/length/results/cache_ready.json; then bash -ec 'source experiments/length/env.sh; python -B -c "import handoff;print(handoff.idle() or 1)"'
else echo preparing; fi""")
    if status == "finished":
        sync(True)
        return "synced"
    if status == "running":
        if (
            remote("test -f experiments/length/runs/cap16/progress.json && echo yes || echo no")
            == "yes"
        ):
            sync()
        return status
    if status != "1":
        return status
    marker = RUN / "remote-assigned.json"
    n = read(marker)["launches"] if marker.exists() else 0
    if n >= 3:
        raise RuntimeError("inspect remote worker.log before another retry")
    write(marker, dict(launches=n + 1, host=REMOTE))
    call(
        "rsync",
        "-a",
        "-e",
        "ssh -o BatchMode=yes -o ConnectTimeout=6",
        str(RELEASE),
        REMOTE + ":" + FOLDER + "/experiments/length/results/",
    )
    remote(
        """tmux new-session -d -s rwkv_length_16 "bash -ec \\"source experiments/length/env.sh; export CUDA_VISIBLE_DEVICES=0; if test -f ../parallel/available.py && python -B ../parallel/available.py; then exec python -u ../parallel/paired_train.py train >>logs/worker.log 2>&1; fi; exec python -u worker.py 16 >>logs/worker.log 2>&1\\" " """
    )
    return "launched"


def update_charts():
    for cap in (8, 16):
        path = RUN / f"cap{cap}"
        if not all(
            (path / file).exists() for file in ("config.json", "train.jsonl", "progress.json")
        ):
            continue
        sp.run(
            [
                ROOT.parent / ".plotenv/bin/python",
                "-B",
                "-c",
                "from dashboard import draw;from pathlib import Path;import sys;draw(Path(sys.argv[1]))",
                path,
            ],
            cwd=ROOT.parent / "hybrid",
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            check=False,
        )


def train():
    worker = None
    while True:
        if worker is not None and worker.poll() is not None:
            if worker.returncode:
                raise RuntimeError("local worker failed")
            worker = None
        left = [cap for cap in (8, 16) if not (RUN / f"cap{cap}/complete.json").is_file()]
        if not left and worker is None:
            break
        reason = None
        if REMOTE and FOLDER and 16 in left and not (RUN / "local16.json").exists():
            try:
                reason = remote_tick()
            except (OSError, sp.SubprocessError) as exc:
                reason = "remote pending " + str(exc)
        if worker is None and left:
            cap = left[0]
            if cap == 8 or (
                not (RUN / "remote-assigned.json").exists()
                and not (RUN / "cap16/complete.json").exists()
            ):
                if cap == 16:
                    write(RUN / "local16.json", dict(reason=reason))
                if not idle():
                    worker = sp.Popen([sys.executable, "-u", "worker.py", str(cap)])
        update_charts()
        announce("training or waiting for hardware", reason)
        time.sleep(90)
    update_charts()


def main():
    if sys.argv[1:] == ["--check"]:
        print(predecessor() or "ready")
        return
    assert __debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "0" and len(sys.argv) == 1
    with (ROOT / "logs/scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN / "complete.json").exists():
            return
        for _ in range(2):
            while True:
                try:
                    why = predecessor()
                except (OSError, sp.SubprocessError) as exc:
                    why = str(exc)
                if not why:
                    break
                announce("waiting for ablation", why)
                time.sleep(60)
            time.sleep(10)
        release()
        train()
        while why := predecessor():
            announce("waiting to score", why)
            time.sleep(60)
        announce("local paired evaluation")
        sp.run([sys.executable, "-u", "-c", "import extrapolate;extrapolate.main()"], check=True)
        sp.run(
            [ROOT.parent / ".plotenv/bin/python", "-B", ROOT / "length_report.py"],
            check=True,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        )
        write(
            RUN / "complete.json",
            dict(steps_per_run=1170, models=9, sim_steps=256, finished=time.time()),
        )
        announce("complete")


if __name__ == "__main__":
    main()
