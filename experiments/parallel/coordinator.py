"""Optional CPU sidecar. A late or failed worker leaves the original evaluation intact."""

import fcntl
import os
import re
import subprocess as sp
import time
from pathlib import Path

from collect import RESULT, RUN, install, save, verify_control, verify_frozen, weights
from controllers import DATA, digest, read
from device import ROOT

HOST = os.environ["PUSHT_SSH_TARGET"]
PROJECT = os.environ["PUSHT_REMOTE_ROOT"]
if not (
    re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", HOST)
    and re.fullmatch(r"/[A-Za-z0-9_./-]+", PROJECT)
    and ".." not in Path(PROJECT).parts
):
    raise ValueError("Expected SSH target and absolute remote path")
REMOTE = HOST + ":" + PROJECT + "/experiments/parallel/"
SSH = "ssh -o BatchMode=yes -o ConnectTimeout=6 -o ServerAliveInterval=10 -o ServerAliveCountMax=2"
QUEUE = ROOT / "logs/queue.json"
ATTEMPTS = ROOT / "logs/attempts.json"


def announce(stage, **kw):
    print(time.ctime(), stage, kw, flush=True)
    save(QUEUE, dict(stage=stage, updated=time.time(), **kw))


def rsync(*args):
    sp.run(["rsync", "-a", "--timeout=40", "-e", SSH, *args], check=True, timeout=150)


def running(name):
    cmd = f'cd {PROJECT} && if tmux has-session -t "={name}" 2>/dev/null; then echo yes; else echo no; fi'
    return sp.check_output([*SSH.split(), HOST, cmd], timeout=30, text=True).strip() == "yes"


def launch(task, i):
    name = f"pusht_abc10_{task}_{i}"
    if running(name):
        return
    attempts = read(ATTEMPTS) if ATTEMPTS.is_file() else {}
    row = attempts.get(name, dict(n=0, last=0))
    if time.time() - row["last"] < 60:
        return
    if row["n"] >= 3:
        raise RuntimeError(f"{name} failed three times, leave work to local service")
    attempts[name] = dict(n=row["n"] + 1, last=time.time())
    save(ATTEMPTS, attempts)
    cmd = f'cd {PROJECT} && tmux new-session -d -s {name} "bash experiments/parallel/spawn.sh {task} {i}"'
    sp.run([*SSH.split(), HOST, cmd], check=True, timeout=30)


def transfer(a):
    path = RUN / f"cal-10-{a}.pt"
    if not path.is_file():
        return False
    assert (RUN / "epoch-10.pt").stat().st_size > 0 and read(RUN / "progress.json")["step"] == 1170
    for bn in ("raw", "cal"):
        v = read(RUN / f"val-10-{a}-{bn}.json")
        assert (v["arm"], v["bn"], v["epoch"]) == (a, bn, 10)
        assert v["carry"]["n"] == v["slide"]["n"] == 396021
    ready = DATA / f"ready-{a}.json"
    save(ready, dict(sha256=digest(path)))
    rsync(path, REMOTE + "stage/")
    rsync(ready, REMOTE + "stage/")
    return True


def gather(task):
    rsync("--exclude=*.tmp", REMOTE + "results/" + task + "-10", str(RESULT) + "/")


def work():
    if (RUN / "complete.json").exists():
        return "already complete"
    assert read(RESULT / "accepted.json") == dict(
        control=verify_control(8), frozen=verify_frozen(8)
    )
    sent = []
    while not (RUN / "controllers").exists():
        if (RUN / "complete.json").exists():
            return "already complete"
        if not (RUN / "cal-10-A.pt").exists():
            announce("waiting for calibrated epoch 10", step=read(RUN / "progress.json")["step"])
            time.sleep(30)
            continue
        for a in "ABC":
            if a not in sent and transfer(a):
                sent.append(a)
        if not sent:
            continue
        if len(sent) == 3 and not (DATA / "final.json").exists():
            save(DATA / "final.json", dict(weights=weights(10)))
        for i in range(4):
            if not (RESULT / f"controllers-10/done-{i}.json").exists():
                launch("controllers", i)
        time.sleep(15)
        gather("controllers")
        folder = RESULT / "controllers-10"
        announce("controllers", arms=sent, shards=len(list(folder.glob("*-carry-*.json"))))
        if len(sent) == 3 and len(list(folder.glob("done-*.json"))) == 4:
            if install("controllers", verify_control):
                announce("installed controller batches")
            break
    if not (RUN / "controllers/execution.json").is_file():
        return "local controllers already active"
    if (RUN / "frozen").exists():
        return "frozen directory already present"
    final = DATA / "final.json"
    assert read(final)["weights"] == weights(10)
    rsync(final, REMOTE + "stage/")
    time.sleep(8)
    while not (RUN / "frozen").exists():
        for i, a in enumerate("ABC"):
            if not (RESULT / f"frozen-10/done-{a}.json").is_file():
                launch("frozen", i)
        time.sleep(20)
        gather("frozen")
        folder = RESULT / "frozen-10"
        progress = [read(p) for p in sorted(folder.glob("progress-*.json"))]
        announce("frozen probes", arms=progress)
        if all((folder / f"done-{a}.json").is_file() for a in "ABC"):
            if install("frozen", verify_frozen):
                return "all shards installed, awaiting original paired reports"
            break
    return "local probes already active"


if __name__ == "__main__":
    assert __debug__
    DATA.mkdir(exist_ok=True)
    with (ROOT / "logs/coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            announce(work())
        except Exception as error:
            announce("sidecar stopped, local evaluator remains authoritative", reason=str(error))
            raise
