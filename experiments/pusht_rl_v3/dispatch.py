"""A CPU-only coordinator with one exclusive device lock per job. Never use GPU 3."""

import os, fcntl, sys, time, shutil
from pathlib import Path
import subprocess as sp
from protocol import (
    read,
    put,
    code,
    ARMS,
    SEEDS,
    STEPS,
    ITERS,
    TEST,
    SCREEN,
    RUN,
    sha,
    cases,
    select,
)

ROOT = Path(os.environ["LEWM_ROOT"])
BASE = ROOT / ("local3090" if (ROOT / "local3090/length/env.sh").exists() else "experiments")
LENGTH = BASE / "length/runs/cap16"
DEVICES = (0, 1, 2)
LOG = Path("logs")


def released():
    if not (LENGTH / "complete.json").exists():
        return False
    c = read(LENGTH / "complete.json")
    return (
        c["cap"] == 16
        and c["epochs"] == 10
        and c["steps"] == 1170
        and read(LENGTH / "progress.json")["step"] == 1170
    )


def query(i, kind, fields):
    return sp.check_output(
        [
            "nvidia-smi",
            "-i",
            str(i),
            "--query-" + kind + "=" + fields,
            "--format=csv,noheader,nounits",
        ],
        timeout=10,
        text=True,
    ).strip()


def idle(i):
    assert i in DEVICES
    if not released() or shutil.disk_usage(".").free < 60 * 2**30:
        return
    if query(i, "compute-apps", "pid"):
        return
    name, uid, free, util = [
        q.strip() for q in query(i, "gpu", "name,uuid,memory.free,utilization.gpu").split(",")
    ]
    if "4090" in name and uid.startswith("GPU-") and int(free) >= 21500 and int(util) <= 10:
        return uid


def lockfile(i):
    return BASE / "parallel/logs" / f"device-{i}.lock"


def proof(stage):
    assert read(LOG / "cpu.json")["code"] == code()
    if stage != "check":
        test = read(LOG / "cuda.json")
        assert test["code"] == code() and test["taps"] == sha(Path("data/taps.pt"))


def child(i, stage, arm, seed):
    assert __debug__ and i in DEVICES and os.path.samefile(int(os.environ["V3_FD"]), lockfile(i))
    assert os.path.samefile(int(os.environ["V3_QUEUE"]), LOG / "queue.lock")
    proof(stage)
    if idle(i) != os.environ["CUDA_VISIBLE_DEVICES"]:
        raise SystemExit(75)
    import torch

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 9)
    assert "RTX 4090" in torch.cuda.get_device_name()
    torch.set_num_threads(1)
    if stage == "check":
        from verify_v3 import verify

        verify("cuda")
    else:
        from train_v3 import train

        train(stage, arm, int(seed))


def validate_sft(root=RUN):
    for s in SEEDS:
        ref = None
        init = {}
        for a in ARMS:
            d = root / a / str(s)
            ck = read(d / "sft.json")
            r = read(d / "sft-done.json")
            assert (
                ck["spec"]["seed"] == s and ck["spec"]["arm"] == a and ck["spec"]["code"] == code()
            )
            assert ck["step"] == r["steps"] == STEPS and r["parent"] == sha(d / "sft-final.pt")
            assert (d / "sft-last.pt").stat().st_size > 0
            assert (
                cases(d / "test-sft.json", TEST) == r["hits"]
                and cases(d / "screen.json", SCREEN) == r["screen"]
            )
            logs = ck["rows"]
            signature = [(v["step"], v["ids"], v["random"]) for v in logs]
            assert [v[0] for v in signature] == [1, 100, *range(500, STEPS + 1, 500)]
            if ref is None:
                ref = signature
            assert signature == ref
            init[a] = logs[0]["initial"]
            assert all(v["initial"] == init[a] for v in logs)
        assert init["C"] == init["E"] and init["D"] == init["F"]
    sel = select(root)
    sel["paired"] = True
    sel["parents"] = {
        f"{a}/{s}": read(root / a / str(s) / "sft-done.json")["parent"] for a in ARMS for s in SEEDS
    }
    if (root / "selection.json").exists():
        assert read(root / "selection.json") == sel
    else:
        put(root / "selection.json", sel)
    return sel["selected"]


def finish(arms):
    total = 0
    for a in arms:
        for s in SEEDS:
            d = RUN / a / str(s)
            proof_rl = read(d / "rl-done.json")
            c = read(d / "rl.json")
            assert c["step"] == proof_rl["iters"] == ITERS
            assert c["spec"]["parent"] == proof_rl["parent"] == sha(d / "sft-final.pt")
            assert c["spec"]["selection"] == sha(RUN / "selection.json")
            assert c["rows"][-1]["total"] == proof_rl["total"]
            assert cases(d / "test-rl.json", TEST) == proof_rl["hits"]
            assert (
                proof_rl["final"] == sha(d / "rl-final.pt")
                and (d / "rl-last.pt").stat().st_size > 0
            )
            total += proof_rl["total"]
    put(RUN / "complete.json", dict(selected=arms, sft=24, rl=8, interactions=total, code=code()))


def status(stage, working):
    put(
        LOG / "queue.json",
        dict(
            stage=stage, time=time.time(), active={str(i): task for i, (p, task) in working.items()}
        ),
    )


def pending(stage, arms):
    if stage == "check":
        return [("check", "none", 0)] if not (LOG / "cuda.json").exists() else []
    return [
        (stage, a, s)
        for s in SEEDS
        for a in arms
        if not (RUN / a / str(s) / (stage + "-done.json")).exists()
    ]


def launch(i, task, queue):
    uid = idle(i)
    if not uid:
        return
    path = lockfile(i)
    with path.open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        time.sleep(6)
        if idle(i) != uid:
            return
        fd = lease.fileno()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uid, V3_FD=str(fd), V3_QUEUE=str(queue))
        print(time.ctime(), i, task, flush=True)
        with (LOG / ("%s-%s-%s.log" % task)).open("a") as f:
            return sp.Popen(
                [sys.executable, "-Bu", "code/dispatch.py", "child", str(i), *map(str, task)],
                env=env,
                pass_fds=(fd, queue),
                stdout=f,
                stderr=sp.STDOUT,
            )


def run_stage(stage, arms, queue):
    working = {}
    failures = []
    retry = {}
    while True:
        for i, (p, task) in list(working.items()):
            rc = p.poll()
            if rc is None:
                continue
            del working[i]
            if rc not in (0, 75):
                retry[task] = retry.get(task, 0) + 1
                print("Failure", task, rc, flush=True)
                if retry[task] >= 2:
                    failures.append(task)
        if failures:
            status("worker failure " + str(failures), working)
            if not working:
                raise SystemExit(42)
            time.sleep(8)
            continue
        jobs = pending(stage, arms)
        if not jobs and not working:
            return
        todo = [t for t in jobs if t not in [q[1] for q in working.values()]]
        for i in DEVICES:
            if not todo:
                break
            if i in working:
                continue
            task = todo[0]
            p = launch(i, task, queue)
            if p is not None:
                working[i] = (p, task)
                todo.pop(0)
        status(stage if working else "waiting for idle RTX 4090", working)
        time.sleep(12)


def main():
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    with (LOG / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN / "complete.json").exists():
            return
        proof("check")
        while not released():
            status("waiting for cap16 release", {})
            time.sleep(30)
        run_stage("check", [], lock.fileno())
        proof("sft")
        run_stage("sft", ARMS, lock.fileno())
        selected = validate_sft()
        print("Passed pairing checks. Selected on independent panel:", selected, flush=True)
        run_stage("rl", selected, lock.fileno())
        finish(selected)
        status("complete", {})


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        assert sys.argv[1] == "child"
        child(int(sys.argv[2]), *sys.argv[3:])
