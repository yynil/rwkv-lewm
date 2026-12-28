"""CPU-only supervisor. Lease a verified device before CUDA. Keep the single-host queue as a fallback."""

import fcntl
import hashlib
import os
import shutil
from pathlib import Path
import subprocess as sp
import sys
import time
from handoff import idle, write, read

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "logs"
PREV = ROOT.parent / "length/runs"
RUN = ROOT / "runs/paired"
BANK = ROOT / "runs/bank"
LOCK = LOG / "training.lock"
PARALLEL = os.environ.get("CURRICULUM_DEVICE", "local") == "4090:3"
MIRROR = ROOT / "runs/remote-assigned.json"
DEVICE_LOCK = ROOT.parent / "parallel/logs/device-3.lock"
PEER = os.environ.get("CURRICULUM_PEER", "")
REMOTE_CHECK = """import json,sys,subprocess as sp
from pathlib import Path
p=Path.home()/'projects/pusht-hybrid-rl-v2/runs'
def read(f): return json.loads(f.read_text())
for i in (1000,2000,3000,4000):
    d=p/str(i)
    if not (d/'complete.json').is_file():
        print('waiting for V2',i)
        sys.exit(0)
    proof=read(d/'complete.json')
    rl=read(d/'rl.json')
    if not (proof['seed']==i and proof['iters']==rl['step']==96 and
            rl['rows'][-1]['total']==proof['interactions'] and read(d/'sft.json')['step']==20000):
        raise RuntimeError('V2 checkpoint mismatch')
    for k in ['test-sft','test-rl']:
        test=read(d/(k+'.json'))
        if not (test['summary']['n']==100 and [r['seed'] for r in test['rows']]==list(range(1000,1100))):
            raise RuntimeError('V2 incomplete evaluation')
state=sp.check_output(['systemctl','--user','show','rwkv-pusht-flow-v2.service','-p','ActiveState','-p','Result'],text=True)
print('ready' if set(state.splitlines())=={'ActiveState=inactive','Result=success'} else 'V2 service not yet finished')
"""


def v2():
    if PARALLEL:
        text = sp.check_output([sys.executable, "-B", "-c", REMOTE_CHECK],
                               text=True, timeout=18).strip()
        return None if text == "ready" else text or "unverified V2"
    if not PEER:
        return "missing V2 peer"
    text = sp.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", PEER, "python3 -"],
        input=REMOTE_CHECK,
        text=True,
        timeout=18,
    ).strip()
    return None if text == "ready" else text or "unverified V2"


def length():
    if not (PREV / "complete.json").is_file():
        return "waiting for length evaluation"
    proof = read(PREV / "complete.json")
    assert proof["models"] == 9 and proof["sim_steps"] == 256 and proof["steps_per_run"] == 1170
    for k in [8, 16]:
        assert read(PREV / f"cap{k}/progress.json")["step"] == 1170
    assert (PREV / "pairing.json").stat().st_size and (
        PREV / "evaluation/paired.csv"
    ).stat().st_size
    assert read(PREV / "evaluation/progress.json")["models"] == 9
    state = sp.check_output(
        [
            "systemctl",
            "--user",
            "show",
            "rwkv-length-pusht.service",
            "-p",
            "ActiveState",
            "-p",
            "Result",
        ],
        text=True,
        timeout=10,
    )
    if set(state.splitlines()) != {"ActiveState=inactive", "Result=success"}:
        return "length service not yet finished"


def source():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob("*.py"))}


def query(kind, columns):
    return sp.check_output(
        ["nvidia-smi", "-i", "3", f"--query-{kind}={columns}", "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    ).strip()


def independent_gpu():
    if query("compute-apps", "pid"):
        return "GPU3 occupied"
    name, uuid, free, util = [v.strip() for v in query(
        "gpu", "name,uuid,memory.free,utilization.gpu"
    ).split(",")]
    if "RTX 4090" not in name or not uuid.startswith("GPU-"):
        return "unexpected GPU3 device"
    if int(free) < 21500 or int(util) > 10 or shutil.disk_usage(ROOT).free < 35 * 2**30:
        return "GPU3 load, memory or disk check pending"
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", uuid):
        return "device UUID mismatch"
    return None


def ready():
    waiting = []
    if MIRROR.exists():
        return "remote assignment, local training disabled"
    for check in ([v2] if PARALLEL else [length, v2]):
        try:
            reason = check()
            if reason:
                waiting.append(reason)
        except (OSError, sp.SubprocessError, ValueError, KeyError, AssertionError) as exc:
            waiting.append(f"{check.__name__} check failed ({type(exc).__name__})")
    if not (BANK / "complete.json").exists():
        waiting.append("waiting for simulator bank")
    if (
        (BANK / "complete.json").exists()
        and (ROOT / "results/cpu.json").exists()
        and read(ROOT / "results/cpu.json")["bank"]
        != hashlib.sha256((BANK / "complete.json").read_bytes()).hexdigest()
    ):
        waiting.append("bank differs from CPU acceptance")
    if (
        not (ROOT / "results/cpu.json").exists()
        or read(ROOT / "results/cpu.json")["code"] != source()
    ):
        waiting.append("need matching CPU tests")
    if waiting:
        return ", ".join(waiting)
    return independent_gpu() if PARALLEL else idle()


def guard():
    assert __debug__
    if PARALLEL:
        assert os.environ["CUDA_VISIBLE_DEVICES"] == query("gpu", "uuid")
        assert os.path.samefile(int(os.environ["DEVICE_FD"]), DEVICE_LOCK)
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert os.path.samefile(int(os.environ["LONG_FD"]), LOCK)
    reason = ready()
    if reason:
        raise RuntimeError(reason)


def announce(stage):
    write(LOG / "queue.json", dict(time=time.time(), stage=stage, pid=os.getpid()))
    print(time.ctime(), stage, flush=True)


def plot(script):
    sp.run(
        [ROOT.parent / ".plotenv/bin/python", "-B", ROOT / script],
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        check=True,
    )


def run():
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ("" if PARALLEL else "0")
    if MIRROR.exists():
        raise RuntimeError("remote assignment, local training disabled")
    if (RUN / "complete.json").is_file():
        return
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if why := ready():
                announce(why)
                time.sleep(20 if PARALLEL else 75)
                continue
            time.sleep(12)
            if not ready():
                break
        fd = lock.fileno()
        fds = (fd,)
        if PARALLEL:
            DEVICE_LOCK.parent.mkdir(exist_ok=True)
            lease = DEVICE_LOCK.open("a")
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fds += (lease.fileno(),)
            os.environ["DEVICE_FD"] = str(lease.fileno())
            os.environ["CUDA_VISIBLE_DEVICES"] = query("gpu", "uuid")
        announce("GPU acceptance followed by paired training and evaluation")
        child = sp.Popen(
            [sys.executable, "-B", "-u", "run_long.py"],
            pass_fds=fds,
            env=dict(os.environ, LONG_FD=str(fd)),
        )
        while child.poll() is None:
            try:
                child.wait(180)
            except sp.TimeoutExpired:
                if (RUN / "progress.json").exists():
                    try:
                        plot("plot_training.py")
                    except sp.CalledProcessError:
                        print("plot pending", flush=True)
        if child.returncode:
            raise RuntimeError("trainer failed, see service log")
        plot("plot_training.py")
        plot("long_report.py")
        assert read(RUN / "train_complete.json")["steps"] == 264
        assert read(RUN / "evaluation/progress.json") == dict(stage="scored", models=9)
        for k in ("controllers", "distant"):
            assert read(RUN / f"evaluation/{k}.json")["n"] == 111
        assert (RUN / "evaluation/paired.csv").stat().st_size > 1000
        write(
            RUN / "complete.json",
            dict(
                time=time.time(),
                stages=[64, 128, 256],
                steps=264,
                evaluation=512,
                models=9,
                closed=111,
            ),
        )
        announce("complete")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        print(ready() or "ready")
    else:
        run()
