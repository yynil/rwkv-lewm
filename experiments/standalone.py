"""Run one research stage in an independent checkout, without a systemd predecessor chain."""

import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def complete(path):
    return (path / "complete.json").exists()


def run(stage):
    if stage == "diagnostics":
        import diagnose as d

        assert complete(d.OLD)
        pre = d.RUN.parent / "gpu-smoke"
        d.run(pre, "cuda", 10, True)
        assert read(pre / "complete.json")["spec"] == d.sha(pre / "spec.json")
        d.run(d.RUN, "cuda", 10, False)
    elif stage == "length":
        import handoff as h

        finished = read(h.PARENT / "complete.json")
        assert finished["epochs"] == 10 and finished["n"] == 111
        assert complete(h.PARENT / "frozen") and complete(
            ROOT / "diagnostics/runs/pusht-frozen-s3072"
        )
        assert len(read(h.RUN / "paths/manifest.json")) == 111
        assert not h.REMOTE, "standalone mode only uses the local device"
        h.release()
        for cap in (8, 16):
            subprocess.run([sys.executable, "-u", "worker.py", str(cap)], check=True)
            h.update_charts()
        subprocess.run([sys.executable, "-c", "import extrapolate; extrapolate.main()"], check=True)
        subprocess.run(
            [ROOT / ".plotenv/bin/python", "-B", "length_report.py"],
            check=True,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        )
        h.write(h.RUN / "complete.json", dict(steps_per_run=1170, models=9, sim_steps=256))
    else:
        if stage == "ablation":
            import train_abc as training
        else:
            import experiment as training
        training.main("preflight")
        training.main("train_eval")


if __name__ == "__main__":
    stage = Path.cwd().name
    if not __debug__ or stage not in {"hybrid", "ablation", "diagnostics", "length"}:
        raise SystemExit("Source the stage environment first. Python assertions are required.")
    if Path.cwd() != ROOT / stage or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise SystemExit("Expected stage directory and CUDA_VISIBLE_DEVICES=0")
    with (
        (ROOT / "logs/standalone.lock").open("a") as guard,
        Path("logs/service.lock").open("a") as lock,
    ):
        for f in (guard, lock):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip():
            raise SystemExit("GPU 0 busy")
        run(stage)
