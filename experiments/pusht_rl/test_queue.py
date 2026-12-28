"""CPU-only regression for the queue transition. All artifacts are temporary."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

CODE = Path(__file__).resolve().parent


def test_handoff():
    with tempfile.TemporaryDirectory() as tmp:
        v1 = Path(tmp) / "policy"
        v2 = Path(tmp) / "policy-v2"
        for d in (v1, v2):
            (d / "code").mkdir(parents=True)
            (d / "data").mkdir()
            shutil.copyfile(CODE / "queue.sh", d / "code/queue.sh")
            (d / "code/free.sh").write_text('echo "$@" >> calls\n')
        (v1 / "first-seed-only").touch()
        env = dict(os.environ, RL_HOME=str(v1))
        for seed in ("2000", "3000", "4000"):
            for stage in ("sft.py", "learn.py"):
                subprocess.run(["bash", CODE / "free.sh", stage, seed], env=env, check=True)
        assert not (v1 / "run.lock").exists()
        subprocess.run(["bash", CODE / "queue.sh"], env=env, check=True)
        assert (v1 / "calls").read_text().splitlines() == ["sft.py 1000", "learn.py 1000"]
        run = v1 / "runs/1000"
        run.mkdir(parents=True)
        (run / "complete.json").write_text(json.dumps(dict(seed=1000, iters=96)))
        (run / "rl.json").write_text(json.dumps(dict(step=96)))
        test = dict(summary=dict(n=100), rows=[dict(seed=i) for i in range(1000, 1100)])
        (run / "test-sft.json").write_text(json.dumps(test))
        env.update(RL_HOME=str(v2), V1_HOME=str(v1))
        launch = ["bash", CODE / "after.sh"]
        (run / "test-rl.json").write_text(json.dumps(dict(test, rows=test["rows"][:-1])))
        assert subprocess.run(launch, env=env, timeout=5).returncode != 0
        assert not (v2 / "calls").exists()
        (run / "test-rl.json").write_text(json.dumps(test))
        subprocess.run(launch, env=env, check=True, timeout=5)
        expected = [f"{stage}.py {seed}" for seed in (1000, 2000, 3000, 4000)
                    for stage in ("sft", "learn")]
        assert (v2 / "calls").read_text().splitlines() == ["preflight.py cuda", *expected]


if __name__ == "__main__":
    test_handoff()
    print("Queue handoff passed")
