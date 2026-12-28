"""CPU-only acceptance; keep all smoke data isolated from the GPU service."""

import os
import tempfile
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
from diagnose import run, ROOT  # noqa: E402

if __name__ == "__main__":
    out = Path(tempfile.mkdtemp(dir=ROOT / "runs", prefix="cpu-smoke-"))
    print(out)
    run(out, "cpu", 8, True)
    run(out, "cpu", 8, True)
