#!/usr/bin/env bash
# Isolate PushT dependencies from training and other renderer versions.
set -euo pipefail
if [[ $# != 1 || -e "$1" || -L "$1" ]]; then
    echo 'Usage: bash setup_lerobot.sh NEW_DIRECTORY' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "$1"
dest=$(cd "$1" && pwd)
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
if [[ -n "${LEROBOT_PYTHON:-}" ]]; then
    # Read-only base with the evaluation and dataset extras already installed.
    python=$("$LEROBOT_PYTHON" -B -c 'import sys; print(sys.executable)')
else
    rev=9f4476652dc4371618fcbe1607620e2e3b9e46a2
    archive="$dest/lerobot.tar.gz"
    curl -fLsS --retry 3 "https://codeload.github.com/huggingface/lerobot/tar.gz/$rev" -o "$archive"
    echo "fd0c07062334ef43d6d609037b254155628d93e639a48ff9b66d0202bb10ccf9  $archive" | sha256sum -c -
    tar -xzf "$archive" -C "$dest"
    uv venv --python 3.12 "$dest/venv"
    python="$dest/venv/bin/python"
    uv pip install --python "$python" --torch-backend=cpu \
        "$dest/lerobot-$rev[dataset,evaluation]" torch==2.15.0 torchvision==0.29.2 \
        numpy==2.5.5 gymnasium==1.4.0 opencv-python-headless==4.14.0.94
fi
"$python" -B - <<'PY'
import sys,platform,importlib.metadata
assert sys.version_info[:2] == (3, 12) and platform.machine()=="x86_64" and sys.platform=="linux"
assert importlib.metadata.version("lerobot")=="0.7.2"
from lerobot.scripts.lerobot_eval import eval_policy
PY
# Gym PushT requests pygame and OpenCV. The tested LeRobot stack provides
# those modules through pygame-ce and opencv-python-headless respectively.
source_flags=()
if [[ -n "${SIM_WHEELS:-}" ]]; then
    source_flags=(--offline --no-index --find-links "$SIM_WHEELS")
fi
uv pip install "${source_flags[@]}" --python "$python" --only-binary :all: --no-deps --require-hashes \
    --target "$dest/sim" --link-mode copy -r "$here/requirements-sim.txt"
{
    echo '#!/usr/bin/env bash'
    echo 'set -eu'
    printf 'export PYTHONPATH=%q\n' "$dest/sim"
    echo 'export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1'
    printf 'exec %q -B "$@"\n' "$python"
} > "$dest/run"
chmod 700 "$dest/run"
echo "Run from the rules directory with bash \"$dest/run\" run_lerobot.py --out output --panels dev"
