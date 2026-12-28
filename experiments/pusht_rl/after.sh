#!/usr/bin/env bash
# V2 starts only after the fixed 100-start evaluation of V1 seed 1000.
set -euo pipefail
cd "${RL_HOME:?}"
prior="${V1_HOME:-${RL_HOME%-v2}}"
[[ "$prior" != "$RL_HOME" && -f "$prior/first-seed-only" && ! -f first-seed-only ]]
run="$prior/runs/1000"
echo "Waiting for V1 seed 1000 and its final test"
until [[ -s "$run/complete.json" ]]; do sleep 5; done
flock "$prior/queue.lock" true
python3 - "$run" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
def read(name):
    return json.loads((root / name).read_text())

receipt = read("complete.json")
if receipt["seed"] != 1000 or receipt["iters"] != 96 or read("rl.json")["step"] != 96:
    raise SystemExit("Incomplete V1 PPO run")
for name in ("test-sft.json", "test-rl.json"):
    test = read(name)
    if test["summary"]["n"] != 100 or [r["seed"] for r in test["rows"]] != list(range(1000, 1100)):
        raise SystemExit(f"Incomplete V1 evaluation in {name}")
PY
echo "V1 seed 1000 verified. Starting the independent V2 queue."
if [[ ! -s data/features.pt ]]; then bash code/free.sh preflight.py cuda; fi
exec bash code/queue.sh
