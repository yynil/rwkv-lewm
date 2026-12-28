#!/usr/bin/env bash
# Pull only committed metrics. The authoritative checkpoint stays on the training host.
set -euo pipefail
cd "$(dirname "$0")"
: "${CURRICULUM_PEER:?private SSH target required}"
[[ "$CURRICULUM_PEER" =~ ^[A-Za-z0-9_][A-Za-z0-9_.@-]*$ && -f runs/remote-assigned.json ]]
exec 9>logs/mirror.lock
flock -n 9
target="projects/rwkv-lewm/experiments/curriculum"
snapshot=$(mktemp -d ./logs/collect.XXXXXXXX)
trap 'rm -rf -- "$snapshot"' EXIT
ssh -o BatchMode=yes -o ConnectTimeout=6 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 \
    "$CURRICULUM_PEER" "cd $target && python3 -B -" >"$snapshot/status.json" <<'PY'
import json, zipfile, pickletools, subprocess
from pathlib import Path
def read(path):
    return json.loads(Path(path).read_text())
report = read("logs/queue.json")
report["service"] = subprocess.check_output(
    ["systemctl","--user","show","rwkv-curriculum-4090.service","-p","ActiveState","--value"],
    text=True, timeout=10).strip()
p = Path("runs/paired")
if (p/"progress.json").is_file():
    progress = read(p/"progress.json")
    with zipfile.ZipFile(p/"last.pt") as z:
        blob = z.read(next(k for k in z.namelist() if k.endswith("/data.pkl")))
    cursor = {}
    collect = False
    for op, arg, _ in pickletools.genops(blob):
        if arg=="progress":
            collect = True
        elif collect:
            if op.name=="BINUNICODE":
                key = arg
            if op.name in ("BININT","BININT1","BININT2"):
                cursor[key] = arg
            if op.name=="SETITEMS":
                break
    assert cursor == progress, "Retry after checkpoint rename"
    report["checkpoint"] = cursor
    report["complete"] = (p/"complete.json").is_file()
report["has_cuda"] = Path("results/cuda.json").is_file()
print(json.dumps(report, indent=2))
PY
get() {
    rsync -a --timeout=60 -e "ssh -o BatchMode=yes -o ConnectTimeout=6" "$@"
}
if grep -q '"has_cuda": true' "$snapshot/status.json"; then
    get "$CURRICULUM_PEER:$target/results/cuda.json" results/
fi
if grep -q '"checkpoint":' "$snapshot/status.json"; then
    mkdir -p runs/paired
    get --include=/train.jsonl --include=/config.json --include=/val-*.json \
        --include=/direct-*.json --include=/curves.png --include=/train_complete.json \
        --include=/evaluation/ --include='/evaluation/*.png' --include=/evaluation/paired.csv \
        --include='/evaluation/*.json' --exclude='*' \
        "$CURRICULUM_PEER:$target/runs/paired/" runs/paired/
    python3 -B - "$snapshot/status.json" <<'PY'
from pathlib import Path
import json, sys
cursor=json.loads(Path(sys.argv[1]).read_text())["checkpoint"]
p=Path("runs/paired")
if cursor["step"]:
    with (p/"train.jsonl").open() as f:
        for j in range(cursor["step"]):
            row=json.loads(next(f))
            assert row["step"]==j+1 and list(row["arms"])==["Full","RWKV","Hybrid"]
tmp=p/"progress.tmp"
tmp.write_text(json.dumps(cursor,indent=2))
tmp.replace(p/"progress.json")
PY
    if grep -q '"complete": true' "$snapshot/status.json"; then
        get "$CURRICULUM_PEER:$target/runs/paired/complete.json" runs/paired/
    fi
fi
mv "$snapshot/status.json" logs/queue.json
cat logs/queue.json
