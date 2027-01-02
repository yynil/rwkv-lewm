#!/usr/bin/env bash
# Run from contact_jepa after rgb_student/reproduce.sh. Supply separate private output.
set -euo pipefail
umask 077
: "${RGB_OUT:?prior colour-randomized run}" "${SCRATCH:?prior Hybrid reference}" "${MV_OUT:?new output directory}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
s="$PWD/multiview_jepa"
r="$RGB_OUT"
o="$MV_OUT"
t="$o/tests"
b="$r/styled/last.pt"
export PYTHONPATH="$s:$PWD/rgb_student:$PWD:$PWD/../opencv_rules:${PYTHONPATH:-}"
export PUSHT_STUDIO="$r/studio.so"
test -s "$PUSHT_STUDIO" && test -s "$b"
mkdir -p "$t"
for spec in multiview/46000002 replay/46000272 textures/48000000; do
    file="${spec%/*}"
    group=video
    flags=()
    if [[ "$file" = textures ]]; then group=styled; flags=(--styled); fi
    if [[ ! -e "$r/$file.mp4" && ! -e "$r/$file.json" ]]; then
        python -Bu rgb_student/demo.py "$r/$group/encoder.pt" "$SCRATCH" "$r/$file.mp4" --seed "${spec#*/}" "${flags[@]}"
    fi
done
python -Bu "$s/audit.py" "$r" "$SCRATCH" "$o/audit.json"
if [[ ! -e "$o/branch.npz" ]]; then python -Bu "$s/branches.py" "$o/branch.npz"; fi
if [[ ! -e "$o/views.pt" ]]; then
    python -Bu "$s/cache_views.py" "$r/clips.npz" "$o/branch.npz" "$b" "$o/views.pt"
fi
for name in direct ordinary regroup; do
    flags=()
    if [[ "$name" = ordinary ]]; then flags=(--control); fi
    if [[ "$name" = regroup ]]; then flags=(--regroup); fi
    python -Bu "$s/train_dynamics.py" "$b" "$o/views.pt" "$o/$name" "${flags[@]}"
done
for name in multi wide; do
    flags=()
    if [[ "$name" = wide ]]; then flags=(--wide); fi
    python -Bu "$s/train_views.py" "$o/direct/last.pt" "$o/views.pt" "$o/branch.npz" "$r/clips.npz" "$r/data" "$o/$name" "${flags[@]}"
done
for name in direct ordinary regroup multi; do
    python -Bu "$s/score.py" "$o/$name/last.pt" "$r/clips.npz" "$SCRATCH" "$o/$name/physics.json"
done
python -Bu "$s/physical_pair.py" "$o" "$r/clips.npz"
python -Bu "$s/twins.py" "$b" "$o"
for name in direct ordinary multi wide; do
    python -Bu "$s/jeplan.py" "$o/$name" "$t/$name" --build
done
for name in direct ordinary; do
    python -Bu "$s/jeplan.py" "$o/$name" "$t/$name"
done
python -Bu "$s/rule_baseline.py" "$t/rules.json"
python -Bu "$s/rule_baseline.py" "$t/new-rules.json" --first 51000000 --n 500
function native_run() {
    python -Bu "$s/jeplan.py" "$o/$1" "$t/$2" --first "$3" --n "$4" --planner "$5" --modes stock
}
native_run direct direct1k 49000000 1000 online
native_run direct direct-late1k 49000000 1000 late
native_run multi multi-native 49000000 1000 late
native_run multi new-native 51000000 500 late
native_run wide wide-native 51000000 500 late
function views_run() {
    local model=$1 panel=$2 first=$3 count=$4 mode=$5
    shift 5
    python -Bu "$s/paired.py" "$o/$model" "$t/$panel" --first "$first" --n "$count" --planner "$mode" "$@"
}
views_run multi dual 50000000 100 late
views_run multi single1k 50000000 1000 late --modes mix_one moving_one
views_run multi dual1k 50000000 1000 late --modes mix_two moving_two
for mode in table shuffle; do
    views_run multi "$mode" 50000000 100 "$mode" --modes mix_two
done
scenes=(unseen_two mix_two moving_two)
views_run wide widedev 50000000 100 late --modes "${scenes[@]}"
views_run multi fresh 51000000 500 late --modes "${scenes[@]}"
views_run wide fresh-wide 51000000 500 late --modes "${scenes[@]}"
views_run wide fresh-table 51000000 500 table --modes "${scenes[@]}"
python -Bu "$s/show.py" "$o/multi" "$o/dual.mp4"
python -Bu "$s/show.py" "$o/wide" "$o/steep.mp4" --clips 51000000/unseen/0 51000006/unseen/0
python -Bu "$s/collect.py" "$o" "$r"
