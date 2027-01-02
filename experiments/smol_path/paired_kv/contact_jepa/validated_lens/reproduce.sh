#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${RGB_OUT:?RGB source}" "${MV_OUT:?multiview source}" "${LENS_OUT:?new private output}"
s="$PWD/validated_lens"
m="$PWD/multiview_jepa"
o="$LENS_OUT"
v="$MV_OUT"
export PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$s:$m:$PWD/rgb_student:$PWD:$PWD/../opencv_rules:${PYTHONPATH:-}"
export PUSHT_STUDIO="$RGB_OUT/studio.so"
t="$o/tests"
b="$v/wide/last.pt"
mkdir -p "$t"
python -Bu "$s/optics.py"
python -Bu "$s/bench.py" "$v/wide" "$t/base"
for name in clean mix; do
    if [[ "$name" == clean ]];then
        prep=curate; cache=data; replay=prior; run=clean; raw=native; clip=twins; suffix=''
    else
        prep=balanced; cache=balanced; replay=mixed; run=balanced; raw=balanced-native; clip=turns_mix; suffix=_mix
    fi
    if [[ ! -s "$o/$cache/accepted.json" ]];then
        python -Bu "$s/$prep.py" "$b" "$v/branch.npz" "$RGB_OUT/clips.npz" "$o/$cache"
    fi
    python -Bu "$s/tune.py" "$b" "$o/$cache" "$o/$name"
    python -Bu "$m/jeplan.py" "$o/$name" "$t/$run" --build
    python -Bu "$m/paired.py" "$o/$name" "$t/$replay" --first 51000000 --n 500 --planner late --modes unseen_two mix_two moving_two
    python -Bu "$s/bench.py" "$o/$name" "$t/$run"
    python -Bu "$m/jeplan.py" "$o/$name" "$t/$raw" --first 51000000 --n 500 --planner late --modes stock
    python -Bu "$m/jeplan.py" "$o/$name" "$t/${raw}1k" --first 49000000 --n 1000 --planner late --modes stock
    python -Bu "$s/predict_probe.py" "$o/$name/last.pt" "$RGB_OUT/clips.npz" "$o/physics${suffix}.json"
    python -Bu "$s/turns.py" "$o/$name/last.pt" "$o/$clip.mp4"
done
python -Bu "$m/show.py" "$o/clean" "$o/retake.mp4" --clips 51000006/unseen/0 51000250/unseen/0
python -Bu "$s/summary_lens.py" "$o" "$v"
