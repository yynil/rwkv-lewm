#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${RGB_OUT:?RGB source}" "${MV_OUT:?multiview source}" "${LENS_OUT:?mixed JEPA checkpoint}" "${RANGE_OUT:?new private output}"
s="$PWD/camera_distance"
m="$PWD/multiview_jepa"
l="$LENS_OUT"
o="$RANGE_OUT"
b="$l/mix"
mkdir -p "$o"
export PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$s:$PWD/validated_lens:$m:$PWD/rgb_student:$PWD:$PWD/../opencv_rules:${PYTHONPATH:-}"
export PUSHT_STUDIO="$RGB_OUT/studio.so"
python -Bu "$s/distance.py" "$b" "$o/rules" --rules
python -Bu "$s/rails_scale.py" "$o/rails"
python -Bu "$s/distance.py" "$b" "$o/hold-rules" --rules --first 54000000 --n 500 --modes flat100 flat090 flat125
python -Bu "$s/rails_scale.py" "$o/hold-rails" --first 54000000 --n 500 --modes flat100 flat090 flat125
python -Bu "$s/fit_range.py" "$b/last.pt" "$MV_OUT/branch.npz" "$RGB_OUT/clips.npz" "$o/data" "$o/model"
python -Bu "$m/jeplan.py" "$o/model" "$o/after" --build
for x in before after; do
    model="$b"
    if [[ "$x" == after ]];then model="$o/model";fi
    python -Bu "$s/distance.py" "$model" "$o/$x"
    python -Bu "$s/distance.py" "$model" "$o/$x" --first 53000000 --n 500 --modes locked travel
    python -Bu "$s/distance.py" "$model" "$o/hold-$x" --first 54000000 --n 500 --modes flat100 flat090 flat125
    python -Bu "$s/passive.py" "$model" "$RGB_OUT/clips.npz" "$o/$x/probe.json"
done
python -Bu "$m/paired.py" "$o/model" "$o/guard" --first 51000000 --n 500 --planner late --modes mix_two
python -Bu "$m/jeplan.py" "$o/model" "$o/guard" --first 51000000 --n 500 --planner late --modes stock
python -Bu "$s/report_range.py" "$o" "$l"
