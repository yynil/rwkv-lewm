#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${RGB_OUT:?RGB source}" "${MV_OUT:?multiview source}" "${RANGE_OUT:?camera_distance output}" "${FOCUS_OUT:?new private output}"
s="$PWD/camera_focus"
o="$FOCUS_OUT"
b="$RANGE_OUT/model"
mkdir -p "$o"
export PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$s:$PWD/camera_distance:$PWD/validated_lens:$PWD/multiview_jepa:$PWD/rgb_student:$PWD:$PWD/../opencv_rules:${PYTHONPATH:-}"
export PUSHT_STUDIO="$RGB_OUT/studio.so"
export PUSHT_FOCUS="$o/opt.so"
nvcc -O3 --use_fast_math -arch=sm_86 -Xcompiler -fPIC -shared -I"$PWD/rgb_student" "$s/aperture.cu" -o "$PUSHT_FOCUS"
python -Bu "$s/camera_focus.py" "$o/test.json"
python -Bu "$s/fit_focus.py" "$b" "$MV_OUT/branch.npz" "$RGB_OUT/clips.npz" "$o"
python -Bu "$s/fixed_cv.py" "$o/hold-cv" --first 56000000 --n 500
for arm in before sharp focus; do
    m="$o/$arm"
    if [[ "$arm" == before ]];then m="$b";fi
    python -Bu "$s/focus_probe.py" "$m" "$RGB_OUT/clips.npz" "$o/passive-$arm.json"
    python -Bu "$s/focus_bench.py" "$m" "$o/hold-$arm" --first 56000000 --n 500
    python -Bu "$s/phase_focus.py" "$m" "$o/hold-$arm" "$o/phase-$arm"
    python -Bu "$s/finish_focus.py" "$m" "$o/hold-$arm" "$o/end-$arm"
done
python -Bu "$s/contact_focus.py" "$b" "$o"
python -Bu "$s/report_focus.py" "$b" "$o"
