#!/usr/bin/env bash
# Start inside contact_jepa after following INITIALIZATION.md. Keep output private.
set -eu -o pipefail
umask 077
: "${ARCHIVE:?archived rollout directory}" "${SCRATCH:?contact checkpoint directory}" "${RGB_OUT:?new output directory}"
export PYTHONPATH="$PWD:$PWD/../opencv_rules:${PYTHONPATH:-}"
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
s="$PWD/rgb_student"
o="$RGB_OUT"
mkdir -p "$o"
export PUSHT_STUDIO="$o/studio.so"
nvcc -O3 -arch=sm_86 --use_fast_math -Xcompiler -fPIC -shared "$s/studio.cu" -o "$PUSHT_STUDIO"
python -Bu "$s/teacher.py" "$ARCHIVE" "$o/data"
python -Bu "$s/clips.py" "$ARCHIVE" "$o/data" "$o/clips.npz"
python -Bu "$s/train_view.py" "$o/data" "$o/run"
python -Bu "$s/fit_rgb.py" "$o/data" "$o/run"
python -Bu "$s/fit_rgb.py" "$o/data" "$o/run2" --adapt "$o/run/last.pt" --epochs 3
python -Bu "$s/train_view.py" "$o/data" "$o/run3" --wide
python -Bu "$s/fit_rgb.py" "$o/data" "$o/run3" --adapt "$o/run2/last.pt" --wide --epochs 4
python -Bu "$s/video_view.py" "$o/clips.npz" "$o/run3/encoder.pt" "$o/video"
python -Bu "$s/video_fit.py" "$o/clips.npz" "$o/run3/last.pt" "$o/video"
for name in control joint styled; do
    flags=()
    if [[ "$name" == control ]]; then flags=(--control); fi
    if [[ "$name" == styled ]]; then flags=(--styled); fi
    python -Bu "$s/video_fit.py" "$o/clips.npz" "$o/video/last.pt" "$o/$name" --replay "$o/data" --epochs 2 --bs 96 "${flags[@]}"
done
for name in video joint styled; do
    python -Bu "$s/video_check.py" "$o/clips.npz" "$o/$name" "$SCRATCH"
    if [[ "$name" != video ]]; then
        for look in mix novel; do
            python -Bu "$s/video_check.py" "$o/clips.npz" "$o/$name" "$SCRATCH" --appearance "$look"
        done
    fi
done
function evaluate_panel() {
    local encoder=$1 output=$2 first=$3 count=$4
    shift 4
    python -Bu "$s/eval_rgb.py" "$o/$encoder/encoder.pt" "$SCRATCH" "$o/$output" --first "$first" --n "$count" --modes "$@"
}
evaluate_panel run dev-v1 43500000 100 base mixed stock
evaluate_panel run2 dev-v2 43500000 100 stock stock_mixed
evaluate_panel run2 legacy 42000000 100 legacy_x1 legacy_x2 legacy_rot5 legacy_rot15 legacy_varied
standard=(stock stock_lighting stock_shift stock_rotation stock_tilt stock_mixed stock_oblique stock_steep stock_beyond stock_stress)
evaluate_panel run2 formal 44000000 100 "${standard[@]}" base mixed
evaluate_panel run2 formal1k 44000000 1000 stock_mixed stock
evaluate_panel run2 paired-v2 45000000 100 "${standard[@]}"
evaluate_panel run3 paired-v3 45000000 100 "${standard[@]}" base mixed
evaluate_panel run3 wide1k 45000000 1000 stock_steep stock_mixed stock
evaluate_panel run3 transfer 46000000 100 video_moving video_pinhole
evaluate_panel video video100 46000000 100 video_moving video_pinhole video_barrel video_cushion video_goal video_unseen stock stock_mixed
evaluate_panel video video1k 46000000 1000 video_moving
compare=(stock_mixed video_moving video_cushion video_unseen)
evaluate_panel video paired-v4 47000000 100 "${compare[@]}"
evaluate_panel control paired-control 47000000 100 "${compare[@]}"
evaluate_panel joint paired-v5 47000000 100 "${compare[@]}" stock stock_lighting stock_shift stock_rotation stock_tilt stock_steep video_pinhole video_barrel video_goal
evaluate_panel joint joint1k 47000000 1000 video_moving stock_mixed
appearance=(video_mix video_warm video_cool video_background video_novel video_jpeg video_moving stock_mixed)
evaluate_panel joint style-before 48000000 100 "${appearance[@]}"
evaluate_panel styled style-after 48000000 100 "${appearance[@]}"
evaluate_panel styled style1k 48000000 1000 video_mix video_moving
evaluate_panel styled last-panel 48000000 100 stock stock_lighting stock_shift stock_rotation stock_tilt stock_steep video_pinhole video_cushion video_barrel video_unseen video_goal
evaluate_panel styled source-size 48000000 100 video_hires video_hiresjpeg
python -Bu "$s/check_codec.py" "$o/clips.npz" "$o/styled/encoder.pt"
python -Bu "$s/collect_rgb.py" "$o"
