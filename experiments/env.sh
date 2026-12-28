# Source in Bash from the checkout root, with your Python environment activated.
export PUSHT_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH" TORCH_EXTENSIONS_DIR="$PUSHT_HOME/build"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}" MAX_JOBS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export PYTHONPATH="$PUSHT_HOME:$PUSHT_HOME/..:$PUSHT_HOME/../src:$PUSHT_HOME/phase2/.deps:$PUSHT_HOME/intact/upstream/src/model"
for module in phase2 stateful_cuda trajectory intact4 hybrid diagnostics ablation length; do
    export PYTHONPATH="$PUSHT_HOME/$module:$PYTHONPATH"
    [[ "$module" == "${1:-hybrid}" ]] && break
done
case "${1:-hybrid}" in
    length) export PYTHONPATH="$PUSHT_HOME/length:$PUSHT_HOME/hybrid:$PYTHONPATH" ;;
    ablation) export PYTHONPATH="$PUSHT_HOME/ablation:$PUSHT_HOME/hybrid:$PYTHONPATH" ;;
    hybrid|intact4|diagnostics|stateful_cuda|phase2|trajectory) ;;
    *) echo 'Unknown experiment' >&2; return 1 ;;
esac
cd "$PUSHT_HOME/${1:-hybrid}" || return 1
mkdir -p logs results runs "$PUSHT_HOME/logs" "$PUSHT_HOME/build"
