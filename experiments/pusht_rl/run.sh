#!/usr/bin/env bash
set -euo pipefail
cd "${LEWM_ROOT:?set LEWM_ROOT to base checkout}"
if [[ -f local3090/length/env.sh ]]; then
    source local3090/length/env.sh
else
    export PATH="$PWD/.venv/bin:$PATH"
    source experiments/length/env.sh
fi
cd "${RL_HOME:?set RL_HOME to separate experiment directory}"
export PYTHONPATH="$RL_HOME/deps:$PYTHONPATH" SDL_AUDIODRIVER=dummy
exec nice -n 12 python -B -u "$@"
