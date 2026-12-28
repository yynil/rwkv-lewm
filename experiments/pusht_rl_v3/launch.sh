#!/bin/bash
set -eu
cd "${LEWM_ROOT:?}"
if test -f local3090/length/env.sh;then
    source local3090/length/env.sh
else
    export PATH="$PWD/.venv/bin:$PATH"
    source experiments/length/env.sh
fi
cd "${RL_HOME:?}"
export V2_CODE="${V2_CODE:-$PWD/../pusht-hybrid-rl-v2/code}"
if test -d ../pusht_rl-v2/code; then export V2_CODE="$PWD/../pusht_rl-v2/code"; fi
export PYTHONPATH="$PWD/code:$V2_CODE:$PWD/deps:$PYTHONPATH" SDL_AUDIODRIVER=dummy
exec nice -n 12 python -B -u "$@"
