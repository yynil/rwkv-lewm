#!/usr/bin/env bash
set -eu
source experiments/parallel/env.sh
case "$1" in
    verify) task="controllers.py $2 8";;
    controllers) task="controllers.py $2 10";;
    smoke) task="freeze.py $2 8";;
    frozen) task="freeze.py $2 10";;
    *) exit 1 ;;
esac
exec python -u $task >"logs/$1-$2.log" 2>&1
