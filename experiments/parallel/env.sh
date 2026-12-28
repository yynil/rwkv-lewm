# From the checkout root, in an isolated process.
source experiments/length/env.sh
cd ../parallel
export PYTHONPATH="$PWD:$PWD/../ablation:$PYTHONPATH"
