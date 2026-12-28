# Source from checkout root
source experiments/length/env.sh
cd ../curriculum
export PYTHONPATH="$PWD:$PYTHONPATH"
mkdir -p logs runs results
