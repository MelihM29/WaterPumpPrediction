#!/usr/bin/env bash
# Run from the checkout on the Galvani login node. All Python runs on compute nodes.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${WORK:?Set WORK on Galvani first}"
python_bin=${PUMP_PYTHON:-"$WORK/.conda/waterpump/bin/python"}
data=${PUMP_DATA:-"$WORK/waterpump/data"}
if [[ ! -x "$python_bin" || "$python_bin" != /* || "$data" != /* ]]; then
    echo "Check PUMP_PYTHON (absolute path to executable) and PUMP_DATA (absolute directory)" >&2
    exit 1
fi
for file in 4910797b-ee55-40a7-8668-10efd5c1b960.csv 0bf8bc6e-30d0-4c50-956a-603fc693d966.csv; do
    [[ -r "$data/$file" ]] || { echo "Missing $data/$file" >&2; exit 1; }
done
mkdir -p "$WORK/waterpump/runs"
run=$(mktemp -d "$WORK/waterpump/runs/$(date +%Y%m%d-%H%M%S)-XXXXXX")
mkdir "$run"/{logs,pump}
# Jobs queued for later must use the same code, even after a git pull.
cp pump/*.py "$run/pump/"
cp requirements.txt cluster/*.sbatch "$run/"
printf 'Run: %s\n' "$run"
settings=(--parsable --chdir="$run")
array=$(sbatch "${settings[@]}" --output="$run/logs/%A_%a.out" --error="$run/logs/%A_%a.err" \
    "$run/train.sbatch" "$python_bin" "$data" "$@")
array=${array%%;*}
echo "Training array: $array"
compare=$(sbatch "${settings[@]}" --dependency="afterok:$array" --kill-on-invalid-dep=yes \
    --output="$run/logs/compare-%j.out" --error="$run/logs/compare-%j.err" \
    "$run/compare.sbatch" "$python_bin")
echo "Comparison job: $compare"
echo "Result: $run/comparison.csv"
