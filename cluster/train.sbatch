#!/usr/bin/env bash
#SBATCH --job-name=pump-train
#SBATCH --partition=cpu-galvani
#SBATCH --array=0-3%4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=06:00:00
set -euo pipefail
umask 077
scontrol show job "$SLURM_JOB_ID"
pwd
models=(catboost random_forest xgboost lightgbm)
python_bin=$1
data=$2
shift 2
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" "$python_bin" -u -B -m pump train --data "$data" --run "$PWD" \
    --model "${models[$SLURM_ARRAY_TASK_ID]}" --threads "$SLURM_CPUS_PER_TASK" "$@"
