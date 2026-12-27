#!/usr/bin/env bash
#SBATCH --job-name=pump-compare
#SBATCH --partition=cpu-galvani
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -euo pipefail
umask 077
scontrol show job "$SLURM_JOB_ID"
pwd
srun "$1" -u -B -m pump compare --run "$PWD"
