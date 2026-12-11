#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=2-23:00:00
#SBATCH --job-name=fixed-core-gpu
#SBATCH --output=./logs/log-%x_%j.out
#SBATCH --error=./logs/log-%x_%j.err

set -euo pipefail
cd "${OPTOLLAMA_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
dataset="${1:?Pass the finalized dataset directory}"
run="${2:?Pass a training output directory}"
shift 2
python="${OPTOLLAMA_PYTHON:-$HOME/.venv/optollama/bin/python}"
test -s "$dataset/manifest.json"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1

srun --kill-on-bad-exit=1 --cpu-bind=none "$python" -u scripts/train_fixed_core_shards.py train \
    --data "$dataset" --out "$run" --device cuda --threads "${SLURM_CPUS_PER_TASK:-8}" "$@"
