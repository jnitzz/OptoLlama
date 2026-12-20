#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --constraint=H200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=2-23:00:00
#SBATCH --job-name=anchor04
#SBATCH --output=./logs/log-%x_%j.out
#SBATCH --error=./logs/log-%x_%j.err

set -euo pipefail
cd "${OPTOLLAMA_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
dataset="${1:?Pass the finalized 5M dataset directory}"
out="${2:?Pass an output directory}"
shift 2
python="${OPTOLLAMA_PYTHON:-$HOME/.venv/optollama/bin/python}"
test -s "$dataset/manifest.json"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1
srun --kill-on-bad-exit=1 --cpu-bind=none "$python" -u -m scripts.anchored_design train \
    --config configs/anchored_depth_field_04.yaml --data "$dataset" --out "$out" \
    --device cuda --epochs 10 --batch-size 16 --save-every 1000 "$@"
