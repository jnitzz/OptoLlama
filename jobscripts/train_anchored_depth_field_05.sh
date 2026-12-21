#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --constraint=H200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=2-23:00:00
#SBATCH --job-name=anchor05
#SBATCH --output=./logs/log-%x_%j.out
#SBATCH --error=./logs/log-%x_%j.err

set -euo pipefail
cd "${OPTOLLAMA_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
dataset="$base/anchored_design_5m_v4"
out="$base/output_ANCHORED_DEPTH_FIELD_05"
python="${OPTOLLAMA_PYTHON:-$HOME/.venv/optollama/bin/python}"
case "${1:-}" in
    fork)   input=(--fork-from "$base/output_ANCHORED_DEPTH_FIELD_04/epoch-0001.pt") ;;
    resume) input=(--resume "$out/progress.pt") ;;
    *) echo "Usage: sbatch $0 fork|resume STOP_EPOCH" >&2; exit 2 ;;
esac
stop="${2:?Specify an absolute stop epoch (2-10)}"
for file in "$dataset/manifest.json" "${input[1]}"; do
    [[ -s "$file" ]] || { echo "Missing file: $file" >&2; exit 1; }
done
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1
srun --kill-on-bad-exit=1 --cpu-bind=none "$python" -u -m scripts.anchored_design train \
    --config configs/anchored_depth_field_05.yaml --data "$dataset" --out "$out" \
    --device cuda --epochs "$stop" --batch-size 16 --save-every 1000 "${input[@]}"
