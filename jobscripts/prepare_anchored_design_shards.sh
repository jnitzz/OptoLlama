#!/bin/bash
#SBATCH --partition=big
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --job-name=anchor-cpu
#SBATCH --output=./logs/log-%x_%A_%a.out
#SBATCH --error=./logs/log-%x_%A_%a.err

set -euo pipefail
cd "${OPTOLLAMA_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
dataset="${1:?Pass the planned dataset directory}"
shift
python="${OPTOLLAMA_PYTHON:-$HOME/.venv/optollama/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [[ "${1:-}" == "--finalize" ]]; then
    "$python" -u -m scripts.prepare_anchored_design_shards finalize --out "$dataset"
else
    "$python" -u -m scripts.prepare_anchored_design_shards task --out "$dataset" \
        --task "${SLURM_ARRAY_TASK_ID:?Submit as a job array}" --workers "${SLURM_CPUS_PER_TASK:-4}"
fi
