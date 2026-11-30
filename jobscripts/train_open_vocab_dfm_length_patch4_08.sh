#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --constraint=H200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=2-23:59:00
#SBATCH --job-name=dfm-length-patch4-08
#SBATCH --output=./logs/log-%x_%j.out
#SBATCH --error=./logs/log-%x_%j.err

set -euo pipefail

ROOT=/scratch/htc/jschaibl/repos/OptoLlama
VENV_PY="$HOME/.venv/optollama/bin/python"
CONFIG="$ROOT/configs/depth_field_open_vocab_dfm_length_patch4_08.yaml"
OUT="${OPTOLLAMA_DATA_PATH:-$ROOT/data}/output_DF_OPEN_VOCAB_DFM_LENGTH_PATCH4_08"

cd "$ROOT"
if [[ $# -eq 0 ]]; then
    if [[ -d "$OUT" && -n "$(ls -A "$OUT")" ]]; then
        echo "Run directory is nonempty: $OUT. Supply --resume CHECKPOINT to continue." >&2
        exit 1
    fi
elif [[ $# -eq 1 && $1 == --memory-check ]]; then
    set -- --check-depth-memory
elif [[ $# -ne 2 || $1 != --resume || ! -s $2 ]]; then
    echo "Usage: sbatch $0 [--memory-check | --resume CHECKPOINT]" >&2
    exit 2
fi

unset RDZV_ENDPOINT RDZV_ID RDZV_BACKEND
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="$((29500 + SLURM_JOB_ID % 1000))"
export OPTOLLAMA_DDP_TIMEOUT_MINUTES=20
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT SLURM_NTASKS=$SLURM_NTASKS"
"$VENV_PY" -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'

nvidia-smi --loop=30 --format=csv,noheader,nounits \
    --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total \
    >> "./logs/log-${SLURM_JOB_NAME}_${SLURM_JOB_ID}.smi.log" &
telemetry_pid=$!
trap 'kill "$telemetry_pid" 2>/dev/null || true' EXIT

srun --export=ALL --cpu-bind=none --kill-on-bad-exit=1 \
    "$VENV_PY" -u "$ROOT/scripts/train_open_vocab_depth_field.py" --config "$CONFIG" "$@"
