#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --constraint=H200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH --job-name=stack-editor
#SBATCH --output=./logs/log-%x_%j.out
#SBATCH --error=./logs/log-%x_%j.err

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: sbatch $0 {prepare|train|test} OUT [arguments]" >&2
    exit 2
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"
PY="${OPTOLLAMA_PYTHON:-$HOME/.venv/optollama/bin/python}"
CONFIG="${OPTOLLAMA_GENERATOR_CONFIG:-configs/depth_field_open_vocab_dfm_length_patch4_08.yaml}"
export OPTOLLAMA_DATA_PATH="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
TMM_DEVICE="${OPTOLLAMA_EDITOR_TMM_DEVICE:-cpu}"
TEMPERATURE="${OPTOLLAMA_EDITOR_TEMPERATURE:-0.1}"
ACTION="$1"
OUT="$2"
shift 2

generate() {
    local split="$1" count="$2" start="$3" dest="$4"
    "$PY" -u scripts/inference_open_vocab_depth_field.py \
        --config "$CONFIG" --checkpoint "$OUT/source.pt" --weights ema \
        --split "$split" --max-samples "$count" --start-index "$start" --seed 4 \
        --batch-size 8 --mc-samples 4 --mc-batch-size 4 --steps 16 --temperature "$TEMPERATURE" \
        --thickness-mode predicted --query-mode full --full-grid-metrics \
        --device cuda --tmm-device "$TMM_DEVICE" --fp32-matmul-precision high \
        --record-all-fields --record-spectra --save-every 64 --save "$dest"
}

case "$ACTION" in
    prepare)
        if [[ $# -ne 3 || ! -s "$1" ]]; then
            echo "prepare OUT GENERATOR_CHECKPOINT NUM_TRAIN_TARGETS START_INDEX" >&2
            exit 2
        fi
        mkdir "$OUT"
        # Pin the source for every split and keep rolling Run 08/09 files read-only.
        cp -- "$1" "$OUT/source.pt"
        generate train "$2" "$3" "$OUT/train-proposals.json"
        "$PY" -u scripts/stack_editor.py label --config "$CONFIG" \
            --proposals "$OUT/train-proposals.json" --output "$OUT/train-labels.json" --tmm-device "$TMM_DEVICE"
        ;;
    train)
        if [[ ! -s "$OUT/train-labels.json" ]]; then
            echo "Missing teacher labels. Run prepare first." >&2
            exit 2
        fi
        "$PY" -u scripts/stack_editor.py train --config "$CONFIG" \
            --labels "$OUT/train-labels.json" --output "$OUT/editor" --device cuda --epochs "${1:-12}"
        ;;
    test)
        if [[ ! -s "$OUT/editor/editor-best.pt" ]]; then
            echo "Missing editor checkpoint. Run train first." >&2
            exit 2
        fi
        count="${1:-512}"
        result="$OUT/test-$count-$(date +%y%m%d-%H%M%S)"
        mkdir "$result"
        generate test "$count" 0 "$result/proposals.json"
        "$PY" -u scripts/stack_editor.py evaluate --config "$CONFIG" \
            --checkpoint "$OUT/editor/editor-best.pt" --proposals "$result/proposals.json" \
            --output "$result/editor-results.json" --device cuda --tmm-device "$TMM_DEVICE"
        ;;
    *)
        echo "Unknown stage: $ACTION" >&2
        exit 2
        ;;
esac
