#!/bin/bash
# Login-node launcher. A plan alone submits no jobs.
set -euo pipefail
cd "${OPTOLLAMA_ROOT:-$PWD}"
base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
dataset="$base/anchored_design_5m_v4"
out="$base/output_ANCHORED_DEPTH_FIELD_04"
job=jobscripts/train_anchored_depth_field_04.sh
case "${1:-plan}" in
    plan|generate)
        export ANCHORED_PROFILE=04 TRAIN_ROWS=5000000 VAL_ROWS=10240 ROWS_PER_TASK=6400
        args=("$dataset")
        if [[ "${1:-plan}" == generate ]]; then args+=(--submit); fi
        exec bash jobscripts/submit_anchored_design_03.sh "${args[@]}"
        ;;
    train|resume)
        mkdir -p logs
        python="${OPTOLLAMA_PYTHON:-$HOME/.venv/optollama/bin/python}"
        "$python" -c 'import json,sys
if json.load(open(sys.argv[1]))["rows"] != {"train":5000000,"val":10240}:
    raise SystemExit("Expected the complete Anchored 04 dataset")' "$dataset/manifest.json"
        start=1
        if [[ "$1" == resume ]]; then
            start=$("$python" -c 'import torch,sys
s=torch.load(sys.argv[1],map_location="meta",weights_only=True)
print(s["epoch"]+1)' "$out/progress.pt")
        elif [[ -e "$out/progress.pt" ]]; then
            echo "Training already started. Use resume after any active jobs have stopped." >&2
            exit 1
        fi
        # A separate allocation per epoch keeps the 10-epoch schedule inside site time limits.
        dep=()
        for ((epoch=start; epoch<=10; epoch++)); do
            args=(--epochs "$epoch")
            if [[ "$1" == resume || "$epoch" -gt 1 ]]; then
                args+=(--resume "$out/progress.pt")
            fi
            id=$(sbatch --parsable "${dep[@]}" --job-name="anchor04-e$epoch" "$job" "$dataset" "$out" "${args[@]}")
            echo "Epoch $epoch: $id"
            dep=("--dependency=afterok:${id%%;*}")
        done
        ;;
    *) echo "Usage: bash $0 plan|generate|train|resume" >&2; exit 2 ;;
esac
