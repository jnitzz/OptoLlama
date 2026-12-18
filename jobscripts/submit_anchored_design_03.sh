#!/bin/bash
# Run from a login shell at the repo root, not via sbatch.
set -euo pipefail
cd "${OPTOLLAMA_ROOT:-$PWD}"
base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
dataset="${1:-$base/anchored_design_1m_v3}"
python="${OPTOLLAMA_PYTHON:-$HOME/.venv/optollama/bin/python}"
partition="${CPU_PARTITION:-big}"
parallel="${MAX_PARALLEL:-32}"
worker=jobscripts/prepare_anchored_design_shards.sh
if [[ $# -gt 2 || ( -n "${2:-}" && "$2" != --submit ) ]]; then
    echo "Usage: bash $0 [dataset-directory [--submit]]" >&2
    exit 2
fi
test -r "$worker"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python" -c 'import tmm, torch, safetensors, scipy'
"$python" -m scripts.prepare_anchored_design_shards plan \
    --config configs/anchored_depth_field_03.yaml --out "$dataset" \
    --materials-dir "$base/materials" --train-rows "${TRAIN_ROWS:-1000000}" \
    --val-rows "${VAL_ROWS:-10240}" --rows-per-task "${ROWS_PER_TASK:-2500}"
echo "Dataset: $dataset"
if [[ "${2:-}" != --submit ]]; then
    echo "Plan only. Pass the dataset directory and --submit to enqueue the CPU array."
    exit 0
fi
if [[ -f "$dataset/manifest.json" ]]; then
    echo "Already finalized; no jobs submitted."
    exit 0
fi
mkdir -p logs
last=$("$python" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["tasks"]) - 1)' "$dataset/plan.json")
array=$(sbatch --parsable --partition="$partition" --array="0-$last%$parallel" \
    --job-name=anchor03-cpu "$worker" "$dataset")
echo "CPU array: $array"
ready=$(sbatch --parsable --partition="$partition" --dependency="afterok:${array%%;*}" \
    --job-name=anchor03-ready "$worker" "$dataset" --finalize)
echo "Finalize: $ready (no GPU training submitted)"
