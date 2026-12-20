#!/bin/bash
# Run from a login shell at the repo root, not via sbatch.
set -euo pipefail
cd "${OPTOLLAMA_ROOT:-$PWD}"
base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
profile="${ANCHORED_PROFILE:-03}"
case "$profile" in
    03) default_data=anchored_design_1m_v3; train=1000000; rows=2500 ;;
    04) default_data=anchored_design_5m_v4; train=5000000; rows=6400 ;;
    *) echo "Unknown anchored profile: $profile" >&2; exit 2 ;;
esac
dataset="${1:-$base/$default_data}"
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
    --config "configs/anchored_depth_field_${profile}.yaml" --out "$dataset" \
    --materials-dir "$base/materials" --train-rows "${TRAIN_ROWS:-$train}" \
    --val-rows "${VAL_ROWS:-10240}" --rows-per-task "${ROWS_PER_TASK:-$rows}"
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
    --job-name="anchor$profile-cpu" "$worker" "$dataset")
echo "CPU array: $array"
ready=$(sbatch --parsable --partition="$partition" --dependency="afterok:${array%%;*}" \
    --job-name="anchor$profile-ready" "$worker" "$dataset" --finalize)
echo "Finalize: $ready (no GPU training submitted)"
