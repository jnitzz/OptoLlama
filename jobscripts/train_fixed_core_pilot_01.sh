#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --job-name=fixed-core-pilot-01
#SBATCH --output=./logs/log-%x_%j.out
#SBATCH --error=./logs/log-%x_%j.err

set -euo pipefail
cd "${OPTOLLAMA_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
root="$PWD"
data="${OPTOLLAMA_DATA_PATH:-$root/data}"
python="${OPTOLLAMA_PYTHON:-$HOME/.venv/optollama/bin/python}"
out="${PILOT_OUTPUT_DIR:-$data/output_FIXED_CORE_PILOT_01/job-$SLURM_JOB_ID}"
shard_root="$data/realistic_10um_20M_train"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1
"$python" -c 'import tmm, torch; print("Torch", torch.__version__, "CUDA", torch.cuda.is_available()); assert torch.cuda.is_available()'
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "Pilot output: $out"

"$python" -u scripts/solar_coating.py --seed 4 import-shards --balanced-pilot \
    --shards "$shard_root/00" "$shard_root/01" "$shard_root/02" "$shard_root/03" \
    --tokens "$data/realistic_02_test/tokens.json" --materials-dir "$data/materials" \
    --grid 400 870 65 --examples "${PILOT_CORES:-384}" --output "$out/shard-recipes.yaml"

"$python" -u scripts/solar_coating.py --recipe "$out/shard-recipes.yaml" --device cuda --seed 4 train \
    --examples "${PILOT_AUGMENTATIONS:-8}" --epochs "${PILOT_EPOCHS:-20}" --batch-size 32 \
    --width 128 --blocks 4 --heads 4 --points 64 --bins 60 --slack 16 --candidates 24 --lr 0.0005 \
    --checkpoint "$out/best.pt" --output "$out/training.json"

"$python" -u scripts/solar_coating.py --recipe "$out/shard-recipes.yaml" --device cuda --seed 4 evaluate \
    --examples 2 --mc 16 --steps 16 --temperature 0.5 --batch-size 16 \
    --benchmark-budget "${PILOT_TMM_BUDGET:-24}" \
    --checkpoint "$out/best.pt" --output "$out/held-out-shards.json"
