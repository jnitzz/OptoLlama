#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=stage1-uniform
#SBATCH --output=stage1-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
budget=${1:?24h, 48h or 72h}
case "$budget" in 24h|48h|72h) ;; *) exit 2 ;; esac
exec python -u -m optollama.stage1.train "$budget" uniform --set "OPTIMIZATION.STEPS=${2:?calibrated steps}" "${@:3}"
