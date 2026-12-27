# Fractional-time sampling with existing Stage 1 checkpoints

Use the original 24-hour batch-64 checkpoints to extend the existing 1,000-target curves. Each command evaluates one completed checkpoint at 256, 512 and 1,024 model calls per candidate, in sequence. It keeps ten candidates, batch size five, paired evaluation seeds and the original optical scoring. Each target therefore uses twice the stated number of batched forward calls, excluding warmup. There is no training or change to checkpoint weights.

## Manual HPC commands

Activate the same CUDA environment and work from the repository root. Keep the complete checkout, including `scripts/stage1_fractional.py`. Each checkpoint needs its `config.json`, `metadata.json`, `history.json`, `last.pt`, plus the original test shard, tokens and material tables.

```bash
git switch codex/stage1-controlled-flow
git pull --ff-only
```

Optional CPU preflight for one checkpoint, with no sampling or scoring

```bash
python jobscripts/stage1/heldout1000.py runs/stage1/pilot24h-b64-masked-s3 --fractional --steps 256 512 1024 --check
```

The previous 64-step H200 runs averaged about 2.67 seconds for generation and 3.04 seconds for scoring per target. Linear extrapolation gives roughly 3.8, 6.8 and 12.7 GPU-hours respectively, around 23.3 hours per checkpoint. Allow 36 hours per job for variation. Check the first jobs' timing before expanding to all seeds. If your partition limits jobs to 24 hours, submit `--steps 256 512` and `--steps 1024` separately with `--time=1-00:00:00`.

### Seed 3

```bash
sbatch --constraint=H200 --time=1-12:00:00 --job-name=frac-m3 \
  jobscripts/stage1/heldout1000.py runs/stage1/pilot24h-b64-masked-s3 \
  --fractional --steps 256 512 1024
```

```bash
sbatch --constraint=H200 --time=1-12:00:00 --job-name=frac-u3 \
  jobscripts/stage1/heldout1000.py runs/stage1/pilot24h-b64-uniform-s3 \
  --fractional --steps 256 512 1024
```

### Seed 4

```bash
sbatch --constraint=H200 --time=1-12:00:00 --job-name=frac-m4 \
  jobscripts/stage1/heldout1000.py runs/stage1/pilot24h-b64-masked-s4 \
  --fractional --steps 256 512 1024
```

```bash
sbatch --constraint=H200 --time=1-12:00:00 --job-name=frac-u4 \
  jobscripts/stage1/heldout1000.py runs/stage1/pilot24h-b64-uniform-s4 \
  --fractional --steps 256 512 1024
```

### Seed 5

```bash
sbatch --constraint=H200 --time=1-12:00:00 --job-name=frac-m5 \
  jobscripts/stage1/heldout1000.py runs/stage1/pilot24h-b64-masked-s5 \
  --fractional --steps 256 512 1024
```

```bash
sbatch --constraint=H200 --time=1-12:00:00 --job-name=frac-u5 \
  jobscripts/stage1/heldout1000.py runs/stage1/pilot24h-b64-uniform-s5 \
  --fractional --steps 256 512 1024
```

For a completed 48-hour checkpoint substitute `pilot48h-b64` for `pilot24h-b64`. For the [5M pair](5M.md) use `pilot24h-5m-b64` and seed 3. Compare training durations and dataset sizes separately.

## Outputs and interpretation

Each completed budget saves its own JSON and CSV, for example `eval-heldout1000-fractional256-step569489.csv`. Keep the parent run directories when copying CSVs back for analysis. Each file should contain 1,000 target rows. The evaluator refuses existing outputs. After interruption, request only missing budgets. A partially evaluated budget starts from the first target.

The original sampler uses rounded integer times by default. With `--fractional`, the network receives evenly spaced float32 coordinates from 199 to 0 inclusive. The clean endpoint is reached after the final prediction. The quadratic schedule is unchanged. Masked sampling still predicts the full field and randomly remasks it, including the original skip when the expected mask count rounds to zero. Uniform sampling still uses the ratio of successive noise probabilities to decide which bins to update.

These checkpoints were trained on integer times. Finer grids probe interpolation. At 200 steps both grids coincide, making this a useful control. Below 200, rounding can make the two grids differ. The fractional settings fingerprint includes the grid version and training time count. When comparing with integer-grid results, check the remaining evaluation settings, target IDs and evaluation seeds explicitly.
