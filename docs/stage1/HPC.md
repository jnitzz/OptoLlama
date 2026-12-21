# Manual single-GPU handover

**Only the operator submits jobs.** Every command below is an individual action. There is no launcher loop, scheduler integration, automatic resubmission or transfer. All scripts have passed local Bash syntax checks only. The cluster, its allocation rules and its hardware remain untested.

## 1. Prepare one consistent checkout

Use the repository root as the working directory. Keep the same code, dependencies, data paths and GPU type across the pair. The necessary files are the complete `optollama/` package, `pyproject.toml`, root README and license, `configs/stage1/` and `jobscripts/stage1/`. The budget and analysis scripts under `scripts/` can stay local. Keep Git metadata for commit recording or export `STAGE1_COMMIT` with the exact source revision in a non-Git copy. Code and subset fingerprints are saved as well.

Use a Python 3.11+ environment with the project dependencies, a CUDA build of PyTorch with BF16 and scaled dot product attention, and `tmm_fast`. Local checks used PyTorch 2.11.0, NumPy 2.4.4, safetensors 0.7.0, OmegaConf 2.3.0 and tmm_fast 0.2.1. Use a CUDA build supported by the cluster. Activate that environment before submission and verify batch jobs inherit it. In a prepared environment the package can be installed from the checkout with `python -m pip install -e . --no-deps`. No dataset download is performed.

| Required input under data/ | Contents |
|---|---|
| realistic_10um_20M_train/tokens.json | Original 19-material vocabulary with specials |
| realistic_10um_20M_train/00/ | First ten sorted 100k shards, realistic-00000.safetensors through realistic-00009.safetensors |
| realistic_10um_20M_test/ | realistic-00000.safetensors, at least 320 rows |
| materials/ | All 19 n,k CSVs, including EVA |
| targets/ | The six relative CSV paths in [evaluation.yaml](../../configs/stage1/evaluation.yaml), retaining subdirectories |

The source shards contain `spectra` in RAT order [N,3,281] and `thin_films` token IDs. Preserve the same data layout or append `--set PATHS.DATA_PATH=/absolute/path/to/data` to **each training and calibration command**. Evaluation resolves paths from the saved training config. Use a writable `runs/stage1/` on persistent storage. Review the GPU partition, account, time limit and constraint names on site. Commands assume the repository's `gpu` partition and H200 constraint. Substitute the local A100 constraint consistently if required. Each script requests one GPU, four CPUs and 32 GiB host RAM. It runs one Python process without DDP.

## 2. Calibrate (experiment 0)

Run one command at a time and inspect the first job before launching the second. Both use the pilot backbone and data. A single completed calibration can give a provisional budget, but both measurements give a safer matched cap.

```sh
sbatch --constraint=H200 jobscripts/stage1/calibration.sh masked
```

```sh
sbatch --constraint=H200 jobscripts/stage1/calibration.sh uniform
```

Each calibration requests one hour with a five-minute save reserve. It runs 100 optimizer steps, logs every 10, validates and checkpoints at 50 and 100. Verify `complete=true`, finite losses, 24,516,884 parameters, expected device, peak allocated bytes, throughput, validation time and write time. Watch the scheduler's memory report as well. Peak PyTorch allocation excludes the CUDA context and some external usage.

The model uses width 384, six depth blocks, six heads, two spectrum blocks and 200 discrete times. The 5 nm grid spans 10 µm. A million training examples are cached in RAM without loader workers, about 3.69 GB for FP16 spectra and byte rasters plus temporary buffers. FP32 weights, gradients and two Adam moments need about 392 MB before activations, workspaces and simulation. **GPU peak requires measurement.** Start with microbatch 8, accumulation 8, effective batch 64. If needed, append `--set DATA_LOADING.TRAIN_BATCH_SIZE=4 --set OPTIMIZATION.ACCUMULATE=16 --set DATA_LOADING.TEST_BATCH_SIZE=4` consistently, give the recalibration a fresh run name, and recalibrate both arms. Never use a calibration from a different architecture, GPU type or batch configuration.

Bring the calibration histories back manually. In the local checkout, keeping the run directories intact, run the standard-library utility once.

```sh
python scripts/stage1_budget.py runs/stage1/calibration-masked-s3/history.json runs/stage1/calibration-uniform-s3/history.json > budgets.json
```

The first interval estimates warmup cost. Remaining intervals measure steady throughput including batch movement. The utility charges startup, unaccounted logging and I/O, maximum observed validation and checkpoint durations at pilot frequency, final partial intervals, a 900-second reserve and 10% margin. Change these with `--validate`, `--checkpoint`, `--reserve` and `--margin`. Keep the pilot YAML consistent. Each horizon's `common_steps` is the lower of the two capacity estimates. No assumed A100/H200 speed enters the calculation.

## 3. Launch the matched pair manually

**Start with 24 hours per method.** Use the same integer for both. In the examples below, manually place the local budget JSON in the working directory, or set the shell variable directly to the corresponding `common_steps` value. These commands assume Bash and UTF-8 JSON. No script submits another script.

```sh
N24=$(python -c 'import json; print(json.load(open("budgets.json", encoding="utf-8-sig"))["24"]["common_steps"])')
```

Experiment 1 uses the existing masked model and sampler.

```sh
sbatch --constraint=H200 jobscripts/stage1/masked.sh 24h "$N24"
```

Experiment 2 uses the uniform-source flow.

```sh
sbatch --constraint=H200 jobscripts/stage1/uniform.sh 24h "$N24"
```

Both use BF16 autocast, FP32 parameters, AdamW with weight decay 0.01, gradient clipping at 1, 500 warmup updates to 0.0001 and cosine decay to 0.00001. Validation and checkpoint intervals are 1,000 updates with a final save. Logging is every 50. Adjust shared values in [hpc.yaml](../../configs/stage1/hpc.yaml) or with repeated `--set SECTION.KEY=value`. For another seed use `--set EXPERIMENT.SEED=4` on both jobs. Keep a record of all overrides. Experiment 3 is a local unit test only.

### Optional later budgets

Only use these if justified after the short comparison. Select one command at a time. Review site maximum job length before using the three-day request.

```sh
N48=$(python -c 'import json; print(json.load(open("budgets.json", encoding="utf-8-sig"))["48"]["common_steps"])')
N72=$(python -c 'import json; print(json.load(open("budgets.json", encoding="utf-8-sig"))["72"]["common_steps"])')
```

| Horizon | Method | Individual command |
|---|---|---|
| 48 h | Masked | `sbatch --constraint=H200 --time=2-00:00:00 jobscripts/stage1/masked.sh 48h "$N48"` |
| 48 h | Uniform | `sbatch --constraint=H200 --time=2-00:00:00 jobscripts/stage1/uniform.sh 48h "$N48"` |
| 72 h | Masked | `sbatch --constraint=H200 --time=3-00:00:00 jobscripts/stage1/masked.sh 72h "$N72"` |
| 72 h | Uniform | `sbatch --constraint=H200 --time=3-00:00:00 jobscripts/stage1/uniform.sh 72h "$N72"` |

## 4. Checkpoint and restart

Each job writes `stage1-<job-name>-<job-id>.out` and `runs/stage1/<run>-<method>-s<seed>/`. The latter contains `config.json`, `metadata.json`, `history.json` and `last.pt`. The checkpoint contains model, optimizer, RNG states, update cursor, schedule parameters and history. Only one rolling checkpoint is retained. The trainer flushes a temporary file before atomic replacement. Keep space for two copies during saves.

The wall guard uses the earlier configured limit or SLURM end time when available, minus the reserve. It checks at update and validation boundaries and saves on early exit. Increase the reserve if the longest validation plus update and write could exceed it. Hard kills, stalled storage and node failures can only recover from the last successful save. History after that step is discarded on resume. A successful process exit may be an early stop. Verify the last history record's `complete` flag and step for **both** arms.

To continue, repeat the original submission with exactly the same configuration, seed and horizon plus `--resume`. For example, for an interrupted short uniform run only, use

```sh
sbatch --constraint=H200 jobscripts/stage1/uniform.sh 24h "$N24" --resume
```

The timer restarts per allocation. Report cumulative GPU-hours, including additional allocations. Exact CPU replay passed locally. CUDA and driver differences can affect bitwise replay. A completed run rejects resume. Fresh training rejects an existing run directory. If no checkpoint exists, preserve the failed directory and use a new run name.

## 5. Evaluate separately, then analyze locally

After matching final steps, evaluate one run per manual action. Review the separate four-hour default for scoring. Its duration is uncalibrated and depends on layer fragmentation. For a smaller timing check, append `--set held_out=1 --set name=timing` to one evaluation. That still includes the six application targets.

```sh
sbatch --constraint=H200 jobscripts/stage1/evaluate.sh runs/stage1/pilot24h-masked-s3
```

```sh
sbatch --constraint=H200 jobscripts/stage1/evaluate.sh runs/stage1/pilot24h-uniform-s3
```

Evaluation writes `eval-benchmark-step<N>.json` in each run directory. It saves once at completion. Use a fresh evaluation name to avoid overwriting a report. Retain the logs and checkpoints on persistent storage. Manually bring back **config.json, metadata.json, history.json and the evaluation JSON** for each arm with their parent directory names. Include scheduler output and calibration histories for auditing. The checkpoint is only needed for re-evaluation or continuing training.

Run locally in Bash with the original budget variable or replace `${N24}` with the common integer in each path.

```sh
python scripts/stage1_analysis.py "runs/stage1/pilot24h-masked-s3/eval-benchmark-step${N24}.json" "runs/stage1/pilot24h-uniform-s3/eval-benchmark-step${N24}.json" --out runs/stage1/report24h
```

For multiple seeds append each additional pair of report paths to the same analysis command. Use separate reports for different horizons or evaluation budgets. See the [design notes](DESIGN.md) for paired uncertainty, interpretation and limitations.
