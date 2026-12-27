# Anchored Depth-Field DFM pilot

This is a new complete-stack generator, separate from Runs 07/09, Fixed Core, and the stack editor. It generates proposals directly, without a numerical refinement pass. The default experiment uses 384 synthetic training cases and 48 validation cases with disjoint layer-order families. The measured 10 nm solar-cell case is not used.

## Recipe

Start with `configs/anchored_depth_field_example.yaml`. Materials use `[n, k]` or a CSV path (relative to the recipe) with `wavelength_nm,n,k` and coverage of the full grid. Set `candidates` to the materials that may be generated. Locked and ambient materials can be outside that list. Each view specifies front/rear incidence, angle in degrees relative to the incident normal, and s/p/unpolarized. The two exterior half-spaces must be lossless. The pilot supports coherent and incoherent physical layers in exact TMM; generated layers are coherent.

- An `exact` anchor keeps material, native thickness, coherence, and front-to-rear order. A `bounded` anchor learns a continuous thickness between explicit bounds and otherwise preserves the same attributes. Even thick incoherent glass anchors consume no editable depth. Effective optical data can represent one effective physical slab, but cannot resolve its internal absorption.
- An `editable` draft layer is context, not a required layer. The model generates the gaps from scratch, so it may retain, replace, add, remove, or resize material runs. No draft or anchors means a single free gap. Gap 0 precedes the first anchor, and the final gap follows the last. `closed_gaps` forces the named gaps empty. Adjacent generated equal-material bins are collapsed into layers; there is no layer-count limit.
- Goals can be whole-stack `R`, `A`, `T` or `layer_A` for a named anchor or a group of distinct anchors. Use `target`, `min`, or `max`, with a `spectrum` or wavelength-weighted `band_mean`. A spectrum can include `null` samples, `window_nm`, or explicit `weights`. `band_mean` takes one scalar and applies trapezoidal integration on the wavelength grid (weights can represent photon flux or another supplied spectral preference). A goal that must refer to a physical layer needs that layer to be `exact` or `bounded`; arbitrary editable layers are not tracked. Layer IDs and absorption indices always use physical front-to-rear order, even under rear illumination. Optical absorption is not EQE or electrical efficiency.

## Run

From the repo root, using an OptoLlama environment with the optional `tmm` dependency:

```bash
python -m scripts.anchored_design train --config configs/anchored_depth_field_pilot.yaml --out data/output_ANCHORED_PILOT_01 --device cuda --batch-size 8 --epochs 10
python -m scripts.anchored_design train --config configs/anchored_depth_field_pilot.yaml --out data/output_ANCHORED_PILOT_01 --device cuda --batch-size 8 --epochs 10 --resume data/output_ANCHORED_PILOT_01/progress.pt
python -m scripts.anchored_design sample --checkpoint data/output_ANCHORED_PILOT_01/progress.pt --recipe configs/anchored_depth_field_example.yaml --out data/output_ANCHORED_PILOT_01/design.json --device cuda --steps 16 --mc 4
python -m scripts.anchored_design benchmark --checkpoint data/output_ANCHORED_PILOT_01/progress.pt --out data/output_ANCHORED_PILOT_01/benchmark.json --device cuda --examples 12 --steps 16 --mc 4
```

Use `--device cpu` for local checks. A checkpoint is saved at each epoch and every `--save-every` updates. Resume restores optimizer, RNG, and batch position with the same config, batch size, and device type. For a quick interruption test use `--max-steps 2`, then resume without that limit. Loss metrics and optical metrics are reported separately. Sampling records each candidate's stack, occupied and allocated depth per gap, full RAT, per-layer absorption, bound violations, and number of generated layers thinner than 10 nm. Ranking prioritizes fewer violated bounds, then weighted optical error. Reports include sampling and TMM timings separately.

## Model and scope

The model jointly conditions on the target queries, the ordered draft and protected layers, material curves, both exterior media, and all gap positions. It predicts one categorical 5 nm-bin depth hint per gap. Inference draws hints in front-to-rear order under the remaining global budget, then shares slack across open gaps. This can favor earlier gaps if their lengths are overpredicted. An all-MASK multiscale source updates the gaps in one Patch4 backbone at each flow step; attention jointly sees packed valid patches across gaps, while local convolutions stay inside each gap. A shared discrete-flow time and a fixed sampled block partition per candidate/gap are used through sampling. Final VOID decoding picks a trailing stop per gap. Partially occupied patches keep per-bin masks. The 640 nm pilot cap is editable depth only, not the physical maximum stack depth. Larger models and budgets must be trained and measured separately.

Pilot labels use exact TMM on synthetic generic families, with mixed coherence, altered drafts, no-op/empty examples, and full/window/mixed queries. The held-out comparison reports zero/one/multiple anchor cases and, when there is a named absorber, a paired lower/upper floor prompt. It is not a matched comparison to trained versions of Runs 07/09 or Fixed Core, which use different training domains and condition formats. A meaningful comparison would need identical target grids, candidate banks and inference budgets, with separate sets for no anchors, one contiguous anchor, and separated anchors. Actual solar-cell transfer and constraint satisfaction are not established by this pilot.

## CPU array and full training

The full configuration uses Patch4, eight transformer blocks of width 512, eight heads, and a 10 um editable cap. It trains from scratch in BF16 with FP32 attention on one H200. This is a separate synthetic corpus, not a resampling of the existing 20M shards. It varies stack topologies, material curves, drafts, anchor positions, incidence, and editable depth. Canonical topologies, including their reversal, are split before augmentation. Each CPU task generates independent exact-TMM labels and writes a compact shard atomically. The trainer streams finalized shards and shuffles both shard and row order each epoch.

```bash
cd /scratch/htc/jschaibl/repos/OptoLlama
source "$HOME/.venv/optollama/bin/activate"
mkdir -p logs

base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
dataset="$base/anchored_design_1m_v1"
run="$base/output_ANCHORED_DEPTH_FIELD_FULL_01"
python -m scripts.prepare_anchored_design_shards plan --out "$dataset" \
  --train-rows 1000000 --val-rows 10240 --rows-per-task 2500

prep=$(sbatch --parsable --array=0-404%32 jobscripts/prepare_anchored_design_shards.sh "$dataset")
ready=$(sbatch --parsable --dependency="afterok:${prep%%;*}" \
  jobscripts/prepare_anchored_design_shards.sh "$dataset" --finalize)
sbatch --dependency="afterok:${ready%%;*}" jobscripts/train_anchored_depth_field_full_01.sh "$dataset" "$run"
```

The array range above is for these exact row counts; `plan` prints the correct range for alternatives. A failed task can be resubmitted with `--array=<task-ids>` and the same dataset path. Completed parts are reused. After retries, run `python -m scripts.prepare_anchored_design_shards finalize --out "$dataset"` before submitting training again. Validation uses the precomputed held-out rows for denoising losses; it does not run generation or TMM during training.

The Slurm training launcher defaults to 10 total epochs, 16 examples per batch, and a checkpoint every 250 updates. To check a particular batch size on the cluster first, submit into a separate directory and append `--max-steps 2 --save-every 1`. If wall time expires or the job is interrupted, resubmit with the same configuration, dataset, and batch size:

```bash
sbatch jobscripts/train_anchored_depth_field_full_01.sh "$dataset" "$run" --resume "$run/progress.pt"
```

The runner is single-device; allocating more GPUs alone does not speed it up. Training ten epochs can span multiple allocations. The full H200 runtime and peak memory are not measured.

## Paired development comparison (no retraining)

```bash
python -m scripts.benchmark_anchored_development prepare --out data/anchored_development_v1
python -m scripts.benchmark_anchored_development run --out data/anchored_development_v1 --device cuda --workers 4
```

The immutable manifest contains 48 constructed briefs (eight devices with three briefs each in both semitransparent and protected-filter families). It freezes sampled material curves, two views, locked layers, process limits and optical gates. A separate physics-only construction supplies a feasible witness per brief. The 10 nm measured device is not included. Witness-derived gates and sampled wavelengths make this a development test, not a population-wide or manufacturing claim.

Each arm proposes eight starts. Physics uses quarter-wave and stratified stack templates, not a commercial needle optimizer. Anchored uses 16 steps at temperature 0.5; its oracle arm replaces only the per-gap depth hints with the witness's occupied bin counts. No witness materials or arrangement are passed to the denoiser. The normal depth slack and VOID decisions remain enabled, so oracle hints are not imposed final thicknesses or an upper bound on performance.

Every arm applies the same deterministic thin-layer cleanup and bounded continuous thickness search on the two best distinct material orders. The 32-call ceiling includes bare, unique screened starts, refinement, and a fresh exact-TMM verification. Charge one call per full nominal grid and all views. Duplicate designs cost no extra optics calls. An arm may spend fewer calls when it has no refinable design. No thickness update may cross an anchor, change its geometry, exceed the total budget, or leave an undersized film. All gates must pass; a lower mean error alone does not constitute a pass. Per-arm timings include proposal generation but are exploratory under parallel execution. No external solver comparison or deposition-tolerance simulation is performed here.

The protocol records the checkpoint hash, step, settings and suite identity. Cases are saved atomically and an identical command continues missing cases. Compare `summary.json` for paired success counts and `results/*.json` for actual calls, raw/cleaned layer counts, oracle hint versus sampled capacity, gates, and final stacks.

To compare a nonzero-hint policy on that same frozen run:

```bash
python -m scripts.benchmark_anchored_nonzero --baseline data/anchored_development_v1 --out data/anchored_development_v1_nonzero
```

Use the exact original checkpoint. The follow-up generates eight fresh stacks in one MC8 batch: four use the first four recorded predicted hints, two allocate 30% of the budget to one open gap each, and two split 35% and 60% of the budget across both open gaps. This policy does not use a witness's depths or materials. The final occupied depth still comes from normal VOID decoding. The report compares against the saved original arms, using the same physical constraints, refiner, and 32-call ceiling. The first four hints are preserved, not the original four sampled stacks or every random draw after allocation changes.

To separate the effect of hint conditioning from the effect of allocating more space, replay the two missing combinations:

```bash
python -m scripts.benchmark_anchored_depth_ablation --out data/anchored_development_v1_depth_ablation
```

This reads the original and nonzero-policy results and reuses their exact per-candidate allocations. Hint-only changes the hint while retaining the original capacity; capacity-only does the reverse. Hint-only can put a larger hint into a smaller allocation. These cases are counted rather than clamped, since clamping would change the tested hint. Treat such pairs as an out-of-distribution diagnostic, not as a deployment policy.

## Anchored 02 and matched control

Both forks load weights only from the same frozen Anchored 01 checkpoint. They use a fresh AdamW optimizer at `3e-5`, the same finalized 1M train / 10,240 validation shards and row order, BF16 with FP32 attention, and the same losses, Patch4 model, and flow schedule. `control` uses Anchored 01's training allocation; `anchored-02` enables `allocation_training`. Checkpoints store source step and SHA-256, data manifest, exposure, and RNG states. Validation uses the same legacy allocation for both arms; epoch reports also include occupied-material and trailing-VOID accuracy, with bin counts.

Anchored 02 samples capacities per example: 25% legacy slack, 50% uneven random slack (up to twice the legacy allowance per open gap in total), and 25% broad slack (30-80% of the remaining budget split unevenly). Capacities always cover the clean editable field and cannot exceed its budget; closed gaps stay at zero. Independently, each open gap receives a mild hint, a larger over/underestimate (10-40% of budget), or an explicit missing hint with probabilities 50/25/25. Missing is not the same as zero. Active bins beyond the reference are trained as VOID, not filled to the hint or capacity. Anchors are never part of this allocation.

### HPC training and resume

Use the existing one-H200 launcher; pass the new config explicitly. Both jobs must read the same pinned source. The commands below reject a checkpoint from any step other than 476,000. If the correct snapshot is archived elsewhere, set `src` to that file. Do not silently substitute a rolling checkpoint.

To pin the exact local diagnostic checkpoint on the HPC, run the following from the repository root. This checks the linked bytes, so it remains safe if Anchored 01 replaces `progress.pt` at the same time. If the check fails, upload the known step-476,000 file separately and point `candidate` to that upload on the same filesystem as `anchor`.

```bash
base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
anchor="$base/output_ANCHORED_DEPTH_FIELD_FULL_01"
candidate="$anchor/progress.pt"
src="$anchor/step-476000.pt"
sha=b82be49dfc3b7316853b2c46928e002618c40a10aa1a073b03cbb53c24821dd7
(
  set -e
  if [ ! -e "$src" ]; then
    temp=$(mktemp -d "$anchor/.pin.XXXXXX")
    trap 'rm -f -- "$temp/source.pt"; rmdir -- "$temp"' EXIT
    ln -- "$candidate" "$temp/source.pt"
    printf '%s  %s\n' "$sha" "$temp/source.pt" | sha256sum -c -
    ln -- "$temp/source.pt" "$src"
  fi
  printf '%s  %s\n' "$sha" "$src" | sha256sum -c -
)
```

```bash
cd /scratch/htc/jschaibl/repos/OptoLlama
mkdir -p logs
base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
dataset="$base/anchored_design_1m_v1"
src="$base/output_ANCHORED_DEPTH_FIELD_FULL_01/step-476000.pt"
cfg=configs/anchored_depth_field_02.yaml
job=jobscripts/train_anchored_depth_field_full_01.sh

test -s "$dataset/manifest.json" && test -s "$src" &&
for arm in control anchored-02; do
  run="$base/output_ANCHORED_DEPTH_FIELD_02/$arm"
  sbatch --job-name="anchor-$arm" "$job" "$dataset" "$run" \
    --config "$cfg" --fork-arm "$arm" --init-weights "$src" --expect-source-step 476000 --epochs 1
done
```

For a memory check first, use a separate output directory for each arm and append `--max-steps 2 --save-every 1`. For a timed-out run, keep the same output directory and replace `--init-weights "$src" --expect-source-step 476000` with `--resume "$run/progress.pt"`. Keep `--epochs 1` to finish that epoch, or use `--epochs 3` on both forks to continue to three total. Run the benchmark on equal-exposure checkpoints; benchmark before continuing or pin both files first.

### Frozen 48-brief benchmark

Sync the exact `suite.json` from `data/anchored_development_v1` to `$base/anchored_development_v1/` on the HPC. Do not regenerate it. Prior benchmark result files are not needed. Keep the two completed snapshots available while the benchmark runs.

```bash
run="$base/output_ANCHORED_DEPTH_FIELD_02"
srun -p gpu --constraint=H200 --nodes=1 --ntasks=1 --gres=gpu:1 \
  --mem=32G --cpus-per-task=6 --cpu-bind=none \
  "$HOME/.venv/optollama/bin/python" -u -m scripts.benchmark_anchored_forks \
  --suite-dir "$base/anchored_development_v1" --control "$run/control/progress.pt" \
  --anchored-02 "$run/anchored-02/progress.pt" --out "$run/benchmark-e01" --device cuda --workers 4
```

The runner checks that the two forks have the same source, config apart from arm, and training exposure. Both use 16 steps, temperature 0.5, MC8, and the same capacity rule: four predicted allocations and four exploratory capacities matching the earlier capacity-only diagnostic. The soft hints always come from the checkpoint being evaluated. The physics arm uses eight template starts. All arms get the same refiner and 32-call ceiling, and actual calls are recorded. The report includes gate passes, target-band MAE, signed band margins, calls and time to first pass, and winning layer count and editable thickness. Re-run the same command to finish missing cases. Use a new `--out` for a new checkpoint pair.

## Anchored 03 engineering data

`configs/anchored_depth_field_03.yaml` selects a new CPU data distribution. This does not change the DFM architecture, earlier manifests or inference. Use a new data directory. Each 20-example block independently shuffles these quotas:

| Share | Training problem |
|---|---|
| 35% | Generic full/window/mixed reconstruction using the existing synthetic generator with a new seed. |
| 25% | Partial R or T window with band constraints, including free stacks and bounded anchors. |
| 20% | Protected assemblies with a band requirement the bare assembly fails. |
| 10% | Change an editable starting draft; the actual draft must fail the requested band improvement. |
| 10% | Reduce R or increase T while retaining at least the bare named absorber's band absorption. |

Engineering rows use 64 wavelengths (410-1000 nm), 3-9 candidate materials, editable budgets from 300 to 2000 nm, discrete 5 nm layers at least 20 nm thick, and randomized gaps, views and polarization. The budget excludes protected layers, including incoherent glass. The planner snapshots interpolated CSV curves for MgF2, SiO2, Al2O3, HfO2, TiO2, AlN, MgO, Ta2O5, ZnS, ITO and Si from the materials folder. Active films can also have synthetic dispersive curves. It does not read the 48-brief suite or measured 10 nm device. Train/validation partitions use reversal-canonical material orders; individual materials are shared. Goals are derived from feasible witnesses with exact TMM, not globally optimized designs or measurements of electrical performance.

From the repository root on the HPC, first plan, then submit. The plan is reproducible and refused if it differs from one already in the directory.

```bash
base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
dataset="$base/anchored_design_1m_v3"
bash jobscripts/submit_anchored_design_03.sh "$dataset"
bash jobscripts/submit_anchored_design_03.sh "$dataset" --submit
```

Default: 1M train, 10,240 validation, 2,500 rows per task, array 0-404 with at most 32 concurrent four-CPU tasks on `big`, followed by an after-success CPU finalizer. No GPU is requested. Set `CPU_PARTITION`, `MAX_PARALLEL`, `ROWS_PER_TASK`, `TRAIN_ROWS`, `VAL_ROWS`, or `OPTOLLAMA_PYTHON` as needed. For a smaller trial use a separate directory:

```bash
TRAIN_ROWS=2500 VAL_ROWS=100 bash jobscripts/submit_anchored_design_03.sh "$base/anchored_design_v3_trial" --submit
```

Inspect `logs/log-anchor03-cpu_<job>_<task>.err` and `sacct -j <job>`. Once all array tasks have stopped, repeat the same submission to reuse completed parts. Alternatively, retry individual IDs and run the finalizer after they finish:

```bash
sbatch --array=7,19 jobscripts/prepare_anchored_design_shards.sh "$dataset"
# After successful retries:
sbatch jobscripts/prepare_anchored_design_shards.sh "$dataset" --finalize
```

The finalizer checks task metadata, family splits and row counts. Inspect `manifest.json` for `task_counts` by split. Each part includes `design_task` (0-4 in table order) and `family_id`. Load with the 03 config and standard anchored shard reader. Training is a separate step.

## Anchored 04: 5M examples, 10 epochs

This is a new model, not a continuation of 03. The seed and engineering-v1 mix are retained;
the training corpus expands to 5M total rows, plus 10,240 validation rows. The new
640-wide backbone has 12 blocks and 10 heads. Training draws continuous flow times.
Sampling defaults to 32 updates; use 16 for a matched comparison with 03.

From the HPC repo root with the same virtual environment and material files as 03:

```bash
bash jobscripts/submit_anchored_design_04.sh plan
bash jobscripts/submit_anchored_design_04.sh generate
```

The second command submits 784 CPU tasks (up to 32 concurrently on big) and a dependent
finalizer. Wait for successful finalization. Use an isolated output directory for a
two-update GPU memory check; this is not a worst-case sequence-length test.

```bash
base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
sbatch jobscripts/train_anchored_depth_field_04.sh "$base/anchored_design_5m_v4" \
  "$base/anchor04-smoke" --max-steps 2 --save-every 1
# After the smoke job succeeds:
bash jobscripts/submit_anchored_design_04.sh train
```

Ten sequential Slurm jobs each request one H200 and stop after one more epoch.
Batch size 16, BF16 with FP32 attention. The LR warms up over 250k examples to
6e-5, then decays to 6e-6 over the rest of the 50M-example schedule. The output
directory `output_ANCHORED_DEPTH_FIELD_04` holds rolling `progress.pt` (every 1,000
updates and at epoch boundaries), `history.json`, and `epoch-NNNN.pt` snapshots.
After a failure, cancel any remaining jobs from the old chain and run
`bash jobscripts/submit_anchored_design_04.sh resume` once the old chain has stopped.
If there is no progress checkpoint yet, use `train` instead.

Benchmark on the original frozen suite (copy the original suite.json to the HPC):

```bash
out="$base/output_ANCHORED_DEPTH_FIELD_04"
srun -p gpu --constraint=H200 --nodes=1 --ntasks=1 --gres=gpu:1 \
  --mem=32G --cpus-per-task=6 --cpu-bind=none \
  "$HOME/.venv/optollama/bin/python" -u -m scripts.benchmark_anchored_temperatures \
  --suite-dir "$base/anchored_development_v1" --checkpoint "$out/epoch-0001.pt" \
  --out "$out/benchmark-e01-s16" --steps 16 --temperatures 0.5
```

Use a different output directory and `--steps 32` for the longer trajectory.
The benchmark uses eight proposals and a 32-call optical budget per brief and
temperature. Use the same temperature list to resume an interrupted sweep.

### Separate sampling temperatures

For `scripts.anchored_design sample` and `benchmark`, `--temperature` is the
shared default (0.5). Override it with:

- `--depth-temperature`: initial categorical gap-length hints.
- `--void-temperature`: probability of VOID versus any material during denoising
  and the final contiguous-prefix decision. Defaults to the material temperature
  for compatibility with earlier two-temperature runs.
- `--material-temperature`: material identity conditional on occupancy.

The sampler computes the VOID probability from the joint material and VOID
logits at the VOID temperature. It redistributes the occupied probability among
materials at the material temperature. Thus, for fixed logits, changing only
material temperature preserves occupancy odds. The resulting material choices
can affect later logits, so final thickness is not fixed. Equal material and
VOID temperatures use the original sampling path. No checkpoint conversion is needed.

For the 48-brief benchmark, specify depth and material temperatures together
instead of `--temperatures`, optionally adding the VOID override. Use a separate
output directory per setting; the protocol records the overrides.
For example, from the repository root with the default data path:

```bash
out=data/output_ANCHORED_DEPTH_FIELD_04
python -u -m scripts.benchmark_anchored_temperatures \
  --checkpoint "$out/epoch-0001.pt" --out "$out/benchmark-e01-s16-d1-v1-m0.5" \
  --steps 16 --depth-temperature 1.0 --void-temperature 1.0 --material-temperature 0.5 \
  --workers 4 --device cuda
```

For staged material sampling, replace `--material-temperature` with
`--material-temperature-schedule` in inference or benchmarking. Each value
covers an equal fraction of denoising time, with phase boundaries rounded
up to whole steps. Specify one to as many positive finite values as steps.
For scheduled benchmarks set depth explicitly and supply either a fixed
temperature or a schedule for each of material and VOID. Depth stays fixed.
The benchmark records the phases and the temperature used on every step.
For example, use four steps each at 1.0, 0.75, 0.5 and 0.15:

```bash
out=data/output_ANCHORED_DEPTH_FIELD_04
python -u -m scripts.benchmark_anchored_temperatures \
  --checkpoint "$out/epoch-0001.pt" --out "$out/benchmark-e01-s16-material-schedule" \
  --steps 16 --depth-temperature 1.0 --void-temperature 1.0 \
  --material-temperature-schedule 1.0 0.75 0.5 0.15 --workers 4 --device cuda
```

Use `--void-temperature-schedule` instead of `--void-temperature` in inference
or benchmarking to schedule occupancy independently of material identity.
The same phase rules apply, including the final prefix decoding step.
Run both passes below to compare raw MC8 proposals and the 32-call refiner
with the same seeds on the 48 development briefs:

```bash
out=data/output_ANCHORED_DEPTH_FIELD_05
for mode in refined raw; do
  dest="$out/benchmark-e07-s16-dual-schedule"
  opts=()
  if [ "$mode" = raw ]; then
    dest="$dest-raw"
    opts=(--raw-only)
  fi
  python -u -m scripts.benchmark_anchored_temperatures \
    --checkpoint "$out/epoch-0007.pt" --out "$dest" "${opts[@]}" \
    --steps 16 --depth-temperature 1 --workers 4 --device cuda \
    --material-temperature-schedule 1 .75 .5 .15 \
    --void-temperature-schedule 2.5 1 .25 .05
done
```

## Stage 1: minimum-duration sampling without retraining

The anchored sampler defaults to `--duration-mode control` (unchanged).
For `scripts.anchored_design sample` or `benchmark`, use one of:

- `--duration-mode final`: constrain just the final endpoint.
- `--duration-mode early-final`: constrain the first half (rounded up) and final endpoint.
- `--duration-mode all`: constrain every proposed endpoint.

The default minimum is 20 nm per generated material run. Override with
`--min-layer-nm 15`, for example. Values round **up** to the 5 nm grid.
Constraints apply within each editable gap; they do not modify native anchor
thicknesses. Empty gaps remain legal, including capacities below the minimum.
By default there is no maximum layer count. With `--duration-mode final`,
use `--max-layers K` to cap the **sum** of generated material runs across
all editable gaps in a candidate. Anchors are excluded and runs on opposite
sides of an anchor count separately. Zero allows only empty gaps. Mixed intermediate DFM
states are not constrained, because the block update may use just part of an
endpoint. The final update uses the whole endpoint.

The decoder conditions the temperature-adjusted per-bin distribution on
legal runs followed by a single VOID suffix. It sums over all legal stopping
positions, including zero, rather than picking the old maximum-score stop
and then drawing materials independently. Thus the comparison also changes
stop selection. There are no learned transition scores. Forward filtering
and backward sampling run on CPU with double-precision log scores, even when
the denoiser is on CUDA. Use `--duration-viterbi` to maximize the full legal
endpoint score instead. This does not disable randomness in gap allocations
or DFM updates.

The optional count constraint leaves legal final samples unchanged. For
over-limit draws it samples a replacement from the joint legal distribution,
carrying a count state between gaps and tracing backwards across the stack.
It does not truncate a gap or change its capacity. With Viterbi the replacement
is the best legal stack. The additional CPU work and memory per rejected draw
scale linearly with K, summed gap capacity and the number of candidate materials.

To run the capped arm after the four-arm comparison below, use:

```bash
run=data/output_ANCHORED_DEPTH_FIELD_05
cap="$run/benchmark-e07-s16-duration-cap"
python -u -m scripts.benchmark_anchored_duration --cap-layers \
  --checkpoint "$run/epoch-0007.pt" --out "$cap" --workers 4 --device cuda
python -m scripts.plot_anchored_duration "$cap" --baseline "$run/benchmark-e07-s16-duration"
```

This uses each brief's own maximum (five for absorbers and six for filters)
and checks paired allocations and unchanged legal draws against the original run.

Reproduce the four-arm comparison (48 briefs, MC8, 16 steps, fixed depth
and VOID T=1, material T=1/.75/.5/.15). Requires the frozen development suite
and the TMM dependencies. Each arm scores all eight proposals separately
from the 32-call cleanup and refinement budget, using the same proposals.

```bash
run=data/output_ANCHORED_DEPTH_FIELD_05
out="$run/benchmark-e07-s16-duration"
python -u -m scripts.benchmark_anchored_duration \
  --checkpoint "$run/epoch-0007.pt" --out "$out" --workers 4 --device cuda
python -m scripts.plot_anchored_duration "$out"
```

Re-running the benchmark with the same protocol resumes missing briefs.
Results include per-brief JSON, summary JSON, comparison CSV and a PDF/PNG
dashboard. Generation times include decoder transfers and assembly; optical
scoring and refinement are timed separately.

## Anchored 05: structural training from Anchored 04 E1

This is a continuation, not a weights-only restart. Use the completed
`output_ANCHORED_DEPTH_FIELD_04/epoch-0001.pt` and the same finalized
`anchored_design_5m_v4` shards. The fork checks the parent configuration,
epoch, sample count, batch size, device type and dataset identity. It retains
AdamW, the 50M-sample LR horizon, RNG state and E1 history, records the parent
hash, and starts E2 in a separate directory. E1 is not an Anchored 05 result.

- The auxiliary continuity loss is the mean of same-material and boundary
  binary cross-entropies (only classes present). Agreement is the dot product
  of adjacent conditional material distributions. No pairs cross gaps or
  include VOID or padding. Weight: 0.1. Compare validation `base_loss`, not
  total `loss`, with 04; validation still uses ordinary block masks.
- Training retains the block masks. The 65/15/10/10 mixture requests no
  extra edit, a one-bin island, a 2-3 bin fragment, or a 1-4 bin interface
  shift per example. Edits require a legal visible site, stay within one gap
  and preserve at least one bin on both sides. They are disabled above noise
  time 0.8 and taper linearly to zero below 1/16. The separate defect RNG is
  checkpointed. These are training perturbations, not inference-time repairs.

From the HPC repo root, submit one H200 job for E2:

```bash
mkdir -p logs
sbatch jobscripts/train_anchored_depth_field_05.sh fork 2
```

If interrupted after a progress save, use `resume 2` instead of `fork 2`.
After E2 completes, submit `sbatch jobscripts/train_anchored_depth_field_05.sh resume 3`
for E3. Stop epochs are absolute, up to 10. Only one active writer per
output directory. Progress saves every 1,000 updates and at epoch boundaries.

### Direct MC8 evaluation

Use the original frozen suite, not a regenerated one. Once E2 is complete:

```bash
base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
out="$base/output_ANCHORED_DEPTH_FIELD_05"
srun -p gpu --nodes=1 --ntasks=1 --gres=gpu:1 --mem=32G --cpus-per-task=4 --cpu-bind=none \
  "$HOME/.venv/optollama/bin/python" -u -m scripts.benchmark_anchored_temperatures \
  --suite-dir "$base/anchored_development_v1" --checkpoint "$out/epoch-0002.pt" \
  --out "$out/e02-raw" --raw-only --device cuda --workers 4 --steps 16 \
  --depth-temperature 1 --void-temperature 1 --material-temperature-schedule 1 .75 .5 .15
```

Raw mode scores all eight draws per brief (384 exact TMM calls across 48
briefs), with no bare-stack fallback, geometric cleanup or thickness tuning.
Optical passes ignore fabrication limits. Valid nonempty passes require the
same draw to meet both sets of requirements. The corresponding MAE is only
over briefs with a valid nonempty draw; check coverage alongside it. Each
brief records every design, spectrum, goal check and geometry flag.
Remove `--raw-only` and switch to a new output directory for the original
32-call cleanup/refinement benchmark. Compare both modes against 04 at the
same epoch and sampling settings.

## Anchored 06: fabrication-aware E8 fork

Use the original `anchored_design_5m_v4` manifest (5M train, 10,240 validation)
and `output_ANCHORED_DEPTH_FIELD_05/epoch-0007.pt`. The launcher uses one H200,
batch 16, BF16, and a fixed 1e-5 LR. Stop epoch 8 means **one more epoch**.
The SHA-256, parent configuration, complete E7, batch size and dataset ID
must match. The new output is `output_ANCHORED_DEPTH_FIELD_06`.

```bash
mkdir -p logs
sbatch jobscripts/train_anchored_depth_field_06.sh fork 8
# Only after interruption with a saved 06 progress.pt:
# sbatch jobscripts/train_anchored_depth_field_06.sh resume 8
```

Inherited AdamW moments, RNGs and counters continue at step 2,187,500.
Only the new constraint projection and auxiliary boundary head start at zero.
The constraint RNG is independent and checkpointed. Saves are every 1,000
updates and at the epoch boundary. Compare the inherited `base_loss`, not
the new total loss, with 05. No data regeneration or TMM in the training loop.

- Keep all 05 supervision and corruption. Add balanced material-interface
  BCE (weight 0.05) on adjacent occupied bins in the same gap. The head
  supervises shared bin representations; it does not overwrite sampled bins.
- Independently draw a minimum of 2, 3, 4, 5 or 6 bins (10-30 nm, equal
  probability) and a shared maximum of 3, 5, 6, 10, 16, 24 or no limit
  (10%, 10%, 10%, 15%, 15%, 10%, 30%). A YAML `null` means no layer
  limit, not zero layers. All caps count generated runs across gaps only.
  The mixture describes draws **before** checking the reference. Never
  truncate or relabel a reference to satisfy the sampled constraints.
  Only feasible examples with capacity and a budget of at most 400 bins
  receive these conditions, with 25% dropout. Others remain in the batch
  without constraint inputs or structured loss.
- On a random subset of up to four feasible examples per batch of 16,
  add 0.05 times the negative log probability of *all legal fields* divided
  by total allocated bins in that subset. Capped rows combine per-gap
  count distributions. Uncapped rows instead use a bidirectional log-space
  scan with FP64 accumulation and first-order occupancy gradients, enforcing
  the sampled minimum and trailing VOID without a count dimension.
  Track `boundary_loss`, `structured_loss`, `eligible_fraction`,
  `structured_fraction` and `uncapped_fraction`. Fractions use the entire
  batch as denominator. Divide the last by `structured_fraction` when
  nonzero to see the uncapped share of actual structured supervision.

For capped inference use `--duration-mode final --min-layer-nm 20 --max-layers 5`.
Omit `--max-layers` for minimum-only decoding. The minimum is rounded
up to the 5 nm grid. Variable 06 checkpoints condition on both settings
throughout denoising, but only constrain the last endpoint in final mode.
Minimum-only conditioning uses a cap feature of -1; control mode omits
both inputs. Older fixed 06 checkpoints keep their previous behavior.
Fork from 05 E7 into an empty 06 directory; do not resume a fixed-06
training checkpoint with the new config.
For the matched 48 briefs, run both duration benchmarks on the same GPU
allocation with the frozen suite, then render the comparison:

```bash
base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
out="$base/output_ANCHORED_DEPTH_FIELD_06"
suite="$base/anchored_development_v1"
args=(--suite-dir "$suite" --checkpoint "$out/epoch-0008.pt" --workers 4 --device cuda)
python -u -m scripts.benchmark_anchored_duration "${args[@]}" --out "$out/e08-duration"
python -u -m scripts.benchmark_anchored_duration "${args[@]}" --out "$out/e08-cap" --cap-layers
python -m scripts.plot_anchored_duration "$out/e08-cap" --baseline "$out/e08-duration" --suite "$suite/suite.json"
```
