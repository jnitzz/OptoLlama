# Fixed-core solar-cell coatings

The fixed cell is never a design variable. The optical evaluator composes
`reverse(front coating) | fixed core | rear coating`. Both saved coating lists
are **core outward**. The core stays in physical front-to-rear order, uses its
original continuous thicknesses, and is never binned, perturbed, or shortened.
This workflow does not modify existing model architectures or checkpoints.

## Run the synthetic example

```bash
python -m pip install -e ".[coatings]"
python scripts/solar_coating.py search --budget 80 --output data/solar_demo/search.json
python scripts/solar_coating.py search --cell demo-effective --output data/solar_demo/effective.json
python scripts/solar_coating.py train --checkpoint data/solar_demo/best.pt --output data/solar_demo/training.json
python scripts/solar_coating.py sample --checkpoint data/solar_demo/best.pt --output data/solar_demo/samples.json
python scripts/solar_coating.py evaluate --checkpoint data/solar_demo/best.pt --output data/solar_demo/held-out.json
```

Add `--device cuda` **before** the subcommand to use a GPU for the neural model.
TMM uses the CPU reference solver from the optional `coatings` extra. The demo
uses synthetic constants and is not a calibrated solar-cell or simulation of
a fabrication process. Its tiny checkpoint demonstrates the interface, not
reliable zero-shot design on arbitrary devices.

## Plug in a device

Use [the demo recipe](../configs/solar_coating_demo.yaml) as the template.
The YAML can describe one inference cell or a manifest of training/validation/test
cells. Set `--recipe path/to/recipe.yaml` before the subcommand.

- Set `grid_nm: [start, stop, number_of_points]`. Each `nk` entry is a relative
  CSV path with `wavelength_nm,n,k` (the repo's other common wavelength headers
  are accepted), or an explicit constant pair `[n, k]`. No extrapolation across
  trusted wavelength limits is assumed. The default outer media are lossless air.
- Give `core` entries as `{material: ..., thickness_nm: ..., role: active}`
  or leave `role` as passive. Mark finite, phase-averaged glass with
  `coherent: false`; ordinary thin layers are coherent by default. View
  reversal also reverses the outer media. Half-spaces are lossless; planar,
  isotropic, passive optical constants are required.
- For effective data use `representation: effective` with a **single** slab
  and a specified fitted thickness. This is an approximate optical model.
  Active-layer absorption is unavailable and an `active_floor` is rejected.
  No layer-resolved or electrical claims follow from the effective fit.
- In each `views` entry set `side`, `angle_deg`, `polarization`
  (`s`, `p`, or `unpolarized`), and optionally `weight`. Put
  `target_csv: target.csv` in the view for real targets. Target columns are
  `wavelength_nm,R,A,T`; omit or leave a channel blank where it isn't a
  constraint. Do not retain `target_coating` alongside a target CSV: it is
  only for making a known synthetic target. Optional `bare_csv` lets the report
  check measured bare-cell agreement for that view.
- `coating.materials`, `enabled: [true, true]`, `max_layers`, `min_nm`,
  `max_nm`, and `max_added_nm` define what may be deposited. The total cap
  applies only to added coating thickness on both sides. A layer-resolved cell
  may set `active_floor: 0.95` to keep at least 95% of the bare active-layer
  absorption integral in each view. Supply `photon_flux_csv` with
  `wavelength_nm,photon_flux` for spectral photon weighting; otherwise the
  integral uses flat photon weighting, not a solar standard. This is an
  optical guardrail, not an EQE or power-efficiency model.

## Compare search and model warm starts

`search` covers single and double films independently on either side, plus a
separate joint arm. It uses bounded SLSQP with numerical thickness derivatives,
full-assembly scoring, optional absorption constraints, and coating-only jitter
on the winning design. The output includes the bare result, optima, power per
layer, and feasible error/thickness/complexity tradeoffs for each arm.

Run 07/09 standalone `samples.json` files can be passed as repeated
`--proposals path` flags. An incident-first front seed is reversed; a rear
seed is already core-outward. For the joint arm, a standalone proposal seeds
both sides. The legacy model does not see the core; its old optical scores are
ignored. A JSON from the new `sample` command works as well. Infeasible limits,
unknown materials, and an empty proposal bank are reported rather than silently
clipped. For comparable scoring, both arms get the same `--budget` of full
TMM calls; actual calls and search time are reported. To also compare at fixed
end-to-end time, pass `--seconds` and the measured `--proposal-seconds`.
That budget is checked before each TMM call and can overrun by one call.
Bare-cell and independent tolerance checks are excluded from both search budgets.

## Train on fixed cores

Label known pairs with `examples: [{front: [...], rear: [...]}]`, or enter a
`full_stack` in physical order and `core_slice: [start, stop]` to lock a
half-open contiguous layer range. The importer can also build a **sampled**
manifest from existing repo data without reusing spectra with incompatible
physics:

```bash
python scripts/solar_coating.py import-shards --shards data/your_shard.safetensors \
  --tokens data/your_tokens.json --materials-dir data/materials \
  --examples 100 --output data/solar_demo/imported.yaml
```

The importer groups by ordered core material family (including reversed
orientation). For real recipes, assign `family` explicitly so thickness
variants or related processes stay in a single split. All labels, bare rows,
and bounded coating augmentations get full-assembly labels from TMM. No real
cell data is required for the demo. Inverse training on actual cell families
requires representative recipes and optical constants.

## First HPC pilot

From the repository root on the cluster, with the OptoLlama environment active:

```bash
python -m pip install 'tmm>=0.2'
mkdir -p logs
sbatch jobscripts/train_fixed_core_pilot_01.sh
# Optional: add --constraint=H200 before the script path.
```

This is a fresh, single-GPU job (32 GiB host RAM, 12-hour wall-time limit).
It draws 384 cores from `realistic_10um_20M_train/{00,01,02,03}` under
`OPTOLLAMA_DATA_PATH` (default: `data` in the repo). It groups mirrored
ordered material sequences into one family and targets a 70/15/15 split.
Outer pieces of native stacks are retained as labels when legal, with up to
three layers per side, 20-180 nm per layer and 300 nm of coating total.
The pilot uses normal incidence, unpolarized light from both sides, a
400-870 nm TMM grid and 64 neural spectrum queries. It does not import the
real 10 nm recipe, its target, or any of its coating-search results.

Outputs are in `$OPTOLLAMA_DATA_PATH/output_FIXED_CORE_PILOT_01/job-<job-id>`:
`shard-recipes.yaml` (with source shard and row), `training.json`, `best.pt`,
and `held-out-shards.json`. The benchmark compares plain search with the same
search seeded by model proposals under a cap of 24 TMM calls per target per
arm (not counting the shared bare solve). Both arms use the same optimizer;
the seeded arm fills missing seeds from plain search. Actual calls, scores and
wall times (including proposal generation for the seeded arm) are reported.
Use the benchmark arm metrics, not the separate raw proposal score, for the
budget-matched comparison. Adjust `PILOT_CORES`, `PILOT_EPOCHS`,
`PILOT_AUGMENTATIONS` or `PILOT_TMM_BUDGET` in the submission environment as
needed. This trainer has no optimizer-state resume.

After training, keep the 10 nm case separate and test the saved weights:

```bash
job=YOUR_JOB_ID
out="${OPTOLLAMA_DATA_PATH:-$PWD/data}/output_FIXED_CORE_PILOT_01/job-$job"
srun -p gpu --nodes=1 --ntasks=1 --gres=gpu:1 --mem=8G --cpu-bind=none \
  "$HOME/.venv/optollama/bin/python" -u scripts/solar_coating.py \
  --recipe cases/transparentperovskiteglass/screen_10nm_two_sides.yaml --device cuda \
  sample --cell st-mapbi3-10nm-screen --require-held-out \
  --checkpoint "$out/best.pt" --output "$out/held-out-10nm.json" \
  --mc 64 --steps 16 --batch-size 16 --temperature 0.5
```

This zero-shot check uses the measurement recipe as-is, including its
two-layer-per-side limit, reflectance target and 95% active-absorption floor.
The stricter neutral-color and bare-transmission requirements from the
separate coating study are not training losses or guards in this command.
Novel core materials, millimeter-scale incoherent glass and wavelengths below
400 nm are outside the shard pilot's training distribution. For this reason
the 10 nm check is a transfer test, not the main selection benchmark.

The model uses separate variable-width Patch4 coating fields and one joint
attention pass per denoising step. It encodes the ordered intact cell, including
ports, coherence flags, and thickness descriptors. Per-side length priors
allocate capacity with slack; final VOID tails permit early stopping. Disabled
sides are masked in sampling and loss; all-MASK multiscale corruption runs
independently per side. Training uses clean endpoint CE plus weighted length CE
with optional coordinate windows; TMM is for targets and scoring, not gradients
through this trainer. The report tracks recovery, false VOID, tail accuracy
and hint error separately for both sides. The single-process trainer saves the
lowest validation loss model; no distributed training launcher or EMA is assumed.

`sample` rejects out-of-bounds raw designs (including fragmentation beyond
the layer cap) and records how many valid nonempty proposals remain. An empty
sample naturally means no coating. `evaluate` checks that held-out recipes and
families don't overlap training/validation. It reports inverse optical error
and falls back to the bare score if there is no feasible proposal. Arbitrary
recipe input does not imply generalization outside the training distribution;
the model has a configurable maximum candidate count and coating raster depth.

## Precomputed 100k shard trial

This is separate from the recipe pilot. It scans 500 deterministic rows from
each of the 200 source files (25,000 per folder), regenerating both views at
normal incidence on a 65-point 400-870 nm grid. This generator supports
**coherent air/air source stacks only**, not millimeter glass or other mixed
coherence recipes. It uses a batched Fresnel recursion with decaying waves,
and checks one assembly per input file against the exact reference TMM before
float16 storage. It does not read the shard's saved spectra. For this normal
incidence isotropic case, the two polarizations have identical powers.

Each accepted input becomes one label: a native legal outer stack when it
matches the sampled side mode, otherwise a bounded synthetic coating on a
native contiguous core. Side modes target a 1:1:1 front/rear/both mix among
nonempty coatings and about 5% bare examples overall. Empty source stacks are
counted and rejected. Mirrored and adjacent-identical-material core sequences
are assigned deterministically to an approximately 90/5/5 family split.
Related but nonidentical sequences can still cross splits. The measured 10 nm
recipe is not an input and remains a separate transfer test.

On the HPC, from the repository root, activate the OptoLlama environment:

```bash
python -c 'import tmm' || python -m pip install 'tmm>=0.2'
mkdir -p logs
base="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
dataset="$base/fixed_core_shards_100k"
run="$base/output_FIXED_CORE_SHARDS_100K/run-01"
python scripts/prepare_fixed_core_shards.py plan --out "$dataset" \
  --groups "$base"/realistic_10um_20M_train/{00,01,02,03} \
  --tokens "$base/realistic_02_test/tokens.json" --materials-dir "$base/materials"

# Set this to an available CPU partition from `sinfo -s`.
cpu_partition=YOUR_CPU_PARTITION
sbatch -p "$cpu_partition" --array=0-19%8 jobscripts/prepare_fixed_core_shards.sh "$dataset"
```

Once the array finishes, validate the shards and start GPU training separately:

```bash
python scripts/prepare_fixed_core_shards.py finalize --out "$dataset" &&
  sbatch --constraint=H200 jobscripts/train_fixed_core_shards.sh "$dataset" "$run" --epochs 5
```

`finalize` refuses incomplete arrays. It prints missing task IDs; resubmit
just those IDs with `--array` (or repeat the array; verified tasks are skipped).
Do not submit overlapping arrays for the same output directory. The GPU job
streams one shard at a time, evaluates denoising loss at epoch boundaries and
at sample-count intervals, and writes `progress.pt`, `best.pt`, and
`training.json`. TMM is not used in training or loss validation. After the old
job has stopped, resume from the last saved optimizer and shard position:

```bash
sbatch --constraint=H200 jobscripts/train_fixed_core_shards.sh "$dataset" "$run" \
  --epochs 5 --resume "$run/progress.pt"
```

`--epochs` is the total, not the additional epoch count. Keep the dataset,
batch size, architecture, LR and validation settings unchanged on resume.
This is a single-GPU trainer; GPU utilization and epoch time at full scale
should be measured. For the 20M **input** scan, plan in a fresh directory with
`--rows-per-file 0 --files-per-task 1` and submit `--array=0-199%8`. The number
of accepted rows is lower if a source row has no physical core; the train
split is smaller again. The full scan does not promise 20M training rows.

Run the optical benchmark separately so it doesn't delay resuming training:

```bash
srun -p gpu --constraint=H200 --nodes=1 --ntasks=1 --gres=gpu:1 --mem=8G --cpu-bind=none \
  python -u scripts/train_fixed_core_shards.py benchmark --data "$dataset" \
  --checkpoint "$run/best.pt" --out "$run/held-out-optics.json" --samples 32 --budget 24
```

This compares identical-budget plain and model-seeded search on cached held-out
targets, with exact TMM only for scoring proposals and optimization. It reports
empty, invalid, and valid nonempty proposal counts. Invalid-reason counts can
overlap. The original `solar_coating.py sample` command can also consume `best.pt`
for the separate 10 nm recipe; the measured recipe is not in the repository.
