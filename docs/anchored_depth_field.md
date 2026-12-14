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
