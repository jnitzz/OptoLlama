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
