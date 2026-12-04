# TMM-supervised stack editor

This pilot freezes a Run 08 checkpoint and learns one edit pass on each of its
proposals. It neither changes generator weights nor runs TMM in the training
loop. It can later be tested on native Run 09 proposals.

- Proposals are saved in MC order, with target RAT and exact-TMM scores on the
  full grid. The editor sees the spectrum, wavelength coordinates, candidate
  n/k curves, angle, polarization, and the complete ordered stack.
- The teacher first moves boundaries on the 5 nm grid. From that result, it
  compares bounded boundary-only search against a joint branch with deletion,
  neighbor merges, relabeling, and suffix cropping. Both branches have the same
  per-round cap on fresh TMM trials, not necessarily the same actual number of
  distinct trials. The selected label may come from either branch; the report
  keeps both arms separate. Labels never replace the proposal with its reference
  stack. A simpler edit can use a small MAE tolerance, with independent R, A, T
  guard limits and optional repeated `--guard-band LOW HIGH` checks.
- Training holds out whole targets from the **training split**, keeps no-op
  labels, and supervises edit actions, relabeled materials, and residual
  thickness. The output remains on the 5 nm grid under the 10 um cap.
- Held-out evaluation scores exactly four original and four edited stacks,
  never selecting from their union. It reports mean and p90 best-of-four RAT
  MAE, winning material-run counts, and per-candidate regression rate. Empty
  proposals pass through unchanged; this editor cannot insert new runs.

## HPC pilot (one H200)

Run from the repository root. Start with 1,024 training-split targets (4,096
proposals), at temperature 0.1. This is a pilot, not a production training
budget. The launcher's preparation stage copies the generator checkpoint to
pin it for every stage.

```bash
mkdir -p logs
data_root="${OPTOLLAMA_DATA_PATH:-$PWD/data}"
src="$data_root/output_DF_OPEN_VOCAB_DFM_LENGTH_PATCH4_08/open-vocab-depth-best.pt"
out="$data_root/output_STACK_EDITOR_08_$(date +%y%m%d-%H%M%S)"

prep=$(sbatch --parsable --job-name=editor08-prepare jobscripts/train_stack_editor.sh prepare "$out" "$src" 1024 10000000) &&
fit=$(sbatch --parsable --dependency="afterok:${prep%%;*}" --job-name=editor08-train jobscripts/train_stack_editor.sh train "$out" 12) &&
sbatch --dependency="afterok:${fit%%;*}" --job-name=editor08-test jobscripts/train_stack_editor.sh test "$out" 512
```

Inspect `train-labels.json` for teacher headroom and `editor/history.json` for
supervised training. The test job writes a timestamped `test-512-*/editor-results.json`
with full per-candidate scores and edited stacks. Only the test split is used for
the 512-target result. Do not tune the editor or teacher against those results.

The stages can be submitted separately. Use the same
`OPTOLLAMA_EDITOR_TEMPERATURE` for prepare and test; the default is 0.1.
To repeat with Run 09, set `OPTOLLAMA_GENERATOR_CONFIG` to
`configs/depth_field_open_vocab_dfm_void_patch4_09.yaml`, select that run's
checkpoint, and use a new output directory. To test transfer of an existing
editor without retraining, use the `evaluate` subcommand with a held-out Run 09
proposal export and the existing editor checkpoint.

The label and benchmark stages use the repository's exact TMM solver on CPU by
default; `OPTOLLAMA_EDITOR_TMM_DEVICE=cuda` is optional. Data preparation is
the expensive stage and its runtime depends on fragmentation and search budget.
The launcher is single-process; requesting more GPUs will not parallelize it.
