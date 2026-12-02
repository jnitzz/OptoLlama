# Run 09: revisable thickness with a VOID tail

Run 09 is a fresh Patch4 DFM experiment using the same optical inputs, all-MASK multiscale source, and 5 nm grid as Run 08. It uses all four Run 08 training shards (20M examples per epoch), 10,240 held-out examples, and a 50-epoch schedule. No Run 08 checkpoint is used to initialize it.

## Geometry

- The thickness head still learns the reference occupied depth. The material denoiser gets a separate, jittered thickness hint during training. Jitter is uniform in integer bins, `+/- HINT_JITTER_BINS`, and never larger than `SLACK_BINS`, so the clean stack always fits.
- The denoiser processes at most `min(hint + SLACK_BINS, 2000)` bins. The default margin is 100 bins (500 nm). The clean tail inside that capacity has label `VOID`; padding outside it is not part of the loss or flow. The DFM endpoint cross-entropy remains unweighted across occupied and VOID bins. Validation uses the reference as the hint and reports tail VOID accuracy and false VOID rate on material bins separately.
- At inference, each candidate draws its hint once. Material and VOID can be revised on every flow step, including within the hint itself. The final decode chooses the single prefix length with the strongest cumulative material-versus-VOID evidence. It does not truncate at the first isolated VOID sampled earlier in the trajectory.
- The output cannot grow past the allocated capacity. The 500 nm margin covers local thickness errors, not large underestimates. Exact-TMM output records the hint, the capacity, and the final thickness for each candidate. `--thickness-mode reference` and `--thickness-nm` supply hints, not fixed final thicknesses, for Run 09.

## HPC

From the repository root, submit a fresh job on one four-H200 node:

```bash
mkdir -p logs
sbatch jobscripts/train_open_vocab_dfm_void_patch4_09.sh
```

Append `--memory-check` to run a maximum-depth allocation probe without starting training. To continue Run 09 after the wall-time limit, pass `--resume` and the desired full Run 09 checkpoint (`open-vocab-depth-progress.pt` for mid-epoch or `open-vocab-depth-last.pt` for epoch-end). Run 09 writes to `data/output_DF_OPEN_VOCAB_DFM_VOID_PATCH4_09` by default.
