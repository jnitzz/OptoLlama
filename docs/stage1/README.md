# Stage 1 · Conditional design on the 5 nm grid

Run from the repository root in an environment with the [project dependencies](../../pyproject.toml) and pytest. [Study design, checks and limitations](DESIGN.md) · [Manual HPC handover](HPC.md) · [5M training pair, seed 3](5M.md).

Training loads [base.yaml](../../configs/stage1/base.yaml), the selected profile and repeated dotted `--set` overrides. The optional positional method overrides `EXPERIMENT.METHOD`. The two options are `masked` and `uniform`.

For 256, 512 and 1,024 sampling steps with existing checkpoints, see [fractional-time evaluation](FRACTIONAL.md).

## Local checks

```sh
python -m pytest tests/test_stage1.py -q
python -m pytest tests -q -rs
```

The focused tests create temporary optical tables and synthetic shards. The following runs use the local material tables and vocabulary listed in the handover. The toy problem maps two simulated spectra to two 80 nm films. Use it to check conditioning and sampling.

```sh
python -m optollama.stage1.train tiny masked
python -m optollama.stage1.train tiny uniform
python -m optollama.stage1.train overfit masked --set EXPERIMENT.RUN=fit
python -m optollama.stage1.train overfit uniform --set EXPERIMENT.RUN=fit
```

## Real-data smoke test on CPU

Uses 12 training rows, four validation rows, two separate evaluation rows and one artificial filter. Both methods have 74,996 parameters and use the full 2,000-bin depth grid. No downloads.

```sh
python -m optollama.stage1.train local masked --set EXPERIMENT.RUN=example
python -m optollama.stage1.train local uniform --set EXPERIMENT.RUN=example
python -m optollama.stage1.evaluate runs/stage1/example-masked-s3 --config configs/stage1/smoke.yaml
python -m optollama.stage1.evaluate runs/stage1/example-uniform-s3 --config configs/stage1/smoke.yaml
python scripts/stage1_analysis.py runs/stage1/example-masked-s3/eval-smoke-step4.json runs/stage1/example-uniform-s3/eval-smoke-step4.json --out runs/stage1/example-report
```

For a local BF16 GPU, append `--set OPTIMIZATION.DEVICE=cuda --set OPTIMIZATION.BF16=true` to training and `--device cuda` to evaluation. Give each fresh pair a new `EXPERIMENT.RUN`. Resume an interrupted run by repeating the same training command with `--resume`. Re-evaluate under a fresh name using e.g. `--set name=large --set "budgets=[1,5,10,20]"`. Use the same settings for each method.

Training writes resolved configuration, provenance, history and an atomic rolling checkpoint to `runs/stage1/<run>-<method>-s<seed>/`. Evaluation saves predictions, exact material runs, constraints, timing and scores in JSON. Analysis needs only NumPy, Matplotlib 3.7+ and the JSON files. Open `comparison.png`, `constraints.png`, `median.png`, `worst.png`, optional `failure.png` and `summary.json` in the report directory. Smoke results carry no comparative scientific weight.
