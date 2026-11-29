# StockNet Experiment Results

This directory stores the prediction outputs and summaries produced by M4.

## Final corrected experiments

Use only these nine runs when reproducing the reported E0/E1/E2 results.

| Experiment | Description | Run folders |
|---|---|---|
| E0 | Raw normalized price features | e0g_gpu_seed42, e0g_gpu_seed43, e0g_gpu_seed44 |
| E1 | M2 GRU price encoder | e1g_gpu_seed42, e1g_gpu_seed43, e1g_gpu_seed44 |
| E2 | M3 TCN price encoder | e2_gpu_seed42, e2_gpu_seed43, e2_gpu_seed44 |

Each final run contains:

- `dev.csv`: development-set predictions.
- `test.csv`: test-set predictions.
- `summary.json`: configuration, seed, selected epoch, metrics and provenance metadata.

The final results use three random seeds (42, 43 and 44) per experiment.

## Historical, invalid or superseded runs

These folders are retained for experiment history. Do not include them in the final E0/E1/E2 aggregate results.

| Folders | Status / reason |
|---|---|
| `e0_seed42`, `e0_gpu_seed42–44` | Pre-fix E0 runs. |
| `e0fix_gpu_seed42` | Superseded by the corrected E0 seed 42 run. |
| `e0fix_gpu_seed43–44` | Empty GloVe file; embeddings were not loaded. |
| `e1_gpu_seed42–44` | Empty GloVe file; embeddings were not loaded. |

The empty-GloVe incident and correction are documented in `m4_workspace/README.MD`.

## Evaluation

From the repository root:

```bash
python m3_workspace/evaluate.py experiments/e0g_gpu_seed42/dev.csv --split dev
python m3_workspace/evaluate.py experiments/e0g_gpu_seed42/test.csv --split test
```

Replace the run folder to evaluate another experiment.

## Validation documentation

See:

- `m4_workspace/README.MD` for architecture, training protocol, results and HPC instructions.
- `m4_workspace/VALIDATION_REPORT.md` for the validation checks and their outcomes.

Historical experiment folders are deliberately retained for traceability.
