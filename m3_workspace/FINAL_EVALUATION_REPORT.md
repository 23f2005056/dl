# M3 final E0/E1/E2 evaluation

This report uses only the nine final prediction exports merged to `main` in
PR #5 (`2cfa029`): `experiments/e0g_gpu_seed{42,43,44}`,
`experiments/e1g_gpu_seed{42,43,44}`, and
`experiments/e2_gpu_seed{42,43,44}`. The earlier `e0fix_gpu_seed43/44`
and `e1_gpu_seed42/43/44` runs used an empty GloVe file and are excluded.

## Reproduce the checks

From the repository root, with the project's Python environment:

```powershell
.\.venv\Scripts\python.exe m3_workspace\compare_final_runs.py
```

The script calls M3's `evaluate.py` for every CSV. It checks split and target
dates, duplicate stock/date keys, movement labels against the source price
files, the 656 dev and 1,008 test sample counts, identical sample identities
and labels across runs, checkpoint tags against each summary's selected dev
epoch, probability/decision consistency, identical model configuration, and
GloVe metadata. The original reference sample set was separately checked
against M2's complete loader during the seed-42 handoff. Class 1 is **rise**;
the confusion matrix order is `[[TN, FP], [FN, TP]]`.

## Three-seed comparison

Values are mean ± sample standard deviation over seeds 42, 43, and 44.

| Model | Dev accuracy | Dev MCC | Test accuracy | Test MCC |
|---|---:|---:|---:|---:|
| E0: raw prices | 55.74 ± 1.08% | 0.130 ± 0.034 | 47.82 ± 3.58% | −0.001 ± 0.035 |
| E1: GRU prices | 57.47 ± 0.93% | 0.148 ± 0.018 | 46.00 ± 1.10% | −0.023 ± 0.007 |
| E2: TCN prices | 55.79 ± 0.79% | 0.114 ± 0.017 | 46.96 ± 0.58% | −0.025 ± 0.009 |
| Always predict rise | — | — | 57.44% | 0 |

The test set has 579 rises among 1,008 samples. Relative to E0, E1's
per-seed test accuracy differences are 0.00, −4.76, and −0.69 percentage
points. E2's are +1.88, −5.26, and +0.79 points. Neither price encoder
improves test accuracy consistently, and all three mean test accuracies fall
below the always-rise baseline. Test MCC is near zero or negative despite
positive dev MCC. The data support a completed architecture and experiment
comparison, not a performance-level reproduction of the paper.

## Test results by seed

| Model | Seed | Selected epoch | Accuracy | MCC | Precision | Recall | F1 | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| E0 | 42 | 1 | 44.84% | 0.021 | 60.36% | 11.57% | 19.42% | `[[385,44],[512,67]]` |
| E0 | 43 | 11 | 51.79% | 0.019 | 58.26% | 56.65% | 57.44% | `[[194,235],[251,328]]` |
| E0 | 44 | 6 | 46.83% | −0.042 | 55.04% | 40.59% | 46.72% | `[[237,192],[344,235]]` |
| E1 | 42 | 15 | 44.84% | −0.018 | 55.67% | 19.52% | 28.90% | `[[339,90],[466,113]]` |
| E1 | 43 | 13 | 47.02% | −0.021 | 56.10% | 35.75% | 43.67% | `[[267,162],[372,207]]` |
| E1 | 44 | 12 | 46.13% | −0.032 | 55.26% | 32.64% | 41.04% | `[[276,153],[390,189]]` |
| E2 | 42 | 12 | 46.73% | −0.015 | 56.40% | 31.95% | 40.79% | `[[286,143],[394,185]]` |
| E2 | 43 | 8 | 46.53% | −0.029 | 55.52% | 34.72% | 42.72% | `[[268,161],[378,201]]` |
| E2 | 44 | 7 | 47.62% | −0.030 | 55.76% | 42.66% | 48.34% | `[[233,196],[332,247]]` |

## Provenance and limits

All nine `summary.json` files record the same GloVe SHA-256,
`2c57d2f550c0a44e85a53c2a307b986bb60835c82ea458192d7effe390ca5e54`,
file size 510,889,212 bytes, and 19,481 matched tokens out of the 29,867
vocabulary entries. E0 seed 42 recorded this during its rerun; the other
eight entries were backfilled from named HPC Slurm logs. M3 verified the
summary fields agree; the HPC file and logs are not available here for an
independent hash or log audit. The CSV checkpoint tags match the selected
epochs, but checkpoint weights are not tracked in the repository, so this
report validates exported predictions rather than rerunning inference.
