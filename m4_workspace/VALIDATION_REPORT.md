# M4 Experiment Validation Report

## 1. Scope

This report documents the validation of the nine corrected M4 experiments:

- E0: Raw price features
- E1: GRU price encoder
- E2: TCN price encoder

Each experiment was executed with seeds 42, 43 and 44.

Only the following runs are used for final results:

| Experiment | Run folders |
|---|---|
| E0 | e0g_gpu_seed42, e0g_gpu_seed43, e0g_gpu_seed44 |
| E1 | e1g_gpu_seed42, e1g_gpu_seed43, e1g_gpu_seed44 |
| E2 | e2_gpu_seed42, e2_gpu_seed43, e2_gpu_seed44 |

## 2. Individual CSV validation

All 18 prediction CSV files were evaluated using:

`m3_workspace/evaluate.py`

Results:

| Split | Samples per run | Files checked | Result |
|---|---:|---:|---|
| Dev | 656 | 9 | PASS |
| Test | 1,008 | 9 | PASS |

The evaluator checked split dates, duplicate samples, binary labels and predictions, and consistency of ground-truth labels with the original price movements.

## 3. Cross-run sample identity and label validation

All nine runs were compared using `(stock, target_date)` as the sample identity.

| Check | Dev | Test |
|---|---:|---:|
| Samples per run | 656 | 1,008 |
| Runs compared | 9 | 9 |
| Missing samples | 0 | 0 |
| Extra samples | 0 | 0 |
| Ground-truth label mismatches | 0 | 0 |

All runs contain identical sample identities and labels.

Some CSV files have different row ordering. This does not affect sample identity or label consistency.

## 4. GloVe provenance

All nine corrected run summaries report:

| Property | Value |
|---|---|
| File | glove.twitter.27B.50d.txt |
| File size | 510,889,212 bytes |
| SHA256 | 2c57d2f550c0a44e85a53c2a307b986bb60835c82ea458192d7effe390ca5e54 |
| Tokens loaded | 19,481 |
| Vocabulary size | 29,867 |
| Embedding dimension | 50 |

The SHA256 fingerprint, file size and token counts are consistent across the nine summaries.

Provenance qualification: Some run summaries contain GloVe metadata backfilled from HPC job logs. These entries record that the GloVe file was unchanged since the run. Therefore, the metadata is not claimed to have been directly recorded during every individual training run.

## 5. Checkpoint and metric consistency

For all nine runs:

- The dev and test CSVs use the same selected checkpoint.
- Each CSV contains predictions associated with one checkpoint.
- Recomputed development accuracy matches `summary.json`.
- Recomputed development MCC matches `summary.json`.

All nine runs passed these checks.

Selected epochs:

| Experiment | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| E0 | 1 | 11 | 6 |
| E1 | 15 | 13 | 12 |
| E2 | 12 | 8 | 7 |

The audit verifies consistency between saved predictions, checkpoint tags and recorded development metrics. It does not independently replay every epoch to prove the checkpoint-selection decision.

## 6. Final experiment results

The reported results are mean ± sample standard deviation across three seeds.

| Model | Dev accuracy | Dev MCC | Test accuracy | Test MCC |
|---|---:|---:|---:|---:|
| Always-rise baseline | — | — | 57.44% | 0.000 |
| E0 Raw | 55.7 ± 1.1% | 0.130 ± 0.034 | 47.8 ± 3.6% | -0.001 ± 0.035 |
| E1 GRU | 57.5 ± 0.9% | 0.148 ± 0.018 | 46.0 ± 1.1% | -0.023 ± 0.007 |
| E2 TCN | 55.8 ± 0.8% | 0.114 ± 0.017 | 47.0 ± 0.6% | -0.025 ± 0.009 |

## 7. Interpretation

All three models show weak predictive signal on the development set. This signal does not transfer successfully to the test set.

All three models have test accuracy below the always-rise baseline, and their test MCC values are close to zero or negative.

The experiments do not demonstrate a reliable test-set improvement from replacing raw price features with either the GRU or TCN price encoder.

These are the observed findings; they should not be interpreted as proof that price encoders cannot help under other configurations or datasets.

## 8. Overall validation conclusion

The nine corrected experiments passed:

- Individual M3 CSV evaluation.
- Cross-run sample identity checks.
- Cross-run ground-truth label checks.
- GloVe fingerprint and token-count consistency checks.
- Checkpoint-tag consistency checks.
- Development metric reproduction checks.

The GloVe provenance qualification and the limits of the checkpoint audit are documented above.

No training was rerun as part of this validation.
