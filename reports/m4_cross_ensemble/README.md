# Cross-model ensemble validation

## Fixed configuration

- E0 weight: 0.40
- GRU weight: 0.50
- TCN weight: 0.10
- Threshold: 0.475 (selected on development data)
- Test observations: 3720

## Per-seed results

| Seed | Test accuracy | Test MCC | Predicted rise rate |
|---:|---:|---:|---:|
| 42 | 52.45% | 0.0546 | 40.89% |
| 43 | 50.38% | 0.0536 | 8.06% |
| 44 | 49.44% | 0.0124 | 12.34% |

## Three-seed ensemble

- Test accuracy: 50.78%
- Test MCC: 0.0445
- Predicted rise rate: 16.37%
- Always-rise accuracy: 51.29%
- Accuracy difference: -0.51 percentage points

## Paired bootstrap uncertainty

- Repetitions: 5000
- 95% interval for accuracy difference: -3.49 to 2.50 percentage points
- Fraction of bootstrap samples above zero: 0.364

> This is a paired row bootstrap. Stock/date observations may be dependent, so the interval is approximate and should not be interpreted as definitive statistical proof.

## Reproducibility

Weights and threshold were fixed from development-set selection. No test-set tuning was performed in this validation script.
