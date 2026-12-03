# Logistic-regression stacking

## Development-set selection

- Selected C: 0.01
- Selected threshold: 0.505
- OOF development accuracy: 56.05%
- OOF development MCC: 0.0548

## Test-set results

| Method | Accuracy | MCC |
|---|---:|---:|
| Logistic stacking | 49.46% | 0.0306 |
| Simple three-model average | 48.76% | 0.0025 |
| Always-rise baseline | 51.29% | 0.0000 |

The stacker and threshold were selected using development data. The test set was not used for model selection.

Caveat: base-model checkpoints were selected using development data, so this remains an exploratory stacking experiment.
