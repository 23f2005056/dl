# M4: Training, checkpoint selection and experiments (E0 / E1 / E2)

M4 trains StockNet on M2's batches with M1's model, picks the checkpoint on **dev only**, and writes
per-split prediction CSVs for M3's evaluator (`m3_workspace/evaluate.py`).

## Files

| File | Purpose |
|---|---|
| `train.py` | Entry point. Builds M2 batches, M1 `StockNet` (MIE → VMD → ATA) with frozen GloVe, trains, selects best dev epoch, writes `dev.csv`, `test.csv`, `summary.json`. |
| `vmd.py` | Variational Movement Decoder, port of `Model.py` `_create_vmd_with_zh_rec` (386-503) and `_z` (750-759). |
| `losses.py` | StockNet generative ATA objective (`Model.py:633-649`) and KL annealing (`703-712`). |
| `predict.py` | `write_csv`: `split,stock,target_date,y_true,y_pred,p_rise,checkpoint`. |
| `e2_integration.py` | E2: MIE tweet vector `[B,5,100]` + M3 `PriceTCN` `[B,5,50]` → VMD input `[B,5,150]`. |
| `e0_seeds.sh`, `e0fix_seeds.sh`, `e1_seeds.sh`, `e2_seeds.sh` | Slurm array jobs, seeds 42/43/44, one GPU each. |

## Experiments

| ID | `--price-encoder` | Price representation fed to VMD | VMD `x_size` |
|---|---|---|---|
| E0 | `raw` | 3 raw normalized prices (high, low, close) concatenated with tweet vector, as in original | 103 |
| E1 | `gru` | M2 `GRUPriceEncoder` → 50-d, concatenated with 100-d tweet vector | 150 |
| E2 | `tcn` | M3 causal `PriceTCN` (2 layers, kernel 2, dilations 1,2, 32→50 ch) → 50-d, concatenated | 150 |

All other hyperparameters come from `stocknet-code/src/config.yml` (Adam lr 0.001, clip 15, batch 32,
15 epochs, KL anneal rate 0.005, alpha 0.5, dropout_vmd_in 0.3). Word embeddings: frozen
`glove.twitter.27B.50d.txt`, 19,481 / 29,867 vocab tokens matched.

## Usage

From `m4_workspace/` with the project venv active:

```bash
# smoke test: overfit 5 real samples (expect train acc >= 0.9)
python train.py --price-encoder tcn --overfit 5 --stocks AAPL

# full run
python train.py --price-encoder raw|gru|tcn --seed 42 --run-name e2_gpu_seed42
```

Options: `--seed`, `--epochs` (default from config), `--stocks` (comma-separated subset),
`--run-name` (folder under `experiments/`, must not already exist), `--glove` (path to GloVe 50d file).

Outputs in `experiments/<run-name>/`: `dev.csv`, `test.csv`, `summary.json` (seed, encoder, git hash,
GloVe sha256/size/tokens loaded, config, best epoch, best dev metrics), plus `best_dev_model.pt` and
`tb/` (not committed).

Evaluate (from `dl/`):

```bash
python m3_workspace/evaluate.py experiments/<run>/dev.csv --split dev
python m3_workspace/evaluate.py experiments/<run>/test.csv --split test
```

## Protocol

- **Checkpoint selection on dev only.** After every epoch the dev set is scored; the epoch with the
  best (dev accuracy, then dev MCC) is saved as `best_dev_model.pt`. Test is scored once, at that
  checkpoint. This deliberately differs from the original `Executor.py:189-199`, which restores the
  latest checkpoint.
- Dev/test are predicted with batch size 1, as in the original.
- 3 seeds (42, 43, 44) per experiment; reported as mean ± sample std.
- `train.py` refuses to run if the GloVe file is missing or looks empty/truncated, and logs
  `[GloVe] sha256 ... tokens_loaded N/29867`.

## Results (seeds 42/43/44, mean ± std)

Dev n = 656, test n = 1,008 samples per run. All runs: GloVe sha256
`2c57d2f550c0a44e85a53c2a307b986bb60835c82ea458192d7effe390ca5e54`, 19,481 / 29,867 tokens.
Validation evidence is documented in
[`VALIDATION_REPORT.md`](VALIDATION_REPORT.md). All 18 prediction CSV files passed
the M3 evaluator. Cross-run sample identities and ground-truth labels match across
all nine corrected runs. Checkpoint tags and recorded development accuracy/MCC
were also independently checked. GloVe fingerprints and token counts are consistent
across all nine summaries; metadata for some runs was backfilled from HPC logs,
as documented in the validation report.

| Model | Dev acc % | Dev MCC | Test acc % | Test MCC | Runs |
|---|---|---|---|---|---|
| Always-rise baseline | — | — | 57.44 | 0 | — |
| E0 raw prices | 55.7 ± 1.1 | 0.130 ± 0.034 | 47.8 ± 3.6 | −0.001 ± 0.035 | `e0g_gpu_seed42–44` |
| E1 GRU price encoder | 57.5 ± 0.9 | 0.148 ± 0.018 | 46.0 ± 1.1 | −0.023 ± 0.007 | `e1g_gpu_seed42–44` |
| E2 TCN price encoder | 55.8 ± 0.8 | 0.114 ± 0.017 | 47.0 ± 0.6 | −0.025 ± 0.009 | `e2_gpu_seed42–44` |

**Findings**

- All three models learn a weak signal on dev (MCC ≈ 0.11–0.15), but it does not transfer to test
  (MCC ≈ 0). Test accuracy is below the always-rise baseline, because the models lean towards "fall" in a test
  period with more rises (579 / 1,008).
- Neither price encoder gives a consistent test gain over raw prices; differences are within about 1–2 std.
- The best dev epoch is often early (E0 seed 42 picked epoch 1; dev MCC fell to 0.05 by epoch 15),
  so the model starts to overfit quickly and dev-based selection matters.
- Runs are deterministic per seed: rerunning E0 seed 42 reproduced identical predictions.
- The paper reports 58.23% test accuracy; the gap remains and is documented (agreed at G4).

## Invalid or superseded runs (kept for the record, do not use)

| Folder | Reason |
|---|---|
| `e0_seed42`, `e0_gpu_seed42–44` | Pre-fix E0 (before M1's ss_index / GloVe / dual-ATA fixes). |
| `e0fix_gpu_seed42` | Valid, but superseded by identical `e0g_gpu_seed42` (which records the GloVe checksum). |
| `e0fix_gpu_seed43`, `e0fix_gpu_seed44` | GloVe file on HPC was empty → random frozen embeddings (`Initialized 0/29867`). |
| `e1_gpu_seed42–44` | Same empty-GloVe issue. |

**GloVe incident:** `stocknet-code/res/glove.twitter.27B.50d.txt` on the HPC was a symlink to a 0-byte
file, so 5 of 6 earlier E0/E1 runs trained with random embeddings while still exiting successfully.
The file was restored (1,193,517 lines), affected runs were redone, and `train.py` now fails fast on an
empty file and records the file's sha256 in every `summary.json`.

## HPC setup

```bash
module load python
source /scratch/$USER/envs/stocknet/bin/activate
cd ~/project/dl && git pull origin M4
# GloVe is not in git and the cluster has no internet: download glove.twitter.27B.zip on a laptop,
# extract the 50d file, scp it to /scratch/$USER/glove/, symlink it into stocknet-code/res/.
wc -l stocknet-code/res/glove.twitter.27B.50d.txt    # 1193517
cd m4_workspace && sbatch e2_seeds.sh && squeue -u $USER
```

- Partition `rtx`, `QOSMaxGRESPerUser` = 1 GPU, so array tasks run one at a time (about 5 min each).
- Logs: `~/logs/<job>-<seed>-<taskjobid>.out` (`%j` is each task's own job ID). Stdout is buffered.
- `git pull` aborts if untracked copies of committed results exist on the cluster: delete those
  copies (they are already in git) and pull again.
- A cancelled job can leave an empty run folder; delete it before resubmitting (`--run-name` must be new).
- Copy results back only after `squeue` is empty; an early `scp` copies a folder without CSVs.
