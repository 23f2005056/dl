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
| `tune_grid.txt`, `tune_seeds.sh` | Tuning grid (lr × alpha, one `--set ...` line per config) and a Slurm array that runs one line per task. |
| `summarize_runs.py` | Groups run folders by config, mean ± std over seeds, ranked by dev MCC (`--show-test` only for final runs). |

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
`--run-name` (folder under `experiments/`, must not already exist), `--glove` (path to GloVe 50d file),
`--max-empty-days N` (0 = released code, tweets on every day; 5 = paper's 26,614-target set),
`--set KEY=VALUE` (override a `config.yml` model value, repeatable, e.g. `--set lr=0.0005 --set alpha=0.1`),
`--select best_dev|last` (`last` = original Executor behaviour, final epoch).

```bash
# paper set, tuned config, then rank configs on dev
python train.py --max-empty-days 5 --price-encoder gru --set lr=0.0005 --set alpha=0.5 --seed 42 --run-name tune/p5_gru_lr0.0005_a0.5_seed42
python summarize_runs.py '../experiments/tune/p5_*' '../experiments/e0p_gpu_seed*'
```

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

## Results on the released-code set (656 dev / 1,008 test; seeds 42/43/44, mean ± std)

Dev n = 656, test n = 1,008 samples per run. All runs: GloVe sha256
`2c57d2f550c0a44e85a53c2a307b986bb60835c82ea458192d7effe390ca5e54`, 19,481 / 29,867 tokens.
Validated by M3 at commit `a6da51c` (sample identities, labels, checkpoint tags).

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

## Paper evaluation set (26,614 targets)

The released `DataPipe.py` uses `max_threshold = 0`, so it drops every sample with a trading day that has
no tweets. That leaves only 4,987 / 656 / 1,008 train/dev/test samples. Allowing up to 5 empty days
(`--max-empty-days 5`) gives **exactly the paper's 20,339 / 2,555 / 3,720 = 26,614** samples.

| Split | 0 empty days | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| train | 4,987 | 3,772 | 3,963 | 4,679 | 1,904 | 1,034 |
| dev | 656 | 509 | 504 | 593 | 199 | 94 |
| test | 1,008 | 628 | 686 | 856 | 358 | 184 |

Code changes (defaults unchanged, so the earlier results reproduce exactly):

- `m2_workspace/date_alignment.py`, `sample_builder.py`: new `max_empty_steps` (default 0).
- `m1_workspace/mie.py`: attention weights masked by `msg_mask`, so a day with no tweets gives a zero
  tweet vector (no effect on days that have tweets).
- `train.py`: `--max-empty-days`, `--set`, `--select`. `summary.json` records `max_empty_days` and `select`.

## Hyperparameter tuning

The paper tuned on the dev set. We did the same, and **never used test for selection**.

- **Stage 1** (seed 42, paper set): lr ∈ {0.001, 0.0005, 0.0001} × alpha ∈ {0.1, 0.5, 0.9}, for E1 (GRU)
  and E2 (TCN). Configs are ranked by dev MCC (`summarize_runs.py`). Within a run, the checkpoint is
  still chosen by dev accuracy, then dev MCC.
- **Stage 2:** the best config per encoder was rerun on seeds 43 and 44.
- E0 was kept at the paper's own (already tuned) settings: lr 0.001, alpha 0.5.

Stage 1, dev MCC (seed 42):

| lr \ alpha | GRU 0.1 | GRU 0.5 | GRU 0.9 | TCN 0.1 | TCN 0.5 | TCN 0.9 |
|---|---|---|---|---|---|---|
| 0.001 | 0.007 | 0.020\* | 0.071 | **0.034** | 0.011\* | 0.003 |
| 0.0005 | 0.032 | **0.077** | 0.072 | 0.013 | 0.013 | 0.011 |
| 0.0001 | −0.003 | 0.015 | 0.006 | −0.013 | −0.021 | 0.003 |

\* mean over seeds 42/43/44 (default config).

## Final results on the paper set (seeds 42/43/44, mean ± std)

Dev n = 2,555, test n = 3,720. Test was looked at only for these final runs.

| Model | lr, alpha | Dev acc % | Dev MCC | Test acc % | Test MCC |
|---|---|---|---|---|---|
| Paper (StockNet HedgeFundAnalyst) | 0.001, tuned | — | — | 58.23 | 0.0808 |
| Always-rise baseline | — | — | — | 51.29 | 0 |
| E0 raw prices | 0.001, 0.5 | 55.56 ± 0.18 | 0.033 ± 0.017 | 49.35 ± 0.98 | 0.021 ± 0.032 |
| E1 GRU, default | 0.001, 0.5 | 54.18 ± 1.36 | 0.020 ± 0.017 | 50.65 ± 1.71 | 0.045 ± 0.044 |
| E1 GRU, tuned | 0.0005, 0.5 | 54.83 ± 0.62 | 0.024 ± 0.048 | 49.90 ± 1.99 | 0.019 ± 0.032 |
| E2 TCN, default | 0.001, 0.5 | 55.45 ± 0.05 | 0.011 ± 0.010 | 48.74 ± 0.07 | −0.000 ± 0.005 |
| E2 TCN, tuned | 0.001, 0.1 | 55.07 ± 0.55 | 0.016 ± 0.018 | 49.36 ± 1.09 | 0.008 ± 0.028 |

Runs: `e0p_gpu_seed42–44` and `tune/p5_<enc>_lr<lr>_a<alpha>_seed<seed>`.

**Findings**

- **The tuning gains were seed noise.** The best single-seed configs (GRU 0.077, TCN 0.034 dev MCC) fell
  to 0.024 and 0.016 when averaged over 3 seeds. No configuration beats E0 on dev by more than one std.
- lr 0.0001 is too slow for 15 epochs: dev MCC was about 0 for both encoders.
- **Neither price encoder (GRU, TCN) clearly improves on raw prices.**
- **All models score near chance on test** (MCC 0.00–0.05), below always-rise and the paper's 58.23%.
  Exact reproduction is not possible, because the original code sets no seed and the paper reports a
  single run.
- The released-code set (656 / 1,008, above) and the paper set lead to the same conclusion.

**Future work:** a FinBERT text encoder in place of frozen GloVe + BiGRU; a multi-seed tuning sweep
(including E0, `kl_lambda_anneal_rate` and `dropout_vmd_in`); more epochs for low learning rates.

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
cd ~/project/dl && git pull origin main
# GloVe is not in git and the cluster has no internet: download glove.twitter.27B.zip on a laptop,
# extract the 50d file, scp it to /scratch/$USER/glove/, symlink it into stocknet-code/res/.
wc -l stocknet-code/res/glove.twitter.27B.50d.txt    # 1193517
cd m4_workspace && sbatch e2_seeds.sh && squeue -u $USER
```

- Partition `rtx`, `QOSMaxGRESPerUser` = 1 GPU, so array tasks run one at a time (about 5 min each on
  the released-code set, about 15 min on the paper set).
- Account `msai-ai-dl` is required (`sbatch -A msai-ai-dl`); 30 h GPU budget per user, at most 10 submitted
  jobs (array tasks count separately). Short `--time` limits start sooner (backfill), so prefer several
  ~1 h jobs over one long one.
- Logs: `~/logs/<job>-<seed>-<taskjobid>.out` (`%j` is each task's own job ID). Stdout is buffered.
- `git pull` aborts if untracked copies of committed results exist on the cluster: delete those
  copies (they are already in git) and pull again.
- A cancelled job can leave an empty run folder; delete it before resubmitting (`--run-name` must be new).
- Copy results back only after `squeue` is empty; an early `scp` copies a folder without CSVs.
