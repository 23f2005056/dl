"""Validate and compare the nine GloVe-corrected E0/E1/E2 prediction exports.

Run from any directory with ``python m3_workspace/compare_final_runs.py``.
This checks the exported predictions; checkpoint weights and HPC logs are not
included in the repository.
"""

import csv
import json
from pathlib import Path
from statistics import mean, stdev

from evaluate import evaluate


PROJECT = Path(__file__).resolve().parents[1]
RUNS = {"E0": ("e0g", "raw"), "E1": ("e1g", "gru"), "E2": ("e2", "tcn")}
EXPECTED_N = {"dev": 656, "test": 1008}
GLOVE_SHA256 = "2c57d2f550c0a44e85a53c2a307b986bb60835c82ea458192d7effe390ca5e54"


def read_run(model, seed, split, reference_keys, reference_config):
    prefix, encoder = RUNS[model]
    name = f"{prefix}_gpu_seed{seed}"
    folder = PROJECT / "experiments" / name
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if summary["seed"] != seed or summary["price_encoder"] != encoder:
        raise ValueError(f"wrong seed or price encoder in {name}")
    glove = summary["glove"]
    if (glove["glove_sha256"] != GLOVE_SHA256
            or glove["glove_bytes"] != 510889212
            or glove["glove_tokens_loaded"] != 19481
            or glove["vocab_size"] != 29867):
        raise ValueError(f"wrong GloVe provenance in {name}")
    if reference_config is not None and summary["config"] != reference_config:
        raise ValueError(f"configuration differs in {name}")

    with (folder / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    result = evaluate(rows, split)  # validates unique keys, split and source price labels
    if result["n"] != EXPECTED_N[split]:
        raise ValueError(f"unexpected {split} sample count in {name}")
    keys = {(r["stock"], r["target_date"], r["y_true"]) for r in rows}
    if reference_keys is not None and keys != reference_keys:
        raise ValueError(f"sample identities or labels differ in {name}/{split}")
    checkpoint = f"{name}/best_dev_model.pt@epoch{summary['best_epoch']}"
    if {r["checkpoint"] for r in rows} != {checkpoint}:
        raise ValueError(f"checkpoint tag differs in {name}/{split}")
    if any(not 0 <= float(r["p_rise"]) <= 1
           or (float(r["p_rise"]) >= 0.5) != bool(int(r["y_pred"]))
           for r in rows):
        raise ValueError(f"probability and prediction disagree in {name}/{split}")
    if split == "dev" and result != summary["best_dev"]:
        raise ValueError(f"dev metrics differ from summary in {name}")
    return result, keys, summary["config"]


def main():
    results = {}
    reference_keys = {"dev": None, "test": None}
    reference_config = None
    for model in RUNS:
        for seed in (42, 43, 44):
            for split in EXPECTED_N:
                result, keys, config = read_run(
                    model, seed, split, reference_keys[split], reference_config
                )
                reference_keys[split] = keys
                reference_config = config
                results[model, seed, split] = result

    positives = sum(int(label) for _, _, label in reference_keys["test"])
    print(f"Validated 9 runs: 656 dev and 1008 test samples each; "
          f"{positives} test rises; always-rise accuracy {positives / 1008:.4%}.")
    print("All runs have matching identities, source labels, GloVe metadata, "
          "checkpoint tags, probabilities and configuration.\n")
    print("| Model | Dev accuracy / MCC (mean +/- sample SD) | "
          "Test accuracy / MCC (mean +/- sample SD) |")
    print("|---|---:|---:|")
    for model in RUNS:
        cells = []
        for split in EXPECTED_N:
            acc = [results[model, seed, split]["accuracy"] * 100 for seed in (42, 43, 44)]
            mcc = [results[model, seed, split]["mcc"] for seed in (42, 43, 44)]
            cells.append(f"{mean(acc):.2f} +/- {stdev(acc):.2f}% / "
                         f"{mean(mcc):.3f} +/- {stdev(mcc):.3f}")
        print(f"| {model} | {cells[0]} | {cells[1]} |")

    print("\nTest results by seed; confusion matrix order is [[TN, FP], [FN, TP]]:")
    print("| Model | Seed | Accuracy | MCC | Precision | Recall | F1 | Confusion matrix |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for model in RUNS:
        for seed in (42, 43, 44):
            r = results[model, seed, "test"]
            print(f"| {model} | {seed} | {r['accuracy']:.2%} | {r['mcc']:.3f} | "
                  f"{r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} | "
                  f"`{r['confusion_matrix']}` |")


if __name__ == "__main__":
    main()
