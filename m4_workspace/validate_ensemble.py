import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
OUT = ROOT / "reports" / "m4_cross_ensemble"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 43, 44)
WEIGHTS = {"E0": 0.40, "GRU": 0.50, "TCN": 0.10}
THRESHOLD = 0.475
KEYS = ["stock", "target_date"]

RUNS = {
    "E0": lambda s: f"e0p_gpu_seed{s}",
    "GRU": lambda s: f"tune/p5_gru_lr0.0005_a0.5_seed{s}",
    "TCN": lambda s: f"tune/p5_tcn_lr0.001_a0.1_seed{s}",
}


def load_prediction(model, seed):
    path = EXP / RUNS[model](seed) / "test.csv"
    df = pd.read_csv(path)

    required = KEYS + ["y_true", "p_rise"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    if df.duplicated(KEYS).any():
        raise ValueError(f"{path}: duplicate stock/date rows")

    return df[required].copy()


def mcc(y, pred):
    tp = np.sum((y == 1) & (pred == 1))
    tn = np.sum((y == 0) & (pred == 0))
    fp = np.sum((y == 0) & (pred == 1))
    fn = np.sum((y == 1) & (pred == 0))
    den = np.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    return 0.0 if den == 0 else float((tp * tn - fp * fn) / den)


def metrics(y, p):
    pred = (p > THRESHOLD).astype(int)
    return {
        "accuracy": float(np.mean(y == pred)),
        "mcc": mcc(y, pred),
        "predicted_rise_rate": float(np.mean(pred == 1)),
    }


def aligned_seed_predictions(seed):
    frames = {
        model: load_prediction(model, seed)
        for model in RUNS
    }

    reference = frames["E0"][KEYS + ["y_true"]].copy()

    probabilities = {}
    for model, frame in frames.items():
        merged = reference.merge(
            frame, on=KEYS, suffixes=("_ref", "_model"),
            validate="one_to_one", sort=False
        )

        if len(merged) != len(reference):
            raise ValueError(f"Row mismatch for {model}, seed {seed}")

        if not np.array_equal(
            merged["y_true_ref"].to_numpy(),
            merged["y_true_model"].to_numpy()
        ):
            raise ValueError(f"Label mismatch for {model}, seed {seed}")

        probabilities[model] = merged["p_rise"].to_numpy()

    p = sum(
        WEIGHTS[model] * probabilities[model]
        for model in WEIGHTS
    )

    return reference[KEYS + ["y_true"]], p


def bootstrap_accuracy_difference(y, pred, n_boot=5000):
    # Paired bootstrap: resample the same observations for both methods.
    rng = np.random.default_rng(20261203)
    n = len(y)
    differences = np.empty(n_boot)

    model_correct = (pred == y).astype(float)
    baseline_correct = (y == 1).astype(float)  # always predict rise
    paired_difference = model_correct - baseline_correct

    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        differences[i] = paired_difference[idx].mean()

    return {
        "bootstrap_repetitions": n_boot,
        "accuracy_difference_vs_baseline": float(paired_difference.mean()),
        "ci_95_lower": float(np.quantile(differences, 0.025)),
        "ci_95_upper": float(np.quantile(differences, 0.975)),
        "fraction_bootstraps_above_zero": float(np.mean(differences > 0)),
    }


def main():
    print("Validating fixed cross-model ensemble")
    print(f"Weights: {WEIGHTS}")
    print(f"Threshold: {THRESHOLD}")

    seed_rows = []
    all_seed_probs = []
    reference = None

    for seed in SEEDS:
        current_ref, p = aligned_seed_predictions(seed)

        if reference is None:
            reference = current_ref
        else:
            # Align this seed's probabilities to the reference seed's
            # stock/date order before averaging across seeds.
            current = current_ref.copy()
            current["_probability"] = p

            check = reference.merge(
                current, on=KEYS,
                suffixes=("_ref", "_seed"),
                validate="one_to_one", sort=False
            )

            if len(check) != len(reference):
                raise ValueError("Test rows differ between seeds")

            if check["_probability"].isna().any():
                raise ValueError("Missing probabilities after seed alignment")

            if not np.array_equal(
                check["y_true_ref"].to_numpy(),
                check["y_true_seed"].to_numpy()
            ):
                raise ValueError("Test labels differ between seeds")

            # Replace the original order with the reference order.
            p = check["_probability"].to_numpy()

        y = reference["y_true"].to_numpy(dtype=int)
        result = metrics(y, p)
        result["seed"] = seed
        seed_rows.append(result)
        all_seed_probs.append(p)

    # Three-seed ensemble, using the fixed weights and threshold.
    p_ensemble = np.mean(np.vstack(all_seed_probs), axis=0)
    y = reference["y_true"].to_numpy(dtype=int)
    pred = (p_ensemble > THRESHOLD).astype(int)
    ensemble_metrics = metrics(y, p_ensemble)

    baseline_accuracy = float(np.mean(y == 1))
    bootstrap = bootstrap_accuracy_difference(y, pred)

    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(OUT / "per_seed_results.csv", index=False)

    report = {
        "experiment": "E0-GRU-TCN cross-model ensemble",
        "seed_runs": {
            model: [RUNS[model](s) for s in SEEDS]
            for model in RUNS
        },
        "weights": WEIGHTS,
        "threshold_selected_on_dev": THRESHOLD,
        "test_rows": int(len(y)),
        "always_rise_test_accuracy": baseline_accuracy,
        "per_seed_results": seed_rows,
        "three_seed_ensemble": ensemble_metrics,
        "bootstrap_vs_always_rise": bootstrap,
        "bootstrap_caveat": (
            "Paired row bootstrap; observations may be dependent "
            "across stocks and dates."
        ),
    }

    with open(OUT / "results.json", "w") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# Cross-model ensemble validation",
        "",
        "## Fixed configuration",
        "",
        f"- E0 weight: {WEIGHTS['E0']:.2f}",
        f"- GRU weight: {WEIGHTS['GRU']:.2f}",
        f"- TCN weight: {WEIGHTS['TCN']:.2f}",
        f"- Threshold: {THRESHOLD:.3f} (selected on development data)",
        f"- Test observations: {len(y)}",
        "",
        "## Per-seed results",
        "",
        "| Seed | Test accuracy | Test MCC | Predicted rise rate |",
        "|---:|---:|---:|---:|",
    ]

    for r in seed_rows:
        lines.append(
            f"| {r['seed']} | {r['accuracy']*100:.2f}% | "
            f"{r['mcc']:.4f} | {r['predicted_rise_rate']*100:.2f}% |"
        )

    lines += [
        "",
        "## Three-seed ensemble",
        "",
        f"- Test accuracy: {ensemble_metrics['accuracy']*100:.2f}%",
        f"- Test MCC: {ensemble_metrics['mcc']:.4f}",
        f"- Predicted rise rate: "
        f"{ensemble_metrics['predicted_rise_rate']*100:.2f}%",
        f"- Always-rise accuracy: {baseline_accuracy*100:.2f}%",
        f"- Accuracy difference: "
        f"{(ensemble_metrics['accuracy']-baseline_accuracy)*100:.2f} "
        "percentage points",
        "",
        "## Paired bootstrap uncertainty",
        "",
        f"- Repetitions: {bootstrap['bootstrap_repetitions']}",
        f"- 95% interval for accuracy difference: "
        f"{bootstrap['ci_95_lower']*100:.2f} to "
        f"{bootstrap['ci_95_upper']*100:.2f} percentage points",
        f"- Fraction of bootstrap samples above zero: "
        f"{bootstrap['fraction_bootstraps_above_zero']:.3f}",
        "",
        "> This is a paired row bootstrap. Stock/date observations may be "
        "dependent, so the interval is approximate and should not be "
        "interpreted as definitive statistical proof.",
        "",
        "## Reproducibility",
        "",
        "Weights and threshold were fixed from development-set selection. "
        "No test-set tuning was performed in this validation script.",
        "",
    ]

    (OUT / "README.md").write_text("\n".join(lines))

    print("\nPER-SEED RESULTS")
    print(seed_df.to_string(index=False, formatters={
        "accuracy": "{:.4%}".format,
        "mcc": "{:.4f}".format,
        "predicted_rise_rate": "{:.2%}".format,
    }))

    print("\nTHREE-SEED ENSEMBLE")
    print(f"Test accuracy: {ensemble_metrics['accuracy']*100:.2f}%")
    print(f"Test MCC:      {ensemble_metrics['mcc']:.4f}")
    print(f"Baseline:      {baseline_accuracy*100:.2f}%")

    print("\nPAIRED BOOTSTRAP")
    print(
        "95% interval for accuracy difference: "
        f"{bootstrap['ci_95_lower']*100:.2f} to "
        f"{bootstrap['ci_95_upper']*100:.2f} percentage points"
    )
    print(
        "Bootstrap fraction above zero: "
        f"{bootstrap['fraction_bootstraps_above_zero']:.3f}"
    )

    print(f"\nSaved results to: {OUT}")


if __name__ == "__main__":
    main()
