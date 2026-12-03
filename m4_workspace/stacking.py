import json
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
OUT = ROOT / "reports" / "m4_stacking"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 43, 44)
MODELS = ("E0", "GRU", "TCN")
KEYS = ["stock", "target_date"]

RUNS = {
    "E0": lambda s: f"e0p_gpu_seed{s}",
    "GRU": lambda s: f"tune/p5_gru_lr0.0005_a0.5_seed{s}",
    "TCN": lambda s: f"tune/p5_tcn_lr0.001_a0.1_seed{s}",
}

C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]
THRESHOLDS = np.arange(0.35, 0.651, 0.005)


def load_one(model, seed, split):
    path = EXP / RUNS[model](seed) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")

    df = pd.read_csv(path)
    required = KEYS + ["y_true", "p_rise"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if df.duplicated(KEYS).any():
        raise ValueError(f"{path}: duplicate stock/date rows")

    return df[required].copy()


def build_features(split):
    reference = load_one("E0", SEEDS[0], split)
    reference = reference.rename(columns={"y_true": "y_true_ref"})
    X_columns = {}

    for model in MODELS:
        seed_probabilities = []

        for seed in SEEDS:
            frame = load_one(model, seed, split)
            merged = reference.merge(
                frame,
                on=KEYS,
                how="left",
                suffixes=("", "_model"),
                validate="one_to_one",
                sort=False,
            )

            if merged["p_rise"].isna().any():
                raise ValueError(
                    f"Missing or unmatched {model} rows for {split}, seed {seed}"
                )

            if not np.array_equal(
                merged["y_true_ref"].to_numpy(),
                merged["y_true"].to_numpy(),
            ):
                raise ValueError(
                    f"Label mismatch: {model}, {split}, seed {seed}"
                )

            seed_probabilities.append(merged["p_rise"].to_numpy())

        X_columns[model] = np.mean(
            np.vstack(seed_probabilities), axis=0
        )

    X = pd.DataFrame(X_columns)
    y = reference["y_true_ref"].to_numpy(dtype=int)

    return reference[KEYS].copy(), X, y


def mcc(y, pred):
    tp = np.sum((y == 1) & (pred == 1))
    tn = np.sum((y == 0) & (pred == 0))
    fp = np.sum((y == 0) & (pred == 1))
    fn = np.sum((y == 1) & (pred == 0))

    denominator = np.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    if denominator == 0:
        return 0.0
    return float((tp * tn - fp * fn) / denominator)


def evaluate_thresholds(y, probabilities):
    best = None

    for threshold in THRESHOLDS:
        pred = (probabilities >= threshold).astype(int)
        accuracy = float(np.mean(pred == y))
        score_mcc = mcc(y, pred)

        candidate = {
            "threshold": float(threshold),
            "accuracy": accuracy,
            "mcc": score_mcc,
        }

        if best is None or (
            candidate["accuracy"], candidate["mcc"]
        ) > (best["accuracy"], best["mcc"]):
            best = candidate

    return best


def main():
    print("Loading and aligning existing predictions...")
    dev_keys, X_dev, y_dev = build_features("dev")
    test_keys, X_test, y_test = build_features("test")

    if len(np.unique(y_dev)) != 2:
        raise ValueError("Development set must contain both classes.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261203)

    # Choose regularisation strength and decision threshold using
    # out-of-fold development predictions only.
    candidates = []

    for C in C_VALUES:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=C,
                max_iter=5000,
                class_weight=None,
                random_state=20261203,
            ),
        )

        oof_probabilities = cross_val_predict(
            model,
            X_dev,
            y_dev,
            cv=cv,
            method="predict_proba",
        )[:, 1]

        result = evaluate_thresholds(y_dev, oof_probabilities)
        result["C"] = C
        candidates.append(result)

        print(
            f"C={C:<7} "
            f"OOF accuracy={result['accuracy']:.4%} "
            f"MCC={result['mcc']:.4f} "
            f"threshold={result['threshold']:.3f}"
        )

    best = max(
        candidates,
        key=lambda r: (r["accuracy"], r["mcc"]),
    )

    print("\nSelected configuration from development OOF predictions:")
    print(best)

    # Fit on all development data, then evaluate test exactly once.
    final_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=best["C"],
            max_iter=5000,
            class_weight=None,
            random_state=20261203,
        ),
    )
    final_model.fit(X_dev, y_dev)

    test_probabilities = final_model.predict_proba(X_test)[:, 1]
    test_predictions = (
        test_probabilities >= best["threshold"]
    ).astype(int)

    test_accuracy = float(np.mean(test_predictions == y_test))
    test_mcc = mcc(y_test, test_predictions)
    baseline_accuracy = float(np.mean(y_test == 1))

    # Also calculate the simple three-model probability average.
    simple_probabilities = X_test.mean(axis=1).to_numpy()
    simple_predictions = (simple_probabilities >= 0.5).astype(int)
    simple_accuracy = float(np.mean(simple_predictions == y_test))
    simple_mcc = mcc(y_test, simple_predictions)

    results = {
        "experiment": "regularised logistic-regression stacking",
        "base_models": list(MODELS),
        "base_model_seeds": list(SEEDS),
        "development_rows": int(len(y_dev)),
        "test_rows": int(len(y_test)),
        "selection_method": (
            "5-fold stratified out-of-fold development predictions; "
            "accuracy primary, MCC tie-break"
        ),
        "selected_C": best["C"],
        "selected_threshold": best["threshold"],
        "oof_development_accuracy": best["accuracy"],
        "oof_development_mcc": best["mcc"],
        "stacking_test_accuracy": test_accuracy,
        "stacking_test_mcc": test_mcc,
        "always_rise_test_accuracy": baseline_accuracy,
        "simple_average_test_accuracy": simple_accuracy,
        "simple_average_test_mcc": simple_mcc,
        "all_C_candidates": candidates,
        "stacking_coefficients": (
            final_model.named_steps["logisticregression"].coef_[0].tolist()
        ),
        "stacking_intercept": float(
            final_model.named_steps["logisticregression"].intercept_[0]
        ),
        "caveat": (
            "Base-model checkpoints were selected using development data. "
            "Stacking results are exploratory; development OOF predictions "
            "do not remove that earlier model-selection dependence."
        ),
    }

    with open(OUT / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    predictions = test_keys.copy()
    predictions["y_true"] = y_test
    predictions["p_stacked"] = test_probabilities
    predictions["pred_stacked"] = test_predictions
    predictions.to_csv(OUT / "test_predictions.csv", index=False)

    report = [
        "# Logistic-regression stacking",
        "",
        "## Development-set selection",
        "",
        f"- Selected C: {best['C']}",
        f"- Selected threshold: {best['threshold']:.3f}",
        f"- OOF development accuracy: {best['accuracy']:.2%}",
        f"- OOF development MCC: {best['mcc']:.4f}",
        "",
        "## Test-set results",
        "",
        "| Method | Accuracy | MCC |",
        "|---|---:|---:|",
        f"| Logistic stacking | {test_accuracy:.2%} | {test_mcc:.4f} |",
        f"| Simple three-model average | {simple_accuracy:.2%} | {simple_mcc:.4f} |",
        f"| Always-rise baseline | {baseline_accuracy:.2%} | 0.0000 |",
        "",
        "The stacker and threshold were selected using development data. "
        "The test set was not used for model selection.",
        "",
        "Caveat: base-model checkpoints were selected using development data, "
        "so this remains an exploratory stacking experiment.",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(report))

    print("\nFINAL TEST RESULTS")
    print(f"Stacking accuracy:       {test_accuracy:.2%}")
    print(f"Stacking MCC:            {test_mcc:.4f}")
    print(f"Simple average accuracy: {simple_accuracy:.2%}")
    print(f"Simple average MCC:      {simple_mcc:.4f}")
    print(f"Always-rise baseline:    {baseline_accuracy:.2%}")
    print(f"\nSaved results to: {OUT}")


if __name__ == "__main__":
    main()
