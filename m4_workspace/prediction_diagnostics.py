from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)

ROOT = Path(".")
OUT = ROOT / "reports" / "m4_prediction_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

EXPERIMENTS = {
    "E0": [
        f"experiments/e0p_gpu_seed{s}" for s in (42, 43, 44)
    ],
    "GRU": [
        f"experiments/tune/p5_gru_lr0.0005_a0.5_seed{s}"
        for s in (42, 43, 44)
    ],
    "TCN": [
        f"experiments/tune/p5_tcn_lr0.001_a0.1_seed{s}"
        for s in (42, 43, 44)
    ],
}

KEYS = ["stock", "target_date"]


def load_predictions():
    data = {}

    for model, folders in EXPERIMENTS.items():
        for folder in folders:
            seed = folder.split("seed")[-1]

            for split in ("dev", "test"):
                path = ROOT / folder / f"{split}.csv"
                df = pd.read_csv(path)

                required = KEYS + ["y_true", "y_pred", "p_rise"]
                missing = set(required) - set(df.columns)
                if missing:
                    raise ValueError(f"{path}: missing columns {missing}")

                df = df[required].copy()
                df["y_true"] = df["y_true"].astype(int)
                df["p_rise"] = df["p_rise"].astype(float)

                if df[KEYS].duplicated().any():
                    raise ValueError(f"Duplicate stock/date rows in {path}")

                data[(model, seed, split)] = df

    return data


def check_alignment(data):
    for split in ("dev", "test"):
        reference = None

        for key, df in data.items():
            if key[2] != split:
                continue

            current = df.sort_values(KEYS).reset_index(drop=True)

            if reference is None:
                reference = current[KEYS + ["y_true"]].copy()
            else:
                comparison = current[KEYS + ["y_true"]]
                if not reference.equals(comparison):
                    raise ValueError(
                        f"Alignment mismatch: {key}. "
                        "Experiments do not share identical rows/labels."
                    )

        print(f"{split.upper()} alignment: PASS")


def metrics(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "n": len(y),
        "actual_rise_pct": 100 * np.mean(y),
        "predicted_rise_pct": 100 * np.mean(pred),
        "accuracy_pct": 100 * accuracy_score(y, pred),
        "balanced_accuracy_pct": 100 * balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "brier": brier_score_loss(y, p),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def main():
    data = load_predictions()
    check_alignment(data)

    rows = []
    ensembles = {}

    # Individual seed results
    for (model, seed, split), df in data.items():
        result = metrics(
            df["y_true"].to_numpy(),
            df["p_rise"].to_numpy()
        )
        rows.append({
            "model": model,
            "seed": seed,
            "split": split,
            **result,
        })

    # Average probabilities across the three seeds per architecture
    for model in EXPERIMENTS:
        for split in ("dev", "test"):
            frames = [
                data[(model, seed, split)].sort_values(KEYS).reset_index(drop=True)
                for seed in ("42", "43", "44")
            ]

            ensemble = frames[0][KEYS + ["y_true"]].copy()
            ensemble["p_rise"] = np.mean(
                [df["p_rise"].to_numpy() for df in frames],
                axis=0
            )

            ensembles[(model, split)] = ensemble

            result = metrics(
                ensemble["y_true"].to_numpy(),
                ensemble["p_rise"].to_numpy()
            )
            rows.append({
                "model": model,
                "seed": "ensemble",
                "split": split,
                **result,
            })

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    print("\n=== INDIVIDUAL SEED AND ENSEMBLE RESULTS ===")
    cols = [
        "model", "seed", "split", "n",
        "actual_rise_pct", "predicted_rise_pct",
        "accuracy_pct", "balanced_accuracy_pct",
        "mcc", "roc_auc", "brier"
    ]
    print(summary[cols].round(4).to_string(index=False))

    # Per-stock and per-quarter analysis of the three-seed ensembles
    for model in EXPERIMENTS:
        df = ensembles[(model, "test")].copy()
        df["target_date"] = pd.to_datetime(df["target_date"])
        df["quarter"] = df["target_date"].dt.to_period("Q").astype(str)

        for group_name, group_col in [
            ("stock", "stock"),
            ("quarter", "quarter"),
        ]:
            grouped_rows = []

            for group_value, part in df.groupby(group_col):
                if len(part) < 20:
                    continue

                result = metrics(
                    part["y_true"].to_numpy(),
                    part["p_rise"].to_numpy()
                )
                grouped_rows.append({
                    group_name: group_value,
                    **result,
                })

            pd.DataFrame(grouped_rows).to_csv(
                OUT / f"{model}_{group_name}_test.csv",
                index=False
            )

    print(f"\nReports saved in: {OUT}")
    print("No model was retrained. No test threshold was optimised.")


if __name__ == "__main__":
    main()
