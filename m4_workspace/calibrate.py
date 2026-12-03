import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"

GROUPS = {
    "E0": [
        f"e0p_gpu_seed{s}" for s in (42, 43, 44)
    ],
    "E1_GRU_default": [
        f"tune/p5_gru_lr0.001_a0.5_seed{s}" for s in (42, 43, 44)
    ],
    "E1_GRU_tuned": [
        f"tune/p5_gru_lr0.0005_a0.5_seed{s}" for s in (42, 43, 44)
    ],
    "E2_TCN_default": [
        f"tune/p5_tcn_lr0.001_a0.5_seed{s}" for s in (42, 43, 44)
    ],
    "E2_TCN_tuned": [
        f"tune/p5_tcn_lr0.001_a0.1_seed{s}" for s in (42, 43, 44)
    ],
}

KEYS = ["stock", "target_date"]


def load_run(run, split):
    path = EXP / run / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = set(KEYS + ["y_true", "p_rise"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    if df.duplicated(KEYS).any():
        raise ValueError(f"{path}: duplicate stock/date rows")

    return df[KEYS + ["y_true", "p_rise"]].copy()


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

    return (tp * tn - fp * fn) / denominator


def metrics(df, threshold):
    y = df["y_true"].to_numpy(dtype=int)
    p = df["p_rise"].to_numpy(dtype=float)
    pred = (p > threshold).astype(int)

    return {
        "accuracy": np.mean(y == pred),
        "mcc": mcc(y, pred),
        "rise_rate": np.mean(pred == 1),
    }


def best_dev_threshold(df):
    y = df["y_true"].to_numpy(dtype=int)
    p = df["p_rise"].to_numpy(dtype=float)

    # Search a fixed grid. Threshold is selected using DEV only.
    thresholds = np.arange(0.05, 0.951, 0.005)

    results = []
    for t in thresholds:
        pred = (p > t).astype(int)
        acc = np.mean(y == pred)
        score = mcc(y, pred)
        results.append((acc, score, t))

    # Primary objective: dev accuracy.
    # Tie-break: dev MCC.
    return max(results, key=lambda x: (x[0], x[1]))


def ensemble(runs, split):
    frames = [load_run(run, split) for run in runs]

    reference = frames[0][KEYS + ["y_true"]].copy()

    probabilities = []
    for frame in frames:
        merged = reference.merge(
            frame,
            on=KEYS,
            suffixes=("_ref", "_run"),
            validate="one_to_one"
        )

        if len(merged) != len(reference):
            raise ValueError("Prediction rows do not match across seeds")

        if not np.array_equal(
            merged["y_true_ref"].to_numpy(),
            merged["y_true_run"].to_numpy()
        ):
            raise ValueError("Labels differ across seeds")

        probabilities.append(merged["p_rise"].to_numpy())

    reference["p_rise"] = np.mean(probabilities, axis=0)
    return reference[KEYS + ["y_true", "p_rise"]]


def main():
    print("\nTHREE-SEED ENSEMBLE AND DEV THRESHOLD CALIBRATION")
    print("=" * 95)

    print(
        f"{'Model':<20} {'Method':<18} {'Threshold':>10} "
        f"{'Dev Acc':>10} {'Test Acc':>10} {'Test MCC':>10}"
    )
    print("-" * 95)

    for name, runs in GROUPS.items():
        dev = ensemble(runs, "dev")
        test = ensemble(runs, "test")

        # Original threshold
        base_dev = metrics(dev, 0.5)
        base_test = metrics(test, 0.5)

        print(
            f"{name:<20} {'Ensemble @ 0.5':<18} {0.5:>10.3f} "
            f"{base_dev['accuracy']*100:>9.2f}% "
            f"{base_test['accuracy']*100:>9.2f}% "
            f"{base_test['mcc']:>10.4f}"
        )

        # Threshold selected on development data only
        dev_acc, dev_mcc, threshold = best_dev_threshold(dev)
        calibrated_test = metrics(test, threshold)

        print(
            f"{name:<20} {'Dev calibrated':<18} {threshold:>10.3f} "
            f"{dev_acc*100:>9.2f}% "
            f"{calibrated_test['accuracy']*100:>9.2f}% "
            f"{calibrated_test['mcc']:>10.4f}"
        )

        # Always-rise baseline
        always_rise = np.mean(test["y_true"].to_numpy() == 1)

        print(
            f"{'':<20} {'Always-rise':<18} {'N/A':>10} "
            f"{'N/A':>10} {always_rise*100:>9.2f}% "
            f"{0.0:>10.4f}"
        )
        print("-" * 95)


if __name__ == "__main__":
    main()
