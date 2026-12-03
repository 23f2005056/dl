import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"

GROUPS = {   # best seed per model by dev MCC (chosen without test)
    "E0": ["e0p_gpu_seed43"],
    "GRU": ["tune/p5_gru_lr0.0005_a0.5_seed42"],
    "TCN": ["tune/p5_tcn_lr0.001_a0.1_seed42"],
}

KEYS = ["stock", "target_date"]


def load_run(run, split):
    path = EXP / run / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = KEYS + ["y_true", "p_rise"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing {missing}")

    if df.duplicated(KEYS).any():
        raise ValueError(f"Duplicate stock/date rows in {path}")

    return df[required].copy()


def make_model_ensemble(runs, split):
    frames = [load_run(run, split) for run in runs]

    reference = frames[0][KEYS + ["y_true"]].copy()
    probabilities = []

    for frame in frames:
        merged = reference.merge(
            frame,
            on=KEYS,
            suffixes=("_ref", "_run"),
            validate="one_to_one",
            sort=False,
        )

        if len(merged) != len(reference):
            raise ValueError("Prediction rows differ across seeds")

        if not np.array_equal(
            merged["y_true_ref"].to_numpy(),
            merged["y_true_run"].to_numpy(),
        ):
            raise ValueError("Labels differ across seeds")

        probabilities.append(merged["p_rise"].to_numpy())

    reference["p_rise"] = np.mean(probabilities, axis=0)
    return reference[KEYS + ["y_true", "p_rise"]]


def mcc(y, pred):
    tp = np.sum((y == 1) & (pred == 1))
    tn = np.sum((y == 0) & (pred == 0))
    fp = np.sum((y == 0) & (pred == 1))
    fn = np.sum((y == 1) & (pred == 0))

    den = np.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )

    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


def evaluate(y, p, threshold):
    pred = (p > threshold).astype(int)
    return np.mean(y == pred), mcc(y, pred)


def main():
    print("Loading best-seed (dev MCC) model predictions...")

    dev_models = {
        name: make_model_ensemble(runs, "dev")
        for name, runs in GROUPS.items()
    }

    test_models = {
        name: make_model_ensemble(runs, "test")
        for name, runs in GROUPS.items()
    }

    names = list(GROUPS)

    reference = dev_models["E0"][KEYS + ["y_true"]].copy()
    test_reference = test_models["E0"][KEYS + ["y_true"]].copy()

    dev_prob = {}
    test_prob = {}

    for name in names:
        dev = reference.merge(
            dev_models[name],
            on=KEYS,
            suffixes=("_ref", "_model"),
            validate="one_to_one",
            sort=False,
        )
        test = test_reference.merge(
            test_models[name],
            on=KEYS,
            suffixes=("_ref", "_model"),
            validate="one_to_one",
            sort=False,
        )

        if len(dev) != len(reference) or len(test) != len(test_reference):
            raise ValueError(f"Row mismatch for {name}")

        if not np.array_equal(
            dev["y_true_ref"].to_numpy(),
            dev["y_true_model"].to_numpy(),
        ):
            raise ValueError(f"Dev labels differ for {name}")

        if not np.array_equal(
            test["y_true_ref"].to_numpy(),
            test["y_true_model"].to_numpy(),
        ):
            raise ValueError(f"Test labels differ for {name}")

        dev_prob[name] = dev["p_rise"].to_numpy()
        test_prob[name] = test["p_rise"].to_numpy()

    y_dev = reference["y_true"].to_numpy(dtype=int)
    y_test = test_reference["y_true"].to_numpy(dtype=int)

    # Search coarse weight combinations and thresholds using DEV only.
    thresholds = np.arange(0.30, 0.701, 0.005)

    best_overall = None
    best_cross = None

    for w_e0 in np.arange(0, 1.001, 0.1):
        for w_gru in np.arange(0, 1.001 - w_e0, 0.1):
            w_tcn = round(1.0 - w_e0 - w_gru, 10)

            if w_tcn < -1e-9:
                continue

            weights = np.array([w_e0, w_gru, w_tcn])

            p_dev = sum(
                weights[i] * dev_prob[name]
                for i, name in enumerate(names)
            )

            for threshold in thresholds:
                acc, score = evaluate(y_dev, p_dev, threshold)

                result = {
                    "weights": weights.copy(),
                    "threshold": float(threshold),
                    "dev_acc": acc,
                    "dev_mcc": score,
                }

                key = (score, acc)   # dev MCC first: dev accuracy rewards always-"fall" (dev is 55% falls)

                if best_overall is None or key > best_overall["key"]:
                    best_overall = {**result, "key": key}

                # Genuine cross-model ensemble:
                # every model must contribute at least 10%.
                if np.all(weights >= 0.1 - 1e-9):
                    if best_cross is None or key > best_cross["key"]:
                        best_cross = {**result, "key": key}

    print("\nDEV-SELECTED CONFIGURATIONS")
    print("=" * 72)

    for label, result in [
        ("Best overall", best_overall),
        ("Best genuine cross-model", best_cross),
    ]:
        if result is None:
            continue

        weights = result["weights"]
        p_test = sum(
            weights[i] * test_prob[name]
            for i, name in enumerate(names)
        )

        test_acc, test_mcc = evaluate(
            y_test, p_test, result["threshold"]
        )

        print(f"\n{label}")
        print(f"  E0 weight:       {weights[0]:.2f}")
        print(f"  GRU weight:      {weights[1]:.2f}")
        print(f"  TCN weight:      {weights[2]:.2f}")
        print(f"  Dev threshold:   {result['threshold']:.3f}")
        print(f"  Dev accuracy:    {result['dev_acc']*100:.2f}%")
        print(f"  Dev MCC:         {result['dev_mcc']:.4f}")
        print(f"  Test accuracy:   {test_acc*100:.2f}%")
        print(f"  Test MCC:        {test_mcc:.4f}")

    print("\nBASELINE")
    print("=" * 72)
    print(f"Always-rise test accuracy: {np.mean(y_test == 1)*100:.2f}%")
    print(f"Always-rise test MCC:     {0.0:.4f}")

    print("\nAll weights and thresholds were selected using DEV predictions.")
    print("TEST predictions were evaluated only after selection.")


if __name__ == "__main__":
    main()
