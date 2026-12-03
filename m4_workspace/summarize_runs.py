"""Mean ± std per config over seeds, ranked by dev MCC.

Usage (from m4_workspace/):
    python summarize_runs.py '../experiments/tune/p5_*'                 # dev only (use for selection)
    python summarize_runs.py '../experiments/e0p_gpu_seed*' --show-test  # final runs only
"""
import csv
import glob
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m3_workspace"))
from evaluate import evaluate

show_test = "--show-test" in sys.argv
groups = {}
for pat in [a for a in sys.argv[1:] if not a.startswith("--")]:
    for d in map(Path, sorted(glob.glob(pat))):
        if not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        c = s["config"]
        key = (c["lr"], c["alpha"], c["kl_lambda_anneal_rate"], c["dropout_vmd_in"],
               s.get("max_empty_days", 0), s["price_encoder"], s.get("select_metric", "acc"))
        r = {"run": d.name}
        for sp in ["dev"] + (["test"] if show_test else []):
            with open(d / f"{sp}.csv", newline="", encoding="utf-8") as f:
                m = evaluate(csv.DictReader(f), sp)
            r[sp] = (m["accuracy"], m["mcc"] or 0.0)
        groups.setdefault(key, []).append(r)


def ms(x):
    return f"{st.mean(x):.4f}±{st.stdev(x):.4f}" if len(x) > 1 else f"{x[0]:.4f}"


rows = []
for k, runs in groups.items():
    dev_mcc = [r["dev"][1] for r in runs]
    line = [str(v) for v in k] + [str(len(runs)), ms([r["dev"][0] for r in runs]), ms(dev_mcc)]
    if show_test:
        line += [ms([r["test"][0] for r in runs]), ms([r["test"][1] for r in runs])]
    line.append(",".join(r["run"] for r in runs))
    rows.append((st.mean(dev_mcc), line))

hdr = ["lr", "alpha", "kl_rate", "dropout", "empty", "enc", "select", "n", "dev_acc", "dev_mcc"]
hdr += (["test_acc", "test_mcc"] if show_test else []) + ["runs"]
print("\t".join(hdr))
for _, line in sorted(rows, key=lambda t: -t[0]):
    print("\t".join(line))
