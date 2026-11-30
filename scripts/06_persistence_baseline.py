"""
Step 3: Persistence baseline.

Prediction: Q_hat(t) = Q_obs(t-1)  ("kal jitna flow tha, aaj bhi utna")

Sirf un dinon par evaluate karte hain jahan Q(t) aur Q(t-1) dono observed hain.
Wahi din (eval_mask) baad mein LSTM ke liye bhi use honge, taaki comparison fair rahe.

Benchmark ki zaroorat: Schaefli, B. and Gupta, H. V. (2007). Do Nash values have
value? Hydrological Processes, 21, 2075-2080.

Usage:
    python scripts/06_persistence_baseline.py --dataset data_processed/15008_dataset.csv
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rrlstm.metrics import all_metrics  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/results"))
    args = p.parse_args()

    df = pd.read_csv(args.dataset, index_col="date", parse_dates=True)
    df["q_persistence"] = df["q_m3s"].shift(1)
    df["eval_mask"] = df["q_m3s"].notna() & df["q_persistence"].notna()

    results = {}
    for split in ["train", "val", "test"]:
        d = df[(df["split"] == split) & df["eval_mask"]]
        results[split] = all_metrics(d["q_m3s"], d["q_persistence"])

    table = pd.DataFrame(results).T[["n_days", "NSE", "KGE", "KGE_r",
                                     "KGE_alpha", "KGE_beta", "RMSE"]]
    print("Persistence baseline (Q_hat(t) = Q_obs(t-1)):")
    print(table.round(3).to_string())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.dataset.stem.replace("_dataset", "")
    df[["q_m3s", "q_persistence", "eval_mask", "split"]].to_csv(
        args.out_dir / f"{stem}_persistence_predictions.csv")
    with open(args.out_dir / f"{stem}_persistence_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved in {args.out_dir}/")


if __name__ == "__main__":
    main()
