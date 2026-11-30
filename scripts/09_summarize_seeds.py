"""
Step 6: Kai random seeds ke LSTM runs ka summary.

Ek neural network ka result random initialization (seed) par depend karta hai.
Isliye ek run ki jagah kai seeds chalate hain aur report karte hain:
  1. Har seed ka test NSE/KGE/RMSE, aur unka mean +- std
  2. Ensemble: sab seeds ki daily predictions ka average, phir uske metrics

Ensemble of LSTMs in hydrology: Kratzert et al. (2019), HESS 23, 5089-5110.

Usage (pehle seeds train karo, phir):
    python scripts/09_summarize_seeds.py --gauge 15008 --seeds 1 2 3 4 5
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rrlstm.metrics import all_metrics  # noqa: E402

COLS = ["NSE", "KGE", "KGE_r", "KGE_alpha", "KGE_beta", "RMSE"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gauge", type=int, default=15008)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--results-dir", type=Path, default=Path("outputs/results"))
    args = p.parse_args()

    per_seed, preds = [], []
    for s in args.seeds:
        run = f"{args.gauge}_lstm_seed{s}"
        with open(args.results_dir / f"{run}_metrics.json") as f:
            m = json.load(f)
        for split in ["val", "test"]:
            per_seed.append({"seed": s, "split": split, "best_epoch": m["best_epoch"],
                             **{k: m["results"][split]["LSTM"][k] for k in COLS}})
        pr = pd.read_csv(args.results_dir / f"{run}_predictions.csv",
                         index_col="date", parse_dates=True)
        preds.append(pr["q_lstm"].rename(f"seed{s}"))
        base = pr  # q_obs, q_persistence, split, eval_mask sab runs mein same hain

    ps = pd.DataFrame(per_seed)
    print("Har seed ke results:")
    print(ps.round(3).to_string(index=False))

    print("\nMean +- std across seeds:")
    agg = ps.groupby("split")[COLS].agg(["mean", "std"]).round(3)
    for split in ["val", "test"]:
        row = agg.loc[split]
        print(f"  {split:4s}: " + ", ".join(
            f"{c} {row[(c, 'mean')]:.3f} +- {row[(c, 'std')]:.3f}" for c in ["NSE", "KGE", "RMSE"]))

    # ---- Ensemble mean ----
    ens = pd.concat(preds, axis=1)
    out = base[["q_obs", "q_persistence", "split", "eval_mask"]].copy()
    out["q_lstm_ensemble"] = ens.mean(axis=1)
    rows = []
    for split in ["train", "val", "test"]:
        d = out[(out["split"] == split) & out["eval_mask"]]
        rows.append({"split": split, "model": f"LSTM ensemble ({len(args.seeds)} seeds)",
                     **all_metrics(d["q_obs"], d["q_lstm_ensemble"])})
        rows.append({"split": split, "model": "Persistence",
                     **all_metrics(d["q_obs"], d["q_persistence"])})
    table = pd.DataFrame(rows).set_index(["split", "model"])
    print("\nEnsemble vs persistence (same days):")
    print(table[["n_days"] + COLS].round(3).to_string())

    out.to_csv(args.results_dir / f"{args.gauge}_lstm_ensemble_predictions.csv")
    summary = {
        "seeds": args.seeds,
        "per_seed": per_seed,
        "mean_std": {s: {c: {"mean": float(agg.loc[s][(c, "mean")]),
                             "std": float(agg.loc[s][(c, "std")])} for c in COLS}
                     for s in ["val", "test"]},
        "ensemble_vs_persistence": table.reset_index().to_dict(orient="records"),
    }
    with open(args.results_dir / f"{args.gauge}_seed_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {args.results_dir}/{args.gauge}_seed_summary.json "
          f"aur {args.gauge}_lstm_ensemble_predictions.csv")


if __name__ == "__main__":
    main()
