"""
Step 5: Learning curves aur test-period hydrograph ke plots.

Figures (outputs/figures/):
  <run>_learning_curve.png : epoch vs train/val loss (upar), epoch vs val NSE (neeche)
  <run>_test_<year>.png     : ek water year (June-May) ka observed vs LSTM vs persistence
  <run>_test_scatter.png    : poore test period ka observed vs LSTM

Learning curve kaise padhein (overfitting check):
  - Train aur val loss dono girte hain -> model seekh raha hai
  - Train loss girta rahe par val loss badhne lage -> overfitting
    (model training data rat raha hai, naye data par kharab)

Usage:
    python scripts/08_plot_results.py --run 15008_lstm_seed42 --year 2013
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OBS, LSTM, PERS = "#222222", "#2a6fb0", "#d9822b"


def style(ax):
    ax.grid(True, color="#9aa3ad", alpha=0.3, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="e.g. 15008_lstm_seed42")
    p.add_argument("--year", type=int, default=2013,
                   help="Test period ka water year jo plot karna hai (June year se May year+1)")
    p.add_argument("--results-dir", type=Path, default=Path("outputs/results"))
    p.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    args = p.parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    # ---- Learning curves ----
    lc = pd.read_csv(args.results_dir / f"{args.run}_learning_curve.csv")
    best = lc.loc[lc["val_nse"].idxmax()]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax1.plot(lc["epoch"], lc["train_loss"], color=LSTM, linewidth=2, label="train loss")
    ax1.plot(lc["epoch"], lc["val_loss"], color=PERS, linewidth=2, label="validation loss")
    ax1.set_ylabel("MSE (normalized Q)")
    ax1.set_title("Learning curves", loc="left")
    ax1.legend(frameon=False)
    style(ax1)
    ax2.plot(lc["epoch"], lc["val_nse"], color=PERS, linewidth=2)
    ax2.axvline(best["epoch"], color="#9aa3ad", linestyle="--", linewidth=1)
    ax2.annotate(f"best epoch {int(best['epoch'])}\nval NSE {best['val_nse']:.3f}",
                 (best["epoch"], best["val_nse"]), xytext=(8, -30),
                 textcoords="offset points", fontsize=9)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation NSE")
    style(ax2)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"{args.run}_learning_curve.png", dpi=150)
    plt.close(fig)

    # ---- Hydrograph: ek test water year ----
    pr = pd.read_csv(args.results_dir / f"{args.run}_predictions.csv",
                     index_col="date", parse_dates=True)
    yr = pr.loc[f"{args.year}-06-01":f"{args.year + 1}-05-31"]
    if yr.empty or (yr["split"] != "test").all():
        print(f"Warning: {args.year} test period mein nahi hai, phir bhi plot kar raha hoon")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(yr.index, yr["q_obs"], color=OBS, linewidth=1.6, label="observed")
    ax.plot(yr.index, yr["q_lstm"], color=LSTM, linewidth=1.4, label="LSTM (ERA5 only)")
    ax.plot(yr.index, yr["q_persistence"], color=PERS, linewidth=1.0, linestyle="--",
            label="persistence (yesterday's observed)")
    ax.set_ylabel("Q (m³/s)")
    ax.set_title(f"Water year {args.year}-{args.year + 1}, test period", loc="left")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"{args.run}_test_{args.year}.png", dpi=150)
    plt.close(fig)

    # ---- Scatter: poora test period ----
    t = pr[(pr["split"] == "test") & pr["eval_mask"]]
    lim = max(t["q_obs"].max(), t["q_lstm"].max()) * 1.05
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(t["q_obs"], t["q_lstm"], s=8, color=LSTM, alpha=0.4, edgecolors="none")
    ax.plot([0, lim], [0, lim], color="#9aa3ad", linewidth=1)
    ax.text(lim * 0.62, lim * 0.56, "1:1 line", color="#555", fontsize=9, rotation=45)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Observed Q (m³/s)")
    ax.set_ylabel("LSTM Q (m³/s)")
    ax.set_title("Test period: LSTM vs observed", loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"{args.run}_test_scatter.png", dpi=150)
    plt.close(fig)

    print(f"Figures saved in {args.fig_dir}/ :")
    for name in ["learning_curve", f"test_{args.year}", "test_scatter"]:
        print(f"  {args.run}_{name}.png")


if __name__ == "__main__":
    main()
