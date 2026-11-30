"""
Step 1b: Chune hue catchment ke observed streamflow ko dekhna aur check karna.

Model banane se pehle data ko aankh se dekhna zaroori hai: flow ka pattern,
gaps kahan hain, garmi mein nadi sookhti hai ya nahi, koi ajeeb value to nahi.

Yeh script:
  1. Terminal par basic statistics print karta hai
  2. Teen figures PNG mein save karta hai (outputs/figures/):
       a) poora daily hydrograph (gaps khaali dikhenge)
       b) har saal kitne % din ka data hai
       c) mahine-wise average flow (seasonal cycle)

Usage:
    python scripts/02_check_streamflow.py \
        --camels-dir /home/spt/satyam/25CL06010/data/camels_ind \
        --gauge 15008
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # screen ki zaroorat nahi, seedha PNG save
import matplotlib.pyplot as plt
import pandas as pd

LINE = "#2a6fb0"   # ek hi series, ek hi rang
MUTED = "#9aa3ad"  # reference lines aur grid ke liye


def load_gauge(camels_dir: Path, gauge: int) -> pd.Series:
    q = pd.read_csv(camels_dir / "streamflow_timeseries" / "streamflow_observed.csv",
                    usecols=["year", "month", "day", str(gauge)])
    q.index = pd.to_datetime(q[["year", "month", "day"]])
    s = q[str(gauge)].rename("Q_m3s")
    s.index.name = "date"
    return s


def longest_gap(s: pd.Series) -> tuple[int, pd.Timestamp | None, pd.Timestamp | None]:
    """Sabse lamba lagataar missing period (din mein) aur uski dates."""
    miss = s.isna()
    if not miss.any():
        return 0, None, None
    run_id = (miss != miss.shift()).cumsum()
    runs = miss.groupby(run_id).agg(["sum", "size"])
    runs = runs[runs["sum"] > 0]
    best = runs["size"].idxmax()
    dates = s.index[run_id == best]
    return int(runs.loc[best, "size"]), dates[0], dates[-1]


def style(ax):
    ax.grid(True, color=MUTED, alpha=0.3, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camels-dir", type=Path, required=True)
    p.add_argument("--gauge", type=int, default=15008)
    p.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    args = p.parse_args()

    s = load_gauge(args.camels_dir, args.gauge)
    obs = s.dropna()

    # ---- 1. Statistics ----
    gap_len, gap_start, gap_end = longest_gap(s.loc[obs.index[0]:obs.index[-1]])
    print(f"Gauge {args.gauge}")
    print(f"  Record (pehla se aakhri observed din): {obs.index[0].date()} to {obs.index[-1].date()}")
    print(f"  Observed din: {len(obs)} / {len(s)} ({100 * len(obs) / len(s):.1f}%)")
    print(f"  Q (m3/s): min {obs.min():.2f}, median {obs.median():.2f}, "
          f"mean {obs.mean():.2f}, max {obs.max():.2f}")
    print(f"  Zero flow wale din: {(obs == 0).sum()}")
    print(f"  Negative values: {(obs < 0).sum()}")
    if gap_len:
        print(f"  Sabse lamba gap: {gap_len} din ({gap_start.date()} to {gap_end.date()})")
    # Ek din se agle din flow 10 guna se zyada badle to flag (data error ho sakta hai,
    # ya asli flash flood bhi). Sirf dekhne ke liye, kuch hataya nahi ja raha.
    ratio = (obs / obs.shift(1)).replace([float("inf")], pd.NA).dropna()
    print(f"  Din-se-din 10x se zyada jump: {(ratio > 10).sum()} baar")

    args.fig_dir.mkdir(parents=True, exist_ok=True)

    # ---- 2a. Daily hydrograph ----
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(s.index, s.values, color=LINE, linewidth=0.6)  # NaN par line toot jaati hai
    ax.set_title(f"Daily observed streamflow, gauge {args.gauge} (gaps = missing data)",
                 loc="left")
    ax.set_ylabel("Q (m³/s)")
    style(ax)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"{args.gauge}_hydrograph.png", dpi=150)
    plt.close(fig)

    # ---- 2b. Har saal data availability ----
    avail = s.notna().groupby(s.index.year).mean() * 100
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.bar(avail.index, avail.values, color=LINE, width=0.8)
    ax.axhline(90, color=MUTED, linestyle="--", linewidth=1)
    ax.text(avail.index[0] - 0.4, 92, "90%", color="#555", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_title(f"Observed days per year (%), gauge {args.gauge}", loc="left")
    ax.set_ylabel("% days")
    style(ax)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"{args.gauge}_availability.png", dpi=150)
    plt.close(fig)

    # ---- 2c. Mahine-wise average (seasonal cycle) ----
    monthly = obs.groupby(obs.index.month).mean()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(monthly.index, monthly.values, color=LINE, width=0.7)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_title(f"Mean daily streamflow by month, gauge {args.gauge}", loc="left")
    ax.set_ylabel("Q (m³/s)")
    style(ax)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"{args.gauge}_monthly.png", dpi=150)
    plt.close(fig)

    print(f"\nFigures saved in: {args.fig_dir}/")


if __name__ == "__main__":
    main()
