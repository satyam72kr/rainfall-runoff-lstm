"""
Step 2: Model ke liye ek final table banana aur train/validation/test split karna.

Output table (data_processed/<gauge>_dataset.csv):
    date, prcp_mm, t2m_c, q_m3s, split
    split = warmup / train / val / test / unused

Split choices (time-based, water year June-May):
    warmup : 1979-06-01 to 1980-05-31  (sirf LSTM ka input history, koi target nahi)
    train  : 1980-06-01 to 2004-05-31  (24 water years)
    val    : 2004-06-01 to 2010-05-31  (6 water years)
    test   : 2010-06-01 to 2016-05-31  (6 water years)
    unused : 2016-06-01 onwards (2017-2018 mein streamflow patchy hai)

Kyun time-based split (random nahi):
    Aaj ka flow kal ke flow jaisa hota hai (autocorrelation). Random split mein test
    din ke aas paas ke din training mein aa jaate hain aur score jhootha achha aata
    hai. Hydrology mein isko split-sample test kehte hain:
    Klemes, V. (1986), Operational testing of hydrological simulation models,
    Hydrological Sciences Journal 31(1), 13-24.
    LSTM rainfall-runoff mein bhi temporal split: Kratzert et al. (2018), HESS 22, 6005-6022.

Kyun June-May water year: ek monsoon season do sets mein na kate.

Quality control: tez flow ke beech akele aane wale zeros (data error) NaN kiye jaate hain.
Rule flag_suspicious_zeros() mein hai. Hataye gaye din <gauge>_removed_zeros.csv mein.

Usage:
    python scripts/05_make_dataset.py \
        --camels-dir /home/spt/satyam/25CL06010/data/camels_ind \
        --era5-csv data_processed/15008_era5_daily.csv --gauge 15008
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SPLITS = {
    "warmup": ("1979-06-01", "1980-05-31"),
    "train": ("1980-06-01", "2004-05-31"),
    "val": ("2004-06-01", "2010-05-31"),
    "test": ("2010-06-01", "2016-05-31"),
}
SPLIT_SHADE = {"train": "#e8eef5", "val": "#fbeedd", "test": "#e6f2e6"}


def flag_suspicious_zeros(q: pd.Series, window: int, threshold: float,
                          report_csv: Path) -> pd.Series:
    """
    Quality control: woh zeros jo tez flow ke beech mein akele aate hain, galat maane jaate hain.

    Rule (simple QC rule, koi paper reference nahi, README mein documented):
      Agar Q = 0 hai aur aage-peeche ke `window` dinon (khud ko chhod kar) ke observed Q
      ka median > `threshold` m3/s hai, to woh zero NaN kar diya jaata hai.
      Inhe interpolate NAHI karte, sirf missing maante hain.
    """
    q = q.copy()
    neighbours = pd.concat([q.shift(k) for k in range(-window, window + 1) if k != 0], axis=1)
    nb_median = neighbours.median(axis=1, skipna=True)
    bad = (q == 0) & (nb_median > threshold)

    report = pd.DataFrame({"q_m3s": q[bad], "neighbour_median": nb_median[bad].round(1)})
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(report_csv, index_label="date")

    print(f"Suspicious zeros (neighbour median > {threshold} m3/s, +-{window} days): "
          f"{int(bad.sum())} din -> NaN kiye")
    if bad.any():
        print("  Mahine-wise:", bad[bad].groupby(bad[bad].index.month).size().to_dict())
        print(f"  List saved: {report_csv}")
    q[bad] = float("nan")
    return q


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camels-dir", type=Path, required=True)
    p.add_argument("--era5-csv", type=Path, required=True)
    p.add_argument("--gauge", type=int, default=15008)
    p.add_argument("--out-dir", type=Path, default=Path("data_processed"))
    p.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    p.add_argument("--zero-window", type=int, default=3, help="days on each side")
    p.add_argument("--zero-threshold", type=float, default=10.0, help="m3/s")
    args = p.parse_args()

    era5 = pd.read_csv(args.era5_csv, index_col="date", parse_dates=True)
    q = pd.read_csv(args.camels_dir / "streamflow_timeseries" / "streamflow_observed.csv",
                    usecols=["year", "month", "day", str(args.gauge)])
    q.index = pd.to_datetime(q[["year", "month", "day"]])
    q = q[str(args.gauge)].rename("q_m3s")

    q = flag_suspicious_zeros(q, window=args.zero_window,
                              threshold=args.zero_threshold,
                              report_csv=args.out_dir / f"{args.gauge}_removed_zeros.csv")

    df = era5.join(q, how="left")
    df.index.name = "date"
    df["split"] = "unused"
    for name, (a, b) in SPLITS.items():
        df.loc[a:b, "split"] = name
    df = df.loc[SPLITS["warmup"][0]:]  # warmup se pehle ka forcing nahi chahiye

    # ---- Checks ----
    assert df[["prcp_mm", "t2m_c"]].notna().all().all(), "Forcing mein NaN hai!"

    obs = df["q_m3s"].dropna()
    zeros = obs[obs == 0]
    print("\nZero-flow days per month (cleaning ke BAAD):")
    print((zeros.groupby(zeros.index.month).size()
           .reindex(range(1, 13), fill_value=0)).to_string())
    monsoon_zeros = zeros[zeros.index.month.isin([6, 7, 8, 9])]
    print(f"Monsoon (Jun-Sep) mein bache zero days: {len(monsoon_zeros)} "
          "(June ke shuruaati din normal hain, monsoon aane se pehle nadi sookhi hoti hai)")

    print("\nSplit summary:")
    summ = df.groupby("split").agg(
        start=("q_m3s", lambda s: s.index.min().date()),
        end=("q_m3s", lambda s: s.index.max().date()),
        days=("q_m3s", "size"),
        q_observed=("q_m3s", "count"),
        q_mean=("q_m3s", "mean"),
        p_mean=("prcp_mm", "mean"),
    ).reindex(["warmup", "train", "val", "test", "unused"]).round(2)
    print(summ.to_string())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.gauge}_dataset.csv"
    df.round(4).to_csv(out)
    print(f"\nSaved: {out}")

    # ---- Plot: hydrograph with split periods shaded ----
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ymax = df["q_m3s"].max() * 1.05
    for name, color in SPLIT_SHADE.items():
        a, b = (pd.Timestamp(x) for x in SPLITS[name])
        ax.axvspan(a, b, color=color, zorder=0)
        ax.text(a + (b - a) / 2, ymax * 0.97, name, ha="center", va="top",
                fontsize=10, color="#333")
    ax.plot(df.index, df["q_m3s"], color="#2a6fb0", linewidth=0.5, zorder=1)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Q (m³/s)")
    ax.set_title(f"Observed streamflow and time-based split, gauge {args.gauge}", loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig_dir / f"{args.gauge}_split.png", dpi=150)
    plt.close(fig)
    print(f"Figure saved: {args.fig_dir / f'{args.gauge}_split.png'}")


if __name__ == "__main__":
    main()
