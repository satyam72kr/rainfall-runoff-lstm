"""
Step 1d (sanity check): ERA5 catchment rainfall/temperature ko IMD se compare karna.

IMD yahan sirf CHECK ke liye hai, model ka input nahi. Sawaal:
  1. ERA5 runoff ratio 1 se zyada aaya. Kya IMD ke saath Q/P < 1 aata hai?
     Agar haan, to problem ERA5 rainfall mein hai, streamflow data mein nahi.
  2. ERA5 aur IMD ki daily/monthly baarish kitni match karti hai (correlation)?
     LSTM ke liye timing ka sahi hona total amount se zyada zaroori hai.

IMD sources (CAMELS-IND forcing ke andar):
  rainfall: Pai et al. (2014), Mausam 65(1), 1-18
  temperature: Srivastava et al. (2009), Atmos. Sci. Lett. 10, 249-254

Usage:
    python scripts/04_compare_era5_imd.py \
        --camels-dir /home/spt/satyam/25CL06010/data/camels_ind \
        --era5-csv data_processed/15008_era5_daily.csv --gauge 15008
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ERA5_COLOR = "#2a6fb0"
IMD_COLOR = "#d9822b"


def read_dated(path, cols):
    df = pd.read_csv(path, usecols=["year", "month", "day"] + cols)
    df.index = pd.to_datetime(df[["year", "month", "day"]])
    return df[cols]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camels-dir", type=Path, required=True)
    p.add_argument("--era5-csv", type=Path, required=True)
    p.add_argument("--gauge", type=int, default=15008)
    p.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    args = p.parse_args()

    era5 = pd.read_csv(args.era5_csv, index_col="date", parse_dates=True)
    imd = read_dated(args.camels_dir / "catchment_mean_forcings" / f"{args.gauge:05d}.csv",
                     ["prcp(mm/day)", "tavg(C)"])
    imd.columns = ["prcp_imd", "tavg_imd"]
    q = read_dated(args.camels_dir / "streamflow_timeseries" / "streamflow_observed.csv",
                   [str(args.gauge)])[str(args.gauge)]
    area = pd.read_csv(args.camels_dir / "attributes_csv" / "camels_ind_topo.csv",
                       index_col="gauge_id").loc[args.gauge, "cwc_area"]
    q_mm = (q * 86400 / (area * 1e6) * 1000).rename("q_mm")  # m3/s -> mm/day

    df = pd.concat([era5, imd, q_mm], axis=1).dropna(subset=["prcp_mm", "prcp_imd"])
    print(f"Common days (ERA5 + IMD): {len(df)} "
          f"({df.index[0].date()} to {df.index[-1].date()})")

    # ---- 1. Annual totals ----
    yearly = df[["prcp_mm", "prcp_imd"]].resample("YS").sum(min_count=360).dropna()
    print("\nMean annual rainfall (mm/yr):")
    print(f"  ERA5 {yearly['prcp_mm'].mean():.0f}  |  IMD {yearly['prcp_imd'].mean():.0f}  "
          f"|  ERA5/IMD = {yearly['prcp_mm'].mean() / yearly['prcp_imd'].mean():.2f}")

    # ---- 2. Runoff ratio dono ke saath (sirf jin dino Q observed hai) ----
    wq = df.dropna(subset=["q_mm"])
    print(f"\nRunoff ratio Q/P ({len(wq)} days with observed Q):")
    print(f"  with ERA5: {wq['q_mm'].mean() / wq['prcp_mm'].mean():.2f}")
    print(f"  with IMD : {wq['q_mm'].mean() / wq['prcp_imd'].mean():.2f}")

    # ---- 3. Correlation (timing kitna match karta hai) ----
    monthly = df[["prcp_mm", "prcp_imd"]].resample("MS").sum()
    print("\nPearson correlation ERA5 vs IMD rainfall:")
    print(f"  daily  : {df['prcp_mm'].corr(df['prcp_imd']):.2f}")
    print(f"  monthly: {monthly['prcp_mm'].corr(monthly['prcp_imd']):.2f}")
    print(f"  annual : {yearly['prcp_mm'].corr(yearly['prcp_imd']):.2f}")

    # ---- 4. Temperature ----
    t = df[["t2m_c", "tavg_imd"]].dropna()
    print(f"\nTemperature: ERA5 t2m mean {t['t2m_c'].mean():.1f} C, "
          f"IMD tavg mean {t['tavg_imd'].mean():.1f} C, "
          f"daily corr {t['t2m_c'].corr(t['tavg_imd']):.2f}")
    print("  (Note: IMD tavg = (tmax+tmin)/2, ERA5 = 24 hourly values ka mean, "
          "definition alag hai, thoda fark normal hai)")

    # ---- 5. Plot: monthly climatology, ek axis, do series ----
    clim = df[["prcp_mm", "prcp_imd"]].groupby(df.index.month).mean()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(clim.index, clim["prcp_mm"], color=ERA5_COLOR, linewidth=2,
            marker="o", markersize=5, label="ERA5")
    ax.plot(clim.index, clim["prcp_imd"], color=IMD_COLOR, linewidth=2,
            marker="s", markersize=5, label="IMD")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_ylabel("Rainfall (mm/day)")
    ax.set_title(f"Mean daily rainfall by month, catchment {args.gauge}", loc="left")
    ax.grid(True, color="#9aa3ad", alpha=0.3, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    out = args.fig_dir / f"{args.gauge}_era5_vs_imd_monthly.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nFigure saved: {out}")


if __name__ == "__main__":
    main()
