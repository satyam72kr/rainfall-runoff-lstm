"""
Step 1a: CAMELS-IND se ek suitable catchment chunna.

Yeh script koi model nahi chalata. Yeh sirf har catchment ki "kundli" ek table
mein jodta hai (area, dams, kitna streamflow data hai) aur criteria ke hisaab se
candidates ki list deta hai. Final choice hum table dekh kar khud karenge.

Data: CAMELS-IND v2.2 (Mangukiya et al., 2025, ESSD 17, 461-491,
doi:10.5194/essd-17-461-2025). Observed streamflow ka original source
CWC / India-WRIS hai.

Usage:
    python scripts/01_select_catchment.py \
        --camels-dir /home/spt/satyam/25CL06010/data/camels_ind \
        --out outputs/catchment_candidates.csv
"""

import argparse
from pathlib import Path

import pandas as pd

BASIN_NAMES = {
    3: "Godavari", 4: "Krishna", 5: "Cauvery", 6: "Subernarekha",
    7: "Brahmani-Baitarni", 8: "Mahanadi", 9: "Pennar", 10: "Mahi",
    11: "Sabarmati", 12: "Narmada", 13: "Tapi", 14: "WFR Tapi-Tadri",
    15: "WFR Tadri-Kanyakumari", 16: "EFR Mahanadi-Pennar",
    17: "EFR Pennar-Kanyakumari",
}
ODISHA_BASINS = {6, 7, 8}  # Subernarekha, Brahmani-Baitarni, Mahanadi


def load_attributes(camels_dir: Path) -> pd.DataFrame:
    """Name, topo aur anth attribute files ko gauge_id par jodta hai."""
    att = camels_dir / "attributes_csv"
    name = pd.read_csv(att / "camels_ind_name.csv")
    topo = pd.read_csv(
        att / "camels_ind_topo.csv",
        usecols=["gauge_id", "cwc_lat", "cwc_lon", "cwc_area", "ghi_area"],
    )
    anth = pd.read_csv(
        att / "camels_ind_anth.csv",
        usecols=["gauge_id", "num_dams", "n_dams", "reservoir_index"],
    )
    return name.merge(topo, on="gauge_id").merge(anth, on="gauge_id")


def streamflow_stats(camels_dir: Path) -> pd.DataFrame:
    """Har catchment ke observed streamflow ki availability nikalta hai."""
    q = pd.read_csv(camels_dir / "streamflow_timeseries" / "streamflow_observed.csv")
    q.index = pd.to_datetime(q[["year", "month", "day"]])
    q = q.drop(columns=["year", "month", "day"])
    q.columns = q.columns.astype(int)  # "3001" -> 3001, attributes se match karne ke liye

    observed = q.notna()
    frac_per_year = observed.groupby(observed.index.year).mean()

    stats = pd.DataFrame({
        "obs_days": observed.sum(),
        "first_obs": q.apply(lambda s: s.first_valid_index()),
        "last_obs": q.apply(lambda s: s.last_valid_index()),
        # Woh saal jinme 90% ya zyada din ka data hai
        "good_years": (frac_per_year >= 0.9).sum(),
        # Negative discharge physically galat hai, data error ka sign
        "neg_values": (q < 0).sum(),
    })
    stats.index.name = "gauge_id"
    return stats.reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camels-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/catchment_candidates.csv"))
    p.add_argument("--min-area", type=float, default=1000, help="km2")
    p.add_argument("--max-area", type=float, default=5000, help="km2")
    p.add_argument("--min-avail", type=float, default=70, help="flow_availability %%")
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()

    df = load_attributes(args.camels_dir).merge(
        streamflow_stats(args.camels_dir), on="gauge_id", how="left")

    df["basin_code"] = df["gauge_id"] // 1000
    df["basin"] = df["basin_code"].map(BASIN_NAMES)
    df["odisha_basin"] = df["basin_code"].isin(ODISHA_BASINS)

    # Shapefile GHI ka hai. Agar GHI area CWC area se bahut alag hai to
    # boundary par bharosa kam hai.
    df["area_mismatch_pct"] = (100 * (df["ghi_area"] - df["cwc_area"]).abs()
                               / df["cwc_area"]).round(1)

    # reservoir_index khaali hai aur dono sources mein 0 dams hain -> koi dam nahi, 0 maano.
    # Dam hain par index khaali hai -> unknown hi rehne do (NaN).
    no_dams = (df["num_dams"].fillna(0) == 0) & (df["n_dams"].fillna(0) == 0)
    df.loc[no_dams & df["reservoir_index"].isna(), "reservoir_index"] = 0.0

    cand = df[
        df["cwc_area"].between(args.min_area, args.max_area)
        & (df["flow_availability"] >= args.min_avail)
    ].sort_values(["reservoir_index", "good_years"],
                  ascending=[True, False], na_position="last")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values("gauge_id").to_csv(args.out.with_name("all_catchments_summary.csv"),
                                      index=False)
    cand.to_csv(args.out, index=False)

    cols = ["gauge_id", "cwc_site_name", "basin", "cwc_river", "cwc_area",
            "area_mismatch_pct", "flow_availability", "good_years",
            "first_obs", "last_obs", "num_dams", "n_dams", "reservoir_index",
            "neg_values"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)

    print(f"Total catchments: {len(df)}")
    print(f"Criteria pass karne wale: {len(cand)} "
          f"(area {args.min_area:.0f}-{args.max_area:.0f} km2, "
          f"availability >= {args.min_avail:.0f}%)\n")
    print(f"Top {args.top} (kam reservoir_index pehle, phir zyada good_years):")
    print(cand[cols].head(args.top).to_string(index=False))
    print("\nOdisha basins (06, 07, 08) wale candidates:")
    print(cand.loc[cand["odisha_basin"], cols].to_string(index=False))
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
