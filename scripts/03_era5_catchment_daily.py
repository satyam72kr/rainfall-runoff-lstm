"""
Step 1c: ERA5 hourly (tp, t2m) se ek catchment ka daily area-weighted average banana.

Kya hota hai:
  1. CAMELS-IND shapefile se catchment ka polygon nikalna
  2. Catchment ke aas paas ke ERA5 grid cells ke liye weight nikalna:
     weight = cell ka jitna area catchment ke andar hai / catchment ka total area
     (area equal-area projection EPSG:6933 mein naapa jaata hai)
  3. Sirf us chhote box ka ERA5 padhna (61 GB poora load nahi hota)
  4. Hourly ko daily banana:
       tp  : accumulated (m) -> D 01:00 se D+1 00:00 ka sum x 1000 = mm/day
       t2m : instantaneous (K) -> D 00:00 se 23:00 ka mean - 273.15 = degC
     Jis din 24 ghante poore nahi, woh NaN.
  5. CSV save: date, prcp_mm, t2m_c

Data: ERA5 (Hersbach et al., 2020, QJRMS 146, 1999-2049).

Usage:
    python scripts/03_era5_catchment_daily.py \
        --shapefile /home/spt/satyam/25CL06010/data/camels_ind/shapefiles_catchment/merged/all_catchments.shp \
        --gauge 15008 \
        --tp-glob "/home/spt/satyam/25CL06010/data/era5/ERA5_precip/*.nc" \
        --t2m-glob "/home/spt/satyam/25CL06010/data/era5/era5_t2m_1h/*.nc" \
        --start 1979-01-01 --end 2018-12-31 \
        --camels-dir /home/spt/satyam/25CL06010/data/camels_ind
"""

import argparse
import glob
from pathlib import Path

import dask
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

RES = 0.25  # ERA5 grid spacing (degree)


# ----------------------------------------------------------------------------
# 1. Catchment polygon aur grid cell weights
# ----------------------------------------------------------------------------
def catchment_polygon(shapefile: Path, gauge: int):
    g = gpd.read_file(shapefile)
    # Shapefile mein gauge_id text hai ("15008" ya "03001"), isliye int mein badlo
    g["gid"] = g["gauge_id"].astype(int)
    sel = g[g["gid"] == gauge]
    if len(sel) != 1:
        raise ValueError(f"Gauge {gauge} ke liye {len(sel)} polygon mile, 1 chahiye tha")
    if g.crs is None or g.crs.to_epsg() != 4326:
        sel = sel.to_crs(4326)
    return sel.geometry.iloc[0]


def cell_weights(poly, lats: np.ndarray, lons: np.ndarray) -> gpd.GeoDataFrame:
    """Har grid cell (centre lat, lon) ka box banao aur catchment ke saath overlap naapo."""
    rows = []
    for la in lats:
        for lo in lons:
            rows.append({"latitude": la, "longitude": lo,
                         "geometry": box(lo - RES / 2, la - RES / 2,
                                         lo + RES / 2, la + RES / 2)})
    cells = gpd.GeoDataFrame(rows, crs=4326)

    cells_eq = cells.to_crs(6933)  # equal-area, units = m2
    poly_eq = gpd.GeoSeries([poly], crs=4326).to_crs(6933).iloc[0]
    cells["overlap_km2"] = cells_eq.intersection(poly_eq).area / 1e6
    cells["frac_of_cell_inside"] = cells["overlap_km2"] / (cells_eq.area / 1e6)

    cells = cells[cells["overlap_km2"] > 0].copy()
    cells["weight"] = cells["overlap_km2"] / cells["overlap_km2"].sum()
    return cells


def weights_dataarray(cells, lats, lons) -> xr.DataArray:
    w = xr.DataArray(np.zeros((len(lats), len(lons))),
                     coords={"latitude": lats, "longitude": lons},
                     dims=("latitude", "longitude"))
    for _, r in cells.iterrows():
        w.loc[dict(latitude=r["latitude"], longitude=r["longitude"])] = r["weight"]
    return w


# ----------------------------------------------------------------------------
# 2. ERA5 padhna aur catchment average
# ----------------------------------------------------------------------------
def open_box(pattern: str, var: str, bounds, t0, t1) -> xr.DataArray:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Koi file nahi mili: {pattern}")
    ds = xr.open_mfdataset(files, combine="by_coords")
    ds = ds.drop_vars(["number", "expver"], errors="ignore")
    minx, miny, maxx, maxy = bounds
    # ERA5 mein latitude upar se neeche (40 -> 0) hai, isliye slice(north, south)
    da = ds[var].sel(latitude=slice(maxy + RES, miny - RES),
                     longitude=slice(minx - RES, maxx + RES),
                     valid_time=slice(t0, t1))
    return da


def catchment_mean(da: xr.DataArray, w: xr.DataArray) -> pd.Series:
    w = w.reindex_like(da.isel(valid_time=0), fill_value=0.0)
    s = (da * w).sum(("latitude", "longitude")).compute()
    return s.to_series()


# ----------------------------------------------------------------------------
# 3. Plot: catchment aur grid weights (sirf check ke liye, koi country border nahi)
# ----------------------------------------------------------------------------
def plot_weights(poly, cells, gauge, out_png: Path):
    fig, ax = plt.subplots(figsize=(6, 6))
    cmap = plt.get_cmap("Blues")
    for _, r in cells.iterrows():
        x, y = r.geometry.exterior.xy
        ax.fill(x, y, color=cmap(0.15 + 0.8 * r["frac_of_cell_inside"]),
                edgecolor="white", linewidth=2)
        ax.text(r["longitude"], r["latitude"], f"{r['weight']:.2f}",
                ha="center", va="center", fontsize=9, color="#222")
    for geom in getattr(poly, "geoms", [poly]):
        x, y = geom.exterior.xy
        ax.plot(x, y, color="#c0392b", linewidth=1.5, label="catchment boundary")
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"ERA5 cells and weights, gauge {gauge}\n"
                 f"(number = weight, darker = larger share of cell inside)", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:1], labels[:1], loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapefile", type=Path, required=True)
    p.add_argument("--gauge", type=int, default=15008)
    p.add_argument("--tp-glob", required=True)
    p.add_argument("--t2m-glob", required=True)
    p.add_argument("--start", default="1979-01-01")
    p.add_argument("--end", default="2018-12-31")
    p.add_argument("--out-dir", type=Path, default=Path("data_processed"))
    p.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    p.add_argument("--camels-dir", type=Path, default=None,
                   help="Diya to water balance check (runoff ratio) bhi print hoga")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    dask.config.set(scheduler="threads", num_workers=args.workers)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)

    # ---- polygon aur weights ----
    poly = catchment_polygon(args.shapefile, args.gauge)
    tp = open_box(args.tp_glob, "tp", poly.bounds,
                  start + pd.Timedelta(hours=1),            # D 01:00 se
                  end + pd.Timedelta(days=1))                 # last day ka 00:00 next day
    t2m = open_box(args.t2m_glob, "t2m", poly.bounds,
                   start, end + pd.Timedelta(hours=23))

    lats, lons = tp["latitude"].values, tp["longitude"].values
    cells = cell_weights(poly, lats, lons)
    poly_km2 = gpd.GeoSeries([poly], crs=4326).to_crs(6933).area.iloc[0] / 1e6
    print(f"Gauge {args.gauge}: polygon area {poly_km2:.0f} km2, "
          f"{len(cells)} ERA5 cells touch karte hain")
    print(cells[["latitude", "longitude", "overlap_km2",
                 "frac_of_cell_inside", "weight"]].round(3).to_string(index=False))
    cells.drop(columns="geometry").to_csv(
        args.out_dir / f"{args.gauge}_era5_weights.csv", index=False)
    plot_weights(poly, cells, args.gauge, args.fig_dir / f"{args.gauge}_era5_weights.png")

    w = weights_dataarray(cells, lats, lons)

    # ---- rainfall ----
    print("\ntp padh raha hoon (thoda time lagega)...")
    p_h = catchment_mean(tp, w)
    n_neg = int((p_h < 0).sum())
    p_h = p_h.clip(lower=0)  # GRIB packing se kabhi kabhi bahut chhote negative aate hain
    p_h.index = p_h.index - pd.Timedelta(hours=1)  # ab D 00:00..23:00 = din D
    prcp = p_h.resample("D").sum(min_count=24) * 1000.0
    prcp_count = p_h.resample("D").count()
    prcp[prcp_count < 24] = np.nan

    # ---- temperature ----
    print("t2m padh raha hoon...")
    t_h = catchment_mean(t2m, w)
    t2m_c = t_h.resample("D").mean() - 273.15
    t2m_c[t_h.resample("D").count() < 24] = np.nan

    daily = pd.DataFrame({"prcp_mm": prcp, "t2m_c": t2m_c}).loc[start:end]
    daily.index.name = "date"
    out_csv = args.out_dir / f"{args.gauge}_era5_daily.csv"
    daily.round(4).to_csv(out_csv)

    # ---- checks ----
    print(f"\nSaved: {out_csv}")
    print(f"  Days: {len(daily)} ({daily.index[0].date()} to {daily.index[-1].date()})")
    print(f"  NaN days: prcp {daily['prcp_mm'].isna().sum()}, t2m {daily['t2m_c'].isna().sum()}")
    print(f"  Hourly tp negative values (0 kar diye): {n_neg}")
    annual_p = daily["prcp_mm"].resample("YS").sum(min_count=360)
    print(f"  Mean annual rainfall: {annual_p.mean():.0f} mm/yr "
          f"(range {annual_p.min():.0f} to {annual_p.max():.0f})")
    print(f"  t2m: mean {daily['t2m_c'].mean():.1f} C, "
          f"min {daily['t2m_c'].min():.1f}, max {daily['t2m_c'].max():.1f}")

    if args.camels_dir is not None:
        q = pd.read_csv(args.camels_dir / "streamflow_timeseries" / "streamflow_observed.csv",
                        usecols=["year", "month", "day", str(args.gauge)])
        q.index = pd.to_datetime(q[["year", "month", "day"]])
        q = q[str(args.gauge)]
        area = pd.read_csv(args.camels_dir / "attributes_csv" / "camels_ind_topo.csv",
                           index_col="gauge_id").loc[args.gauge, "cwc_area"]
        q_mm = q * 86400 / (area * 1e6) * 1000  # m3/s -> mm/day
        both = pd.concat([daily["prcp_mm"], q_mm.rename("q_mm")], axis=1).dropna()
        rr = both["q_mm"].mean() / both["prcp_mm"].mean()
        print(f"\n  Water balance check ({len(both)} common days, area {area:.0f} km2):")
        print(f"    mean P {both['prcp_mm'].mean():.2f} mm/day, "
              f"mean Q {both['q_mm'].mean():.2f} mm/day, runoff ratio Q/P = {rr:.2f}")
        if rr > 1:
            print("    Q/P > 1: nadi mein baarish se zyada paani! ERA5 rainfall "
                  "underestimate ho rahi hai (ya area/data issue).")


if __name__ == "__main__":
    main()
