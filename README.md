# Rainfall-Runoff Prediction with LSTM (ERA5 forcing, Nethravathi catchment)

Predicting daily streamflow of the Nethravathi river at Bantwal (Karnataka, India) from ERA5 rainfall and 2 m temperature with a Long Short-Term Memory (LSTM) network, evaluated with NSE, KGE and RMSE against a persistence baseline.

Author: Satyam Kumar, M.Tech Climate Science and Technology, IIT Bhubaneswar

---

## 1. Problem

Rain that falls on a catchment reaches the river with a delay: part of it is stored in soil and groundwater and released over weeks to months. Streamflow on a given day therefore depends on the history of rainfall and temperature, not only on the same day's weather. LSTMs keep an internal memory (cell state) and have been shown to model this rainfall-runoff relationship well (Kratzert et al., 2018).

**Task:** given the past 365 days of catchment-average ERA5 rainfall and temperature, predict today's streamflow (m³/s). Observed streamflow is **not** used as a model input.

## 2. Catchment and data

| Item | Details |
|---|---|
| Catchment | Nethravathi at Bantwal, CAMELS-IND gauge `15008`, Western Ghats, 3,184 km² (CWC area) |
| Why this catchment | No dams in either dam database in CAMELS-IND, 36 complete years of streamflow (1980 to 2015), small difference between CWC and GHI catchment areas (3.5%) |
| Streamflow | Observed daily discharge from CAMELS-IND v2.2 (Mangukiya et al., 2025), originally from CWC via India-WRIS |
| Catchment boundary | CAMELS-IND shapefile (`shapefiles_catchment/merged/all_catchments.shp`) |
| Forcing | ERA5 hourly total precipitation (`tp`) and 2 m temperature (`t2m`), 0.25° (Hersbach et al., 2020) |

Raw data is not included in this repository. CAMELS-IND is available on Zenodo (doi:10.5281/zenodo.14999580, CC BY 4.0) and ERA5 from the Copernicus Climate Data Store. The processed daily table for this catchment (`data_processed/15008_dataset.csv`) is included so that the modelling steps can be reproduced. It contains modified Copernicus Climate Change Service information and data derived from CAMELS-IND.

## 3. Method

### 3.1 Pipeline

| Script | Step |
|---|---|
| `01_select_catchment.py` | Rank CAMELS-IND catchments by area (1000 to 5000 km²), data availability and dam influence |
| `02_check_streamflow.py` | Inspect observed streamflow: gaps, zero flows, seasonal cycle |
| `03_era5_catchment_daily.py` | Area-weighted catchment average of ERA5, hourly to daily |
| `04_compare_era5_imd.py` | Sanity check of ERA5 against IMD rainfall and temperature (IMD is not used in the model) |
| `05_make_dataset.py` | Quality control, merge forcing and streamflow, time-based split |
| `06_persistence_baseline.py` | Persistence baseline |
| `07_train_lstm.py` | Train LSTM, early stopping, evaluation |
| `08_plot_results.py` | Learning curves, hydrograph and scatter plots |
| `09_summarize_seeds.py` | Mean and spread over 5 random seeds, ensemble mean |

### 3.2 Choices and references

| Choice | Value | Reference / reason |
|---|---|---|
| Catchment average | Area-weighted over all ERA5 cells intersecting the catchment (13 cells), areas computed in an equal-area projection (EPSG:6933) | Cells only partly inside the catchment get a proportionally smaller weight |
| Daily aggregation | `tp`: sum of the 24 hourly accumulations from 01 UTC to 00 UTC next day, × 1000 (mm/day). `t2m`: mean of 00 to 23 UTC, °C | In hourly ERA5, `tp` is accumulated over the hour ending at the validity time, and the daily total includes the 00 UTC step of the next day (ECMWF Confluence, "Conversion table for accumulated variables") |
| Quality control | Zero flows surrounded by flowing days (median of ±3 neighbouring days > 10 m³/s) set to missing, not interpolated; 67 days removed | Simple rule written for this project. The removed dates are saved in `data_processed/15008_removed_zeros.csv` |
| Split | Train 1980-06 to 2004-05, validation 2004-06 to 2010-05, test 2010-06 to 2016-05 (June to May water years) | Split-sample test (Klemeš, 1986); temporal split as in Kratzert et al. (2018). Water years keep each monsoon inside one split. 2017 to 2018 excluded because streamflow is patchy |
| Warm-up | ERA5 from 1979-06 gives full 365-day input history for the first training day | |
| Normalization | Mean and standard deviation from the training period only | Avoids information leaking from validation/test |
| Model | 2-layer LSTM, 20 hidden units, dropout 0.1, input sequence 365 days, MSE loss, 5,301 parameters | Single-basin setup of Kratzert et al. (2018) |
| Training | Adam, learning rate 1e-3, batch 256 | Kingma and Ba (2015). Differs from Kratzert et al. (2018), who used batch size 512 and a fixed 50 epochs for single-basin models |
| Early stopping | Stop when validation NSE does not improve for 10 epochs, keep best epoch | Prechelt (1998) |
| Seeds | 5 random seeds, reported as mean ± std and as ensemble mean | Ensembles of LSTMs: Kratzert et al. (2019) |
| Metrics | NSE, KGE (with components r, alpha, beta), RMSE | Nash and Sutcliffe (1970); Gupta et al. (2009) |
| Baseline | Persistence: today's flow = yesterday's observed flow | Need for benchmarks when reporting NSE: Schaefli and Gupta (2007) |
| Evaluation days | Only days where both Q(t) and Q(t-1) are observed, identical for LSTM and persistence | Fair comparison |

Negative predicted flows are clipped to zero.

## 4. Results

### 4.1 Test period (2010-06 to 2016-05, 2,172 days)

| Model | NSE | KGE | RMSE (m³/s) |
|---|---|---|---|
| LSTM, 5 seeds (mean ± std) | 0.742 ± 0.009 | 0.835 ± 0.017 | 293 ± 5 |
| **LSTM ensemble (mean of 5 seeds)** | **0.746** | **0.839** | **291** |
| Persistence | 0.844 | 0.922 | 228 |

### 4.2 All splits (ensemble vs persistence, same days)

| Split | Model | NSE | KGE | r | alpha | beta | RMSE |
|---|---|---|---|---|---|---|---|
| Train | LSTM ensemble | 0.826 | 0.883 | 0.911 | 0.959 | 1.063 | 250.2 |
| Train | Persistence | 0.835 | 0.918 | 0.918 | 1.000 | 1.000 | 243.5 |
| Val | LSTM ensemble | 0.848 | 0.874 | 0.921 | 0.907 | 0.969 | 254.3 |
| Val | Persistence | 0.860 | 0.930 | 0.930 | 1.000 | 1.000 | 243.7 |
| Test | LSTM ensemble | 0.746 | 0.839 | 0.885 | 1.071 | 1.088 | 291.2 |
| Test | Persistence | 0.844 | 0.922 | 0.922 | 1.000 | 0.999 | 227.9 |

### 4.3 Interpretation

- Using only ERA5 rainfall and temperature, the LSTM reproduces the monsoon hydrograph, the post-monsoon recession and the dry-season low flows (test NSE 0.75, KGE 0.84).
- Persistence scores higher because it uses the previous day's **observed** flow, which the LSTM never sees. Persistence lags every flood rise by one day. Its alpha and beta are 1 by construction (it is the observed series shifted by one day), so its KGE mainly reflects correlation.
- Results are stable across seeds (test NSE std 0.009).
- Learning curves show training and validation loss decreasing together and levelling off, with no divergence, so there is no sign of overfitting (`outputs/figures/15008_lstm_seed42_learning_curve.png`). Early stopping selected epochs 13 to 46 across seeds.
- Validation NSE (about 0.85) is consistently higher than test NSE (about 0.74) for all seeds, so the gap is not random. The test period contains the largest flood in the record (about 6,000 m³/s in July 2013), which the model strongly underestimates.

### 4.4 Figures

| Figure | File |
|---|---|
| Streamflow and split periods | `outputs/figures/15008_split.png` |
| ERA5 cells and weights | `outputs/figures/15008_era5_weights.png` |
| ERA5 vs IMD monthly rainfall | `outputs/figures/15008_era5_vs_imd_monthly.png` |
| Learning curves | `outputs/figures/15008_lstm_seed42_learning_curve.png` |
| Test hydrograph 2013-14 | `outputs/figures/15008_lstm_seed42_test_2013.png` |
| Test scatter | `outputs/figures/15008_lstm_seed42_test_scatter.png` |

## 5. Limitations

1. **Water balance does not close.** Long-term runoff ratio (Q/P) is 1.14 with ERA5 and 1.12 with IMD rainfall. Likely causes are underestimation of orographic rainfall over the Western Ghats by gridded products (sparse high-altitude gauges, 0.25° grid) and/or uncertainty in rating-curve-based discharge at high flows. This was diagnosed, not corrected.
2. **ERA5 rainfall distribution.** ERA5 agrees with IMD at the monthly scale (r = 0.95; daily r = 0.74) and in annual total (ratio 0.99), but underestimates July to August rainfall and overestimates April to May.
3. **Extreme peaks are underestimated.** Observed flows above about 3,000 m³/s are consistently under-predicted (e.g. July 2013 peak about 6,000 m³/s, predicted about 1,900 m³/s).
4. **Monsoon onset.** The model tends to predict flow too early and too high in early June, when the first rains are absorbed by dry soil.
5. **Day definition.** ERA5 days are in UTC, while discharge is reported per local day. The 5.5-hour offset was not corrected.
6. **Single catchment, two inputs.** Results are for one catchment with only rainfall and temperature as inputs. No hyperparameter tuning was done.
7. **Quality control** for zero flows is a simple project-specific rule.

## 6. Reproduce

```bash
pip install -r requirements.txt
python -m pytest tests/ -v     # 12 tests

# Steps 1 to 5 need CAMELS-IND and ERA5 (paths are examples)
python scripts/01_select_catchment.py --camels-dir /path/to/camels_ind
python scripts/02_check_streamflow.py --camels-dir /path/to/camels_ind --gauge 15008
python scripts/03_era5_catchment_daily.py \
    --shapefile /path/to/camels_ind/shapefiles_catchment/merged/all_catchments.shp \
    --gauge 15008 --tp-glob "/path/to/era5/tp/*.nc" --t2m-glob "/path/to/era5/t2m/*.nc" \
    --start 1979-01-01 --end 2018-12-31 --camels-dir /path/to/camels_ind
python scripts/04_compare_era5_imd.py --camels-dir /path/to/camels_ind \
    --era5-csv data_processed/15008_era5_daily.csv --gauge 15008
python scripts/05_make_dataset.py --camels-dir /path/to/camels_ind \
    --era5-csv data_processed/15008_era5_daily.csv --gauge 15008

# Steps 6 to 9 run from the included data_processed/15008_dataset.csv
python scripts/06_persistence_baseline.py --dataset data_processed/15008_dataset.csv
for s in 1 2 3 4 5; do
  python scripts/07_train_lstm.py --dataset data_processed/15008_dataset.csv --seed $s
done
python scripts/09_summarize_seeds.py --gauge 15008 --seeds 1 2 3 4 5
python scripts/08_plot_results.py --run 15008_lstm_seed42 --year 2013   # after training seed 42
```

Training runs on CPU (about 5 to 10 minutes per seed with 4 threads).

## 7. Repository structure

```
rrlstm/            metrics.py (NSE, KGE, RMSE), data.py (sequences, normalization), model.py (LSTM)
scripts/           01 to 09, one script per step
tests/             unit tests for metrics and data windowing
data_processed/    processed daily table, ERA5 cell weights, removed zero-flow dates
outputs/results/   metrics (JSON), learning curves, ensemble predictions
outputs/figures/   figures listed above
outputs/models/    trained model weights (.pt)
```

## 8. References

- Gupta, H. V., Kling, H., Yilmaz, K. K. and Martinez, G. F. (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. *Journal of Hydrology*, 377, 80–91.
- Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146, 1999–2049.
- Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
- Klemeš, V. (1986). Operational testing of hydrological simulation models. *Hydrological Sciences Journal*, 31(1), 13–24.
- Kratzert, F., Klotz, D., Brenner, C., Schulz, K. and Herrnegger, M. (2018). Rainfall–runoff modelling using Long Short-Term Memory (LSTM) networks. *Hydrology and Earth System Sciences*, 22, 6005–6022.
- Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S. and Nearing, G. (2019). Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets. *Hydrology and Earth System Sciences*, 23, 5089–5110.
- Mangukiya, N. K., Kumar, K. B., Dey, P., Sharma, S., Bejagam, V., Mujumdar, P. P. and Sharma, A. (2025). CAMELS-IND: hydrometeorological time series and catchment attributes for 228 catchments in Peninsular India. *Earth System Science Data*, 17, 461–491. doi:10.5194/essd-17-461-2025
- Nash, J. E. and Sutcliffe, J. V. (1970). River flow forecasting through conceptual models part I: A discussion of principles. *Journal of Hydrology*, 10(3), 282–290.
- Pai, D. S., et al. (2014). Development of a new high spatial resolution (0.25° × 0.25°) long period (1901–2010) daily gridded rainfall data set over India and its comparison with existing data sets over the region. *Mausam*, 65(1), 1–18.
- Prechelt, L. (1998). Early stopping, but when? In *Neural Networks: Tricks of the Trade*, Lecture Notes in Computer Science 1524, Springer, 55–69.
- Schaefli, B. and Gupta, H. V. (2007). Do Nash values have value? *Hydrological Processes*, 21, 2075–2080.
