# Data quality, not model complexity, limits machine learning forecasts of fine particulate matter at newly deployed monitoring stations

Data and code for the article submitted to *Scientific Reports* (Odeh, 2026).

The study uses less than one year of daily PM2.5 from the first two reference monitoring stations of the
Palestinian Environment Quality Authority (EQA), Nablus and Jericho, with co-located observations of the
Palestinian Meteorological Department (PMD). It shows that two transcription errors among 366 records,
found by cross-checking PM2.5 against the Air Quality Index (AQI) reported by the same stations, reverse the
outcome of an eight-model forecasting comparison, and that lagged PM2.5 alone gives the best next-day forecast.

Related published work (weather forecasting at the PMD stations): Odeh, M.; Hasasneh, A. *AI* **2026**, 7, 242.
https://www.mdpi.com/2673-2688/7/7/242

## Repository structure

```
data/
    original EQA PM2.5 files and PMD meteorological files
    weather_pm_merged_final.xlsx       merged daily dataset (366 station-days) - input of all scripts
    weather_pm_merged_QC_flags.xlsx    same data + PM2.5_QC, QC_flag, QC_note
    weather_pm_ghg_final_clean.xlsx    version used in the preparation notebooks
notebooks/
 01_pm_preparation.ipynb
 02_merge_weather_pm.ipynb
code/
  qc_effect_classical.py               Table 1 (classical models), shared functions
  rerun_qc_models.py                   Table 1 (XGBoost, LSTM, GRU, CNN-LSTM; needs xgboost + tensorflow)
  ablation.py                          Table 2, permutation importance
  best_model_significance.py           Table 3, Figure 5 data
  predictability.py                    Supplementary Fig. S1
  make_figures.py                      Figures 2-5
figures/                               Figures 1-5 and S1 (Figure 1 editable: Fig1_workflow_editable.pptx)
results/                               outputs of the scripts
```

## Where each result comes from

| Item in the paper | Script | Output |
|---|---|---|
| Fig. 1 (workflow) | `figures/build_workflow_pptx.js` | `figures/Fig1_workflow.png`, `Fig1_workflow_editable.pptx` |
| Fig. 2, Supplementary Table S3 (AQI cross-check) | `code/make_figures.py` | `figures/Fig2_AQI_crosscheck.png` |
| Table 1, Fig. 3 (original vs validated data) | `code/qc_effect_classical.py`, `code/rerun_qc_models.py` | `results/table1_classical.txt`, `results/table1_xgb_dl_author_run.txt` |
| Table 2, Fig. 4 (input ablation) | `code/ablation.py` | `results/table2_ablation.txt` |
| Table 3, Fig. 5 (best model vs persistence) | `code/best_model_significance.py` | `results/table3_best_model.txt`, `results/p1_results.json` |
| Supplementary Fig. S1 (autocorrelation) | `code/predictability.py` | `results/figS1_autocorrelation.txt` |

## Data

| Station | Elevation | PM2.5 record | Station-days with PM2.5 |
|---|---|---|---|
| Nablus (NAB00003) | 570 m a.s.l. | 13 Jun 2024 – 5 May 2025 | 177 of 327 |
| Jericho (JER00005) | 260 m b.s.l. | 7 Sep 2024 – 5 May 2025 | 189 of 241 |

Columns: `Station, Date, Temperature, Sunshine, RH, PRESS, Rainfall, Wind, Month, Year, Day, DayOfWeek, AQI, PM2.5`.
Sunshine is not observed at Nablus and was filled with monthly means of the other PMD stations.

### Data validation

Each PM2.5 value was checked against the AQI reported for the same station-day (US EPA 2024 breakpoints);
they agree within ±1 AQI unit on 94% of days. Two Nablus values are decimal-shift errors and are corrected
(`PM2.5_QC` in `weather_pm_merged_QC_flags.xlsx`; the scripts apply the same correction):

| Station | Date | Recorded | Reported AQI | Corrected (AQI-implied) |
|---|---|---|---|---|
| NAB00003 | 2025-02-21 | 205.0 | 73 | 20.9 |
| NAB00003 | 2025-02-22 | 106.0 | 54 | 10.7 |

Four further records have AQI typing errors or moderate differences; their PM2.5 values are kept and flagged.

## Reproducing the results

```bash
pip install -r requirements.txt          # or: conda env create -f environment.yml
python code/qc_effect_classical.py       > results/table1_classical.txt
python code/rerun_qc_models.py           > results/table1_xgb_dl.txt
python code/ablation.py                  > results/table2_ablation.txt
python code/best_model_significance.py   > results/table3_best_model.txt
python code/predictability.py
python code/make_figures.py
```

Run from the repository root. In Jupyter, set `PATH` at the top of `rerun_qc_models.py` to the full path of
`data/processed/weather_pm_merged_final.xlsx`. Check values: persistence MAE 6.40 / RMSE 9.23 µg/m3;
Random Forest on validated data MAE 6.07 ± 0.01 / RMSE 8.51 ± 0.06 µg/m3 (seeds 0–4).

### Main results (test set, 42 samples; mean ± SD over seeds 0–4)

| Model | Original data MAE / RMSE | Validated data MAE / RMSE |
|---|---|---|
| Persistence | 6.40 / 9.23 | 6.40 / 9.23 |
| Linear Regression | 9.40 / 13.09 | 6.48 / 9.20 |
| Random Forest (all inputs) | 6.98 ± 0.11 / 9.63 ± 0.19 | 6.07 ± 0.01 / 8.51 ± 0.06 |
| Random Forest (lagged PM2.5 only) | – | 5.79 ± 0.02 / 7.94 ± 0.02 |
| SVR | 7.87 / 9.45 | 6.13 / 8.77 |
| XGBoost | 7.28 ± 0.10 / 10.51 ± 0.25 | 6.70 ± 0.12 / 9.33 ± 0.13 |
| LSTM | 5.81 ± 0.54 / 8.84 ± 0.23 | 5.69 ± 0.69 / 8.57 ± 0.32 |
| GRU | 6.96 ± 1.09 / 9.55 ± 1.62 | 5.65 ± 0.11 / 8.55 ± 0.23 |
| CNN-LSTM | 6.87 ± 0.95 / 9.76 ± 0.36 | 6.83 ± 0.50 / 9.72 ± 0.33 |

Deep-learning values depend slightly on hardware and TensorFlow version.

## Data use and licence

Code: see `LICENSE`. PM2.5 and AQI data are the property of the Palestinian Environment Quality Authority,
and meteorological data of the Palestinian Meteorological Department; they are shared here for research
reproducibility with permission. Please cite the article when using the data or code.

## How to cite

Odeh, M. Data quality, not model complexity, limits machine learning forecasts of fine particulate matter at
newly deployed monitoring stations. *Scientific Reports* (submitted), 2026.

Dataset and code DOI: .
