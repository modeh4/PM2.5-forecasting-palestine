"""
Supplementary Fig. S1: how long do PM2.5 anomalies persist?

Spearman autocorrelation of daily PM2.5 at lags of 1-7 days, per station, computed only from pairs
of calendar days that both have a measurement (no gap filling). Uses the quality-controlled data
(the two Nablus decimal-shift errors corrected to the AQI-implied values, as in the forecasting experiments).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "weather_pm_merged_final.xlsx"
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
NAMES = {"NAB00003": "Nablus", "JER00005": "Jericho"}
LAGS = range(1, 8)

d = pd.read_excel(DATA); d["Date"] = pd.to_datetime(d["Date"])
fix = {("NAB00003", "2025-02-21"): 20.9, ("NAB00003", "2025-02-22"): 10.7}   # AQI cross-check corrections
for (st, day), val in fix.items():
    d.loc[(d.Station == st) & (d.Date == pd.Timestamp(day)), "PM2.5"] = val

acf, lines = {}, []
for st, g in d.groupby("Station"):
    s = g.set_index("Date")["PM2.5"].sort_index().asfreq("D")   # calendar-day series with gaps
    acf[NAMES[st]] = {}
    for L in LAGS:
        m = s.notna() & s.shift(L).notna()
        rho, p = stats.spearmanr(s[m], s.shift(L)[m])
        acf[NAMES[st]][L] = {"n_pairs": int(m.sum()), "rho": round(float(rho), 3), "p": float(p)}
        lines.append(f"{NAMES[st]:8s} lag {L}: rho = {rho:.2f}  (pairs = {m.sum()}, p = {p:.3g})")

json.dump(acf, open(RES / "figS1_autocorrelation.json", "w"), indent=1)
open(RES / "figS1_autocorrelation.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
f, ax = plt.subplots(figsize=(5.0, 2.8))
for n, c, mk in [("Nablus", "#257de0", "o"), ("Jericho", "#f47230", "^")]:
    ax.plot(list(LAGS), [acf[n][L]["rho"] for L in LAGS], marker=mk, color=c, lw=2, ms=6, label=n)
ax.axhline(0, color="#666", lw=0.8); ax.set_xlabel("Lag (days)"); ax.set_ylabel("Spearman autocorrelation")
ax.set_ylim(-0.1, 0.7); ax.legend()
f.savefig(FIG / "FigS1_autocorrelation.png", dpi=300, bbox_inches="tight", facecolor="white")
