"""
Table 1 (XGBoost, LSTM, GRU and CNN-LSTM on the original and validated data, seeds 0-4).

What it does
  1. Loads weather_pm_merged_final.xlsx and corrects the two Nablus decimal-shift errors
     (21 Feb 2025: 205 -> 20.9; 22 Feb 2025: 106 -> 10.7 ug/m3, the values implied by the reported AQI).
  2. Rebuilds the exact protocol of the paper: station-wise chronological 70/15/15 split,
     Min-Max scaling fitted on training data, 7-record windows of 12 variables (241/41/42 samples).
  3. Trains XGBoost and the three deep networks with seeds 0-4 and prints mean +- SD of MAE, RMSE, R2,
     runs better than persistence, and Diebold-Mariano p-values (mean prediction of the 5 seeds).

Needs: pandas, numpy, scipy, scikit-learn, xgboost, tensorflow (2.x)
"""
import os, sys, random
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor

try:
    _ROOT = Path(__file__).resolve().parents[1]
except NameError:              # pasted into a Jupyter cell: run from the repository root or set PATH below
    _ROOT = Path.cwd()
DEFAULT = _ROOT / "data" / "processed" / "weather_pm_merged_final.xlsx"
# In Jupyter, sys.argv contains "-f ...": use the default path unless a real .xlsx path is given
PATH = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".xlsx") else str(DEFAULT)
F = ["PM2.5", "Temperature", "Sunshine", "RH", "PRESS", "Rainfall", "Wind",
     "Year", "Month", "Day", "DayOfWeek", "Station_enc"]
SEEDS = [0, 1, 2, 3, 4]

# ---------------- data and quality control ----------------
df = pd.read_excel(PATH)
df.columns = df.columns.astype(str).str.strip()
df["Date"] = pd.to_datetime(df["Date"])
fix = {("NAB00003", "2025-02-21"): 20.9, ("NAB00003", "2025-02-22"): 10.7}
for (st, day), val in fix.items():
    m = (df.Station == st) & (df.Date == pd.Timestamp(day))
    print(f"QC: {st} {day}: {df.loc[m, 'PM2.5'].tolist()} -> {val}")
    df.loc[m, "PM2.5"] = val
df["Year"], df["Month"], df["Day"], df["DayOfWeek"] = df.Date.dt.year, df.Date.dt.month, df.Date.dt.day, df.Date.dt.dayofweek
df["Station_enc"] = LabelEncoder().fit_transform(df.Station)

tr, va, te = [], [], []
for s, g in df.groupby("Station", sort=False):
    g = g.sort_values("Date").reset_index(drop=True); n = len(g)
    a, b = int(n * 0.70), int(n * 0.85)
    tr.append(g.iloc[:a]); va.append(g.iloc[a:b]); te.append(g.iloc[b:])
tr, va, te = [pd.concat(x) for x in (tr, va, te)]
xs = MinMaxScaler().fit(tr[F]); ys = MinMaxScaler().fit(tr[["PM2.5"]])

def seq(d):
    X, y, st, last = [], [], [], []
    dd = d.copy(); dd[F] = xs.transform(d[F]); dd["T"] = ys.transform(d[["PM2.5"]])[:, 0]
    for s, g in dd.groupby("Station", sort=False):
        g = g.sort_values("Date"); raw = d[d.Station == s].sort_values("Date")["PM2.5"].to_numpy()
        fv = g[F].to_numpy(np.float32); tv = g["T"].to_numpy(np.float32)
        for i in range(len(g) - 7):
            X.append(fv[i:i + 7]); y.append(tv[i + 7]); st.append(s); last.append(raw[i + 6])
    return np.array(X), np.array(y), np.array(st), np.array(last)

Xtr, ytr, _, _ = seq(tr); Xva, yva, _, _ = seq(va); Xte, yte, ste, pers = seq(te)
inv = lambda v: ys.inverse_transform(np.asarray(v).reshape(-1, 1))[:, 0]
yt = inv(yte)
print("samples:", len(ytr), len(yva), len(yt))

def met(y, p):
    e = y - p
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())

def dm(y, p_model, p_ref, power):
    d = np.abs(y - p_model) ** power - np.abs(y - p_ref) ** power; n = len(d)
    t = d.mean() / np.sqrt(((d - d.mean()) ** 2).mean() / n) * np.sqrt((n - 1) / n)  # HLN, h = 1
    return 2 * stats.t.sf(abs(t), n - 1)

def report(name, preds):
    ms = [met(yt, p) for p in preds]; pm = np.mean(preds, axis=0); P = met(yt, pers)
    f = lambda k: f"{np.mean([m[k] for m in ms]):.2f} ± {np.std([m[k] for m in ms], ddof=1):.2f}"
    better = (sum(m["MAE"] < P["MAE"] for m in ms), sum(m["RMSE"] < P["RMSE"] for m in ms))
    print(f"{name:10s} MAE {f('MAE')} | RMSE {f('RMSE')} | R2 {f('R2')} | better MAE/RMSE {better[0]}/{better[1]} of 5"
          f" | DM p abs {dm(yt, pm, pers, 1):.2f} sq {dm(yt, pm, pers, 2):.2f}")
    for s in ["NAB00003", "JER00005"]:
        k = ste == s; q = met(yt[k], pm[k]); print(f"           {s}: MAE {q['MAE']:.2f} RMSE {q['RMSE']:.2f}")

P = met(yt, pers); print(f"Persistence MAE {P['MAE']:.4f} RMSE {P['RMSE']:.4f} R2 {P['R2']:.4f}")
Xtr2, Xva2, Xte2 = Xtr.reshape(len(Xtr), -1), Xva.reshape(len(Xva), -1), Xte.reshape(len(Xte), -1)

rf = [np.clip(inv(RandomForestRegressor(n_estimators=500, max_depth=8, min_samples_split=8, min_samples_leaf=4,
                                         random_state=s).fit(Xtr2, ytr).predict(Xte2)), 0, None) for s in SEEDS]
report("RF (check)", rf)

from xgboost import XGBRegressor
xgb = []
for s in SEEDS:
    m = XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=4, subsample=0.8,
                     colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, objective="reg:squarederror", random_state=s)
    m.fit(Xtr2, ytr, eval_set=[(Xva2, yva)], verbose=False); xgb.append(inv(m.predict(Xte2)))
report("XGBoost", xgb)

import tensorflow as tf
from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import LSTM, GRU, Dense, Conv1D, MaxPooling1D
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

def build(kind):
    layers = [Input(shape=(7, len(F)))]
    if kind == "CNN-LSTM":
        layers += [Conv1D(16, 2, activation="relu"), MaxPooling1D(2), LSTM(16)]
    else:
        layers += [LSTM(16) if kind == "LSTM" else GRU(16)]
    m = Sequential(layers + [Dense(1)])
    m.compile(optimizer=Adam(learning_rate=0.0005), loss="mae")
    return m

for kind in ["LSTM", "GRU", "CNN-LSTM"]:
    preds = []
    for s in SEEDS:
        os.environ["PYTHONHASHSEED"] = str(s); random.seed(s); np.random.seed(s); tf.random.set_seed(s)
        try: tf.config.experimental.enable_op_determinism()
        except Exception: pass
        m = build(kind)
        m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=300, batch_size=8, shuffle=False, verbose=0,
              callbacks=[EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True)])
        preds.append(inv(m.predict(Xte, verbose=0)))
    report(kind, preds)
print("\nThese rows correspond to the 'validated' columns of Table 1.")
