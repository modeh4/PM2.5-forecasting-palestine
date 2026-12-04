"""Table 2 (input ablation) and permutation importance."""
import pandas as pd, numpy as np, sys
from pathlib import Path
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed' / 'weather_pm_merged_final.xlsx'
RES = ROOT / 'results'; RES.mkdir(exist_ok=True)
sys.path.insert(0,str(Path(__file__).resolve().parent))
from qc_effect_classical import *
from qc_effect_classical import DATA, RES
raw=pd.read_excel(DATA); d=qc(raw,'aqi')
sets={'PM2.5 only':["PM2.5"],
      'PM2.5 + calendar/station':["PM2.5","Year","Month","Day","DayOfWeek","Station_enc"],
      'PM2.5 + meteorology':["PM2.5","Temperature","Sunshine","RH","PRESS","Rainfall","Wind"],
      'All 12 inputs':ALL,
      'Meteorology + calendar (no PM2.5)':["Temperature","Sunshine","RH","PRESS","Rainfall","Wind","Year","Month","Day","DayOfWeek","Station_enc"]}
rows=[]
for k,F in sets.items():
    yt,ste,out,ns=evaluate(d,F=F,seeds=(0,1,2,3,4),names=['Random Forest','SVR'])
    rf=[met(yt,out['Random Forest'][s]) for s in (0,1,2,3,4)]; sv=met(yt,out['SVR'][0])
    rows.append([k,len(F)*7,np.mean([x['MAE'] for x in rf]),np.std([x['MAE'] for x in rf],ddof=1),np.mean([x['RMSE'] for x in rf]),np.std([x['RMSE'] for x in rf],ddof=1),np.mean([x['R2'] for x in rf]),sv['MAE'],sv['RMSE'],sv['R2']])
print(pd.DataFrame(rows,columns=['set','nfeat','RF_MAE','sd','RF_RMSE','sd2','RF_R2','SVR_MAE','SVR_RMSE','SVR_R2']).round(3).to_string())
# permutation importance RF seed 42 all inputs, by variable across 7 days
(Xtr,ytr,_,_,_),_,(Xte,yte,ste,dte,last),inv=prep(d,ALL)
yt=inv(yte); rng=np.random.default_rng(0)
m=RandomForestRegressor(n_estimators=500,max_depth=8,min_samples_split=8,min_samples_leaf=4,random_state=42).fit(Xtr,ytr)
base=np.abs(yt-inv(m.predict(Xte))).mean()
imp={}
for j,f in enumerate(ALL):
    cols=[k*12+j for k in range(7)]; inc=[]
    for r in range(30):
        Xp=Xte.copy(); perm=rng.permutation(len(Xp)); Xp[:,cols]=Xp[perm][:,cols]; inc.append(np.abs(yt-inv(m.predict(Xp))).mean()-base)
    imp[f]=(np.mean(inc),np.std(inc))
fi=m.feature_importances_.reshape(7,12)
print('base',round(base,3))
for f in ALL: j=ALL.index(f); print(f'{f:12s} perm {imp[f][0]:+.3f}±{imp[f][1]:.3f}  impurity {100*fi[:,j].sum():.1f}%')
print('by day', (100*fi.sum(1)).round(1))
