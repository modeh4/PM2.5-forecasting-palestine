"""Table 1 (classical models, original vs validated data) and the exclusion sensitivity test.
Also the shared functions (data validation, protocol, metrics, Diebold-Mariano test) used by the other scripts."""
import pandas as pd, numpy as np, json
from scipy import stats
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed' / 'weather_pm_merged_final.xlsx'
RES = ROOT / 'results'; RES.mkdir(exist_ok=True)
ALL=["PM2.5","Temperature","Sunshine","RH","PRESS","Rainfall","Wind","Year","Month","Day","DayOfWeek","Station_enc"]
def qc(d, mode='aqi'):
    d=d.copy(); d['Date']=pd.to_datetime(d.Date)
    m=(d.Station=='NAB00003')
    if mode=='aqi':
        d.loc[m&(d.Date=='2025-02-21'),'PM2.5']=20.9; d.loc[m&(d.Date=='2025-02-22'),'PM2.5']=10.7
    elif mode=='drop':
        d=d[~(m&d.Date.isin(pd.to_datetime(['2025-02-21','2025-02-22'])))]
    return d
def prep(df,F):
    df=df.copy(); df['Date']=pd.to_datetime(df['Date']); df['Station_enc']=LabelEncoder().fit_transform(df.Station)
    tr,va,te=[],[],[]
    for s,g in df.groupby('Station',sort=False):
        g=g.sort_values('Date').reset_index(drop=True); n=len(g); a=int(n*.7); b=int(n*.85)
        tr.append(g.iloc[:a]); va.append(g.iloc[a:b]); te.append(g.iloc[b:])
    tr,va,te=[pd.concat(x) for x in (tr,va,te)]
    xs=MinMaxScaler().fit(tr[F]); ys=MinMaxScaler().fit(tr[['PM2.5']])
    def seq(d):
        X,y,st,dt,last=[],[],[],[],[]
        dd=d.copy(); dd[F]=xs.transform(d[F]); dd['T']=ys.transform(d[['PM2.5']])[:,0]
        for s,g in dd.groupby('Station',sort=False):
            g0=d[d.Station==s].sort_values('Date'); g=g.sort_values('Date'); fv=g[F].to_numpy(np.float32); tv=g['T'].to_numpy(np.float32)
            for i in range(len(g)-7): X.append(fv[i:i+7].ravel()); y.append(tv[i+7]); st.append(s); dt.append(g.Date.iloc[i+7]); last.append(g0['PM2.5'].iloc[i+6])
        return np.array(X),np.array(y),np.array(st),np.array(dt),np.array(last)
    inv=lambda v: ys.inverse_transform(np.asarray(v).reshape(-1,1))[:,0]
    return seq(tr),seq(va),seq(te),inv
def models(seed=42):
    return {'Linear Regression':LinearRegression(),
            'Random Forest':RandomForestRegressor(n_estimators=500,max_depth=8,min_samples_split=8,min_samples_leaf=4,random_state=seed),
            'SVR':SVR(kernel='rbf',C=1,gamma=0.01,epsilon=0.01)}
def met(y,p): e=y-p; return dict(MAE=np.abs(e).mean(),RMSE=np.sqrt((e**2).mean()),R2=1-(e**2).sum()/((y-y.mean())**2).sum())
def dm(y,p1,p2,power):
    d=np.abs(y-p1)**power-np.abs(y-p2)**power; n=len(d); dbar=d.mean(); g0=((d-dbar)**2).mean()
    t=dbar/np.sqrt(g0/n); k=np.sqrt((n+1-2*1+1*0)/n)  # h=1 HLN
    t*=k; p=2*stats.t.sf(abs(t),n-1); return t,p
def evaluate(df,F=ALL,seeds=(42,),names=None):
    (Xtr,ytr,_,_,_),(Xva,yva,_,_,_),(Xte,yte,ste,dte,last),inv=prep(df,F)
    yt=inv(yte); out={'Persistence':{42:last}}
    for s in seeds:
        for nm,m in models(s).items():
            if names and nm not in names: continue
            if nm!='Random Forest' and s!=seeds[0]: continue
            m.fit(Xtr,ytr); p=inv(m.predict(Xte)); out.setdefault(nm,{})[s]=np.clip(p,0,None) if nm=='Random Forest' else p
    return yt,ste,out,(len(ytr),len(yva),len(yt))
if __name__=='__main__':
    raw=pd.read_excel(DATA); R={}
    for mode in ['raw','aqi','drop']:
        d=raw if mode=='raw' else qc(raw,mode)
        yt,ste,out,ns=evaluate(d,seeds=(42,0,1,2,3,4))
        print('=====',mode,ns)
        pers=out['Persistence'][42]
        for nm,ps in out.items():
            m42=met(yt,ps.get(42,list(ps.values())[0]))
            line=f"{nm:18s} seed42 MAE {m42['MAE']:.3f} RMSE {m42['RMSE']:.3f} R2 {m42['R2']:.3f}"
            if len(ps)>1:
                ms=[met(yt,ps[s]) for s in (0,1,2,3,4)]
                line+=f" | seeds0-4 MAE {np.mean([x['MAE'] for x in ms]):.3f}±{np.std([x['MAE'] for x in ms],ddof=1):.3f} RMSE {np.mean([x['RMSE'] for x in ms]):.3f}±{np.std([x['RMSE'] for x in ms],ddof=1):.3f} R2 {np.mean([x['R2'] for x in ms]):.3f}±{np.std([x['R2'] for x in ms],ddof=1):.3f}"
            if nm!='Persistence':
                p=ps.get(42); a=dm(yt,p,pers,1); b=dm(yt,p,pers,2); line+=f" | DM abs t={a[0]:.2f} p={a[1]:.3f} sq t={b[0]:.2f} p={b[1]:.3f}"
            for st in ['NAB00003','JER00005']:
                mm=ste==st; mt=met(yt[mm],ps.get(42,list(ps.values())[0])[mm]); line+=f" | {st[:3]} {mt['MAE']:.2f}/{mt['RMSE']:.2f}"
            print(line)
