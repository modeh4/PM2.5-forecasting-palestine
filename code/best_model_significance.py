"""Table 3: best configuration vs persistence (station errors, bootstrap skill, Diebold-Mariano tests,
required test-set size); also writes the test-period forecasts used in Figure 5."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parent))
from qc_effect_classical import *
from qc_effect_classical import DATA, RES
import json
d=qc(pd.read_excel(DATA),'aqi'); R={}
sets={'pm':['PM2.5'],'pmmet':['PM2.5','Temperature','Sunshine','RH','PRESS','Rainfall','Wind'],'all':ALL}
for k,F in sets.items():
    yt,ste,out,ns=evaluate(d,F=F,seeds=(0,1,2,3,4),names=['Random Forest','SVR'])
    pers=out['Persistence'][42]; mp=np.mean([out['Random Forest'][s] for s in range(5)],axis=0)
    dl=(yt-mp)**2-(yt-pers)**2; da=np.abs(yt-mp)-np.abs(yt-pers)
    nreq_sq=(1.96*dl.std(ddof=1)/abs(dl.mean()))**2; nreq_abs=(1.96*da.std(ddof=1)/abs(da.mean()))**2
    rng=np.random.default_rng(1); sk=[]
    for b in range(5000):
        i=rng.integers(0,len(yt),len(yt)); sk.append(1-np.sqrt(((yt[i]-mp[i])**2).mean())/np.sqrt(((yt[i]-pers[i])**2).mean()))
    R[k]=dict(rf_mean=met(yt,mp),dm_abs=dm(yt,mp,pers,1),dm_sq=dm(yt,mp,pers,2),nreq_sq=nreq_sq,nreq_abs=nreq_abs,
              skill=1-met(yt,mp)['RMSE']/met(yt,pers)['RMSE'],skill_ci=np.percentile(sk,[2.5,97.5]).tolist(),p_pos=float(np.mean(np.array(sk)>0)),
              runs_better_rmse=int(sum(met(yt,out['Random Forest'][s])['RMSE']<met(yt,pers)['RMSE'] for s in range(5))),
              runs_better_mae=int(sum(met(yt,out['Random Forest'][s])['MAE']<met(yt,pers)['MAE'] for s in range(5))),
              svr=met(yt,out['SVR'][0]),svr_dm_abs=dm(yt,out['SVR'][0],pers,1),svr_dm_sq=dm(yt,out['SVR'][0],pers,2),
              st={st:dict(rf=met(yt[ste==st],mp[ste==st]),pers=met(yt[ste==st],pers[ste==st])) for st in ['NAB00003','JER00005']})
    if k=='pm':
        (_,_,(_,_,_,dte,_),_) = (None,None,prep(d,F)[2],None)
        pd.DataFrame(dict(date=dte,station=ste,obs=yt,pers=pers,rf=mp)).to_csv(RES/'p1_testpred.csv',index=False)
    print(k,json.dumps(R[k],default=float)[:900])
json.dump(R,open(RES/'p1_results.json','w'),default=float,indent=1)
