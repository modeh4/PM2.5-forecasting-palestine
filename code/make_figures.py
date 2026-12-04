"""Figures 2-5 of the paper (Figure 1 is the editable workflow in figures/Fig1_workflow_editable.pptx;
Supplementary Fig. S1 is produced by predictability.py). Run after the other scripts."""
import pandas as pd, numpy as np, json, matplotlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
DATA = ROOT / 'data' / 'processed' / 'weather_pm_merged_final.xlsx'
RES = ROOT / 'results'; RES.mkdir(exist_ok=True)
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#666','axes.labelcolor':'#191919','xtick.color':'#444','ytick.color':'#444','axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'axes.axisbelow':True,'legend.frameon':False,'savefig.dpi':300})
CN,CJ,CG,CV='#257de0','#f47230','#00b894','#6a4ce2'; TXT='#191919'; MUT='#666666'
col={'Nablus':CN,'Jericho':CJ}; mk={'Nablus':'o','Jericho':'^'}
raw=pd.read_excel(DATA); raw['Date']=pd.to_datetime(raw.Date)
R1=json.load(open(RES/'p1_results.json'))
FIG = ROOT / 'figures'
NAMES = {'p1_f2_qc': 'Fig2_AQI_crosscheck', 'p1_f3_qc_effect': 'Fig3_effect_of_QC', 'p1_f4_ablation': 'Fig4_input_ablation',
         'p1_f6_testpred': 'Fig5_test_forecasts'}
def save(f,n):
    out = FIG; out.mkdir(exist_ok=True)
    f.savefig(out/f'{NAMES.get(n, n)}.png',dpi=300,bbox_inches='tight',facecolor='white'); plt.close(f)
# ---------------- Paper 1 ----------------
# P1-F1 workflow
f,ax=plt.subplots(figsize=(9.0,2.4)); ax.axis('off'); ax.set_xlim(0,10); ax.set_ylim(0,3)
steps=[('Data','PM2.5 (EQA) +\nmeteorology (PMD)\n2 stations, 366 days'),('Quality control','AQI cross-check\n(US EPA 2024)\n2 values corrected'),('Protocol','Station-wise\n70/15/15 split,\ntrain-only scaling'),('Models','Persistence, LR, RF,\nSVR, XGBoost,\nLSTM, GRU, CNN-LSTM'),('Evaluation','5 seeds, per station,\nDiebold–Mariano,\ninput ablation')]
for i,(h,t) in enumerate(steps):
    x=0.1+i*2.0; ax.add_patch(FancyBboxPatch((x,0.35),1.75,2.3,boxstyle='round,pad=0.02,rounding_size=0.12',fc='#f3f7fd' if i!=1 else '#fff3ec',ec=CN if i!=1 else CJ,lw=1.2))
    ax.text(x+0.875,2.25,h,ha='center',va='center',fontsize=9.5,fontweight='bold',color=TXT); ax.text(x+0.875,1.25,t,ha='center',va='center',fontsize=7.4,color=TXT,linespacing=1.35)
    if i<4: ax.annotate('',xy=(x+2.0,1.5),xytext=(x+1.8,1.5),arrowprops=dict(arrowstyle='-|>',color=MUT,lw=1.2))
plt.close(f)  # Figure 1 now comes from the editable PowerPoint (wf2)
# P1-F2 QC
new=[(0,9,0,50),(9.1,35.4,51,100),(35.5,55.4,101,150),(55.5,125.4,151,200),(125.5,225.4,201,300),(225.5,325.4,301,500)]
def inv(a):
    for lo,hi,il,ih in new:
        if a<=ih: return lo+(a-il)*(hi-lo)/(ih-il)
    return np.nan
r=raw.copy(); r['imp']=r.AQI.apply(inv); r['Name']=r.Station.map({'NAB00003':'Nablus','JER00005':'Jericho'})
f,ax=plt.subplots(figsize=(4.6,4.2))
ok=r.imp.notna()
for n in ['Nablus','Jericho']:
    m=ok&(r.Name==n); ax.scatter(r.imp[m],r['PM2.5'][m],s=14,marker=mk[n],color=col[n],alpha=.75,lw=0,label=n)
ax.plot([3,300],[3,300],color=MUT,lw=1,ls='--'); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(3,400); ax.set_ylim(3,300)
for _,row in r[(r.Name=='Nablus')&r.Date.isin(pd.to_datetime(['2025-02-21','2025-02-22']))].iterrows():
    ax.scatter(row.imp,row['PM2.5'],s=70,facecolors='none',edgecolors='#c00000',lw=1.4)
    ax.annotate(f"Nablus {row.Date:%d %b %Y}\nrecorded {row['PM2.5']:.0f}, AQI-implied {row.imp:.1f}",(row.imp,row['PM2.5']),xytext=(30,-6 if row['PM2.5']>150 else -26),textcoords='offset points',fontsize=7,color=TXT,arrowprops=dict(arrowstyle='-',color=MUT,lw=.7))
j=r[(r.Name=='Jericho')&(r.Date=='2025-04-11')].iloc[0]
ax.scatter(j.imp,j['PM2.5'],s=70,facecolors='none',edgecolors=MUT,lw=1.2); ax.annotate('Jericho 11 Apr 2025\nAQI typo (469); PM2.5 kept',(j.imp,j['PM2.5']),xytext=(-120,8),textcoords='offset points',fontsize=7,color=TXT,arrowprops=dict(arrowstyle='-',color=MUT,lw=.7))
ax.set_xlabel('PM$_{2.5}$ implied by the reported AQI (µg m$^{-3}$)'); ax.set_ylabel('Recorded PM$_{2.5}$ (µg m$^{-3}$)'); ax.legend(loc='upper left')
save(f,'p1_f2_qc')
# P1-F3 raw vs QC dumbbell (classical)
rawv={'Linear Regression':(9.40,13.09),'Random Forest':(6.98,9.63),'SVR':(7.87,9.45),'XGBoost':(7.28,10.51),'LSTM':(5.81,8.84),'GRU':(6.96,9.55),'CNN-LSTM':(6.87,9.76)}
qcv={'Linear Regression':(6.48,9.20),'Random Forest':(6.07,8.51),'SVR':(6.13,8.77),'XGBoost':(6.70,9.33),'LSTM':(5.69,8.57),'GRU':(5.65,8.55),'CNN-LSTM':(6.83,9.72)}
f,axs=plt.subplots(1,2,figsize=(7.2,3.4),sharey=True)
names=list(rawv)[::-1]
for k,(ax,lab) in enumerate(zip(axs,['MAE (µg m$^{-3}$)','RMSE (µg m$^{-3}$)'])):
    ax.axvline([6.40,9.23][k],color=MUT,ls='--',lw=1); ax.text([6.40,9.23][k],len(names)-0.45,'persistence',fontsize=7,color=MUT,ha='center')
    for i,nm in enumerate(names):
        a=rawv[nm][k]; ax.scatter(a,i,s=36,color='#b3b3b3',zorder=3,label='Original data' if i==1 else None)
        if nm in qcv:
            b=qcv[nm][k]; ax.plot([a,b],[i,i],color='#cccccc',lw=2,zorder=2); ax.scatter(b,i,s=36,color=CN,zorder=3,label='After QC' if i==1 else None)
        else: ax.text(a+0.15,i,'rerun pending',fontsize=7,color=MUT,va='center')
    ax.set_xlabel(lab); ax.grid(axis='y',visible=False)
axs[0].set_yticks(range(len(names))); axs[0].set_yticklabels(names); f.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,fontsize=7.5,bbox_to_anchor=(0.55,1.13))
save(f,'p1_f3_qc_effect')
# P1-F4 ablation
labs=['PM$_{2.5}$ only','PM$_{2.5}$ +\nmeteorology','PM$_{2.5}$ +\ncalendar/station','All 12 inputs','Meteorology +\ncalendar (no PM$_{2.5}$)']
vals=[(5.790,0.020,7.936,0.019),(5.896,0.025,7.931,0.041),(6.004,0.030,8.582,0.068),(6.072,0.013,8.513,0.062),(8.084,0.036,10.158,0.039)]
f,axs=plt.subplots(1,2,figsize=(7.2,2.8),sharey=True)
for k,ax in enumerate(axs):
    v=[x[2*k] for x in vals]; e=[x[2*k+1] for x in vals]; y=np.arange(len(v))[::-1]
    ax.barh(y,v,xerr=e,height=0.55,color=[CN,CN,CN,CN,'#b3b3b3'],error_kw=dict(lw=.8,capsize=2,ecolor=MUT))
    p=[6.40,9.23][k]; ax.axvline(p,color=TXT,ls='--',lw=1); ax.text(p,4.55,' persistence',fontsize=7,color=TXT,va='bottom')
    for yy,vv in zip(y,v): ax.text(vv-0.15,yy,f'{vv:.2f}',va='center',ha='right',fontsize=7.5,color='white',fontweight='bold')
    ax.set_xlim([4,10.6][k],[8.8,11.3][k]) if False else ax.set_xlim(0,[9.4,11.6][k]); ax.set_xlabel(['MAE','RMSE'][k]+' (µg m$^{-3}$)'); ax.grid(axis='y',visible=False)
axs[0].set_yticks(np.arange(5)[::-1]); axs[0].set_yticklabels(labs,fontsize=8)
save(f,'p1_f4_ablation')
# P1-F5 ACF (Supplementary Fig. S1): produced by code/predictability.py
# P1-F6 test period
tp=pd.read_csv(RES/'p1_testpred.csv',parse_dates=['date'])
f,axs=plt.subplots(2,1,figsize=(7.2,4.2),sharex=True)
for ax,(st,n) in zip(axs,[('NAB00003','Nablus'),('JER00005','Jericho')]):
    g=tp[tp.station==st]
    ax.plot(g.date,g.obs,color=TXT,lw=1.6,marker='o',ms=3,label='Observed'); ax.plot(g.date,g.pers,color='#b3b3b3',lw=1.6,ls='--',label='Persistence'); ax.plot(g.date,g.rf,color=col[n],lw=2,label='Random Forest (PM$_{2.5}$ lags, mean of 5 seeds)')
    ax.set_ylabel('PM$_{2.5}$ (µg m$^{-3}$)'); ax.text(0.01,0.92,n,transform=ax.transAxes,fontweight='bold',fontsize=9)
axs[0].legend(ncol=3,fontsize=7.5,loc='upper right',bbox_to_anchor=(1,1.25)); f.autofmt_xdate()
save(f,'p1_f6_testpred')
print('Figures written to', FIG)
