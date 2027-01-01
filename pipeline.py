"""Fair contest between forecasting models for the next Indore move. Run: python pipeline.py   (add --quick for a smoke test)
Uses data up to 31 Dec 2025 ONLY. 2026 has been seen before, so it cannot be a clean judge; 2027 will be.

RULES, fixed on 1 Jan 2027 before any result was seen
- Same task for all: on the morning of day t, forecast the log change from Indore's last rate to day t's rate.
- Same information for all (see common.py): Indore to t-1, Chicago's close of the night before, INR, Brent.
- Every model is refitted at the start of each quarter of 2024 and 2025 on past days only. Scaling uses past days only.
- Network settings below were chosen in advance and are not tuned on these results. Each network is the average of 5 seeds.
- A challenger replaces the locked model only if ALL hold: error cut at least 1 point better in BOTH 2024 and 2025;
  calls right at least as often in both; Diebold-Mariano p < 0.05 after Holm's correction for the number of challengers.
  It must then also win on new days in 2027."""
import os,sys,json,math,time,warnings; warnings.filterwarnings('ignore')
for k in('OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from common import load,features,target
END='2025-12-31'; WIN=20; SEEDS=5; QUARTERS=pd.period_range('2024Q1','2025Q4',freq='Q')
def data():
    s,c,i,b,n=load(); f=features(s,c,i,b,n); L=np.log; f['cbot_big']=f.cbot.clip(-.03,.03)
    from common import asof
    C,I=asof(c,s.index),asof(i,s.index)
    gap=(L(s)-L(C)-L(I)).shift(1); f['gap']=gap-gap.rolling(60,min_periods=40).mean()   # how far Indore has drifted from Chicago in rupees
    f['mom2']=f.mom1.shift(1); f['cbot_l2']=f.cbot_big.shift(1); f['vol']=f.mom1.rolling(20).std()
    y=target(s,1); k=f.index<=END; return f[k],y[k],s[k]
SEQ=['cbot_big','mom1','inr','brent','gap']
TAB=['cbot_big','cbot_l2','cbot5','mom1','mom2','mom5','inr','brent','gap','vol']

PAPER,LEVEL='CNN-BiGRU-Attention','Paper recipe on price levels'
# The paper's settings: kernels 3/5/7, additive attention, 60-day window, Adam + cosine schedule, patience 20, weight decay 1e-5.
# PAPER = that network, but fed our inputs and asked for the daily move. LEVEL = exactly the paper's recipe: past prices in,
# price level out, scaled to -1..1 on past days. It is shown to learn from, and is not part of the average of networks.
# ---------- networks ----------
def net(kind,nf):
    import torch,torch.nn as nn
    class CNNBiGRUAtt(nn.Module):                     # design of Li et al. (EDAI 2025), doi 10.1145/3789297.3789333
        def __init__(s,cnn=True,att=True):
            super().__init__(); s.cnn=nn.ModuleList(nn.Conv1d(nf,8,k,padding=k//2) for k in(3,5,7)) if cnn else None; s.g=nn.GRU(24 if cnn else nf,16,batch_first=True,bidirectional=True)
            s.a=nn.Sequential(nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1,bias=False)) if att else None; s.o=nn.Sequential(nn.Dropout(.2),nn.Linear(32,1))
        def forward(s,x):
            if s.cnn is not None: x=torch.relu(torch.cat([c(x.transpose(1,2)) for c in s.cnn],1)).transpose(1,2)
            h,_=s.g(x); z=(torch.softmax(s.a(h),1)*h).sum(1) if s.a is not None else h[:,-1]
            return s.o(z)[:,0]
    class LSTM(nn.Module):
        def __init__(s): super().__init__(); s.g=nn.LSTM(nf,16,batch_first=True); s.o=nn.Sequential(nn.Dropout(.2),nn.Linear(16,1))
        def forward(s,x): return s.o(s.g(x)[0][:,-1])[:,0]
    class Linear(nn.Module):                          # Zeng et al. 2023, arXiv 2205.13504: one linear layer over the window
        def __init__(s): super().__init__(); s.o=nn.Linear(nf*WIN,1)
        def forward(s,x): return s.o(x.flatten(1))[:,0]
    class TSMixer(nn.Module):                         # Chen et al. 2023, arXiv 2303.06053
        def __init__(s):
            super().__init__(); s.n1,s.n2=nn.LayerNorm(nf),nn.LayerNorm(nf); s.t=nn.Sequential(nn.Linear(WIN,WIN),nn.ReLU(),nn.Dropout(.2))
            s.f=nn.Sequential(nn.Linear(nf,16),nn.ReLU(),nn.Dropout(.2),nn.Linear(16,nf)); s.o=nn.Linear(nf*WIN,1)
        def forward(s,x):
            x=x+s.t(s.n1(x).transpose(1,2)).transpose(1,2); x=x+s.f(s.n2(x)); return s.o(x.flatten(1))[:,0]
    class Transformer(nn.Module):
        def __init__(s):
            super().__init__(); s.i=nn.Linear(nf,16); s.p=nn.Parameter(torch.zeros(1,WIN,16)); s.e=nn.TransformerEncoder(nn.TransformerEncoderLayer(16,2,32,.2,batch_first=True,norm_first=True),1); s.o=nn.Linear(16,1)
        def forward(s,x): return s.o(s.e(s.i(x)+s.p)[:,-1])[:,0]
    return {PAPER:CNNBiGRUAtt,LEVEL:CNNBiGRUAtt,'BiGRU':lambda:CNNBiGRUAtt(False,False),'LSTM':LSTM,'Linear window':Linear,'TSMixer':TSMixer,'Transformer':Transformer}[kind]()
NETS=[PAPER,'BiGRU','LSTM','Linear window','TSMixer','Transformer']
def fit_net(kind,X,y,Xt,seed,epochs=100):
    import torch; torch.set_num_threads(1); torch.manual_seed(seed); k=int(len(X)*.85)     # last 15% of the past decides when to stop
    X,y,Xt=(torch.tensor(a,dtype=torch.float32) for a in(X,y,Xt)); m=net(kind,X.shape[2]); pp=kind in(PAPER,LEVEL); o=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-5 if pp else 1e-2); sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,epochs) if pp else None; best=9e9; wait=0
    for e in range(epochs):
        m.train()
        for j in torch.randperm(k).split(32): o.zero_grad(); ((m(X[j])-y[j])**2).mean().backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); o.step()
        if sch: sch.step()
        m.eval()
        with torch.no_grad(): v=((m(X[k:])-y[k:])**2).mean().item()
        if v<best-1e-5: best,wait,st=v,0,{a:b.clone() for a,b in m.state_dict().items()}
        else: wait+=1
        if wait>=(20 if pp else 10): break
    m.load_state_dict(st)
    with torch.no_grad(): return m(Xt).numpy()

# ---------- one model, one quarter ----------
CACHE=None
def job(a):
    name,q,quick=a; f,y,s=CACHE; te=f.index.to_period('Q')==q; pos=np.where(te)[0][0]; past=np.arange(len(f))<pos-1    # same gap as backtest.py
    from sklearn.linear_model import Ridge; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
    def tab(cols,mdl):
        ok=past&f[cols].notna().all(axis=1).values&y.notna().values; X=f[cols].ffill().fillna(0); return mdl.fit(X[ok],y[ok]).predict(X[te])
    if name=='Locked model (Ridge)': p=tab(['cbot_big','mom1'],make_pipeline(StandardScaler(),Ridge(5.)))
    elif name=='Error correction': p=tab(['cbot_big','cbot_l2','mom1','mom2','gap'],make_pipeline(StandardScaler(),Ridge(5.)))
    elif name=='Ridge, all inputs': p=tab(TAB,make_pipeline(StandardScaler(),Ridge(5.)))
    elif name=='Boosted trees':
        from sklearn.ensemble import HistGradientBoostingRegressor as H; p=np.mean([tab(TAB,H(max_iter=150,learning_rate=.03,max_leaf_nodes=6,min_samples_leaf=30,l2_regularization=5.,random_state=k)) for k in range(1 if quick else 3)],0)
    elif name=='Random forest':
        from sklearn.ensemble import RandomForestRegressor as H; p=tab(TAB,H(400,min_samples_leaf=15,max_features=.5,random_state=0))
    elif name==LEVEL:
        W_=60; v=s.values; lo,hi=v[:pos-1].min(),v[:pos-1].max(); z=2*(v-lo)/(hi-lo)-1; k=np.arange(len(v)); tr=k[(k>=W_)&past]; W=lambda ix:np.stack([z[j-W_:j] for j in ix])[:,:,None]
        out=np.mean([fit_net(LEVEL,W(tr),z[tr],W(k[te]),j,3 if quick else 100) for j in range(1 if quick else SEEDS)],0); p=np.log(np.maximum((out+1)/2*(hi-lo)+lo,1))-np.log(v[k[te]-1])
    else:
        WIN=60 if name==PAPER else globals()['WIN']
        ok=past&f[SEQ].notna().all(axis=1).values&y.notna().values; mu,sd=f[SEQ][ok].mean(),f[SEQ][ok].std(); ys=y[ok].std()
        Z=((f[SEQ]-mu)/sd).clip(-5,5).ffill().fillna(0).values; W=np.stack([Z[max(0,k-WIN+1):k+1] if k>=WIN-1 else np.zeros((WIN,len(SEQ))) for k in range(len(Z))])
        ok&=np.arange(len(f))>=WIN+40; p=np.mean([fit_net(name,W[ok],y[ok].values/ys,W[te],k,3 if quick else 100) for k in range(1 if quick else SEEDS)],0)*ys
    return name,pd.Series(p,f.index[te])
def chronos(f,y,quick):
    "Chronos-2 (Amazon), ready-trained, no fitting. Fed daily moves; with and without the known Chicago move of the night before."
    import torch; from chronos import Chronos2Pipeline; torch.set_num_threads(2)
    P=Chronos2Pipeline.from_pretrained(os.environ.get('CHRONOS','amazon/chronos-2'),device_map='cuda' if torch.cuda.is_available() else 'cpu'); idx=np.where(f.index>='2024')[0][:8 if quick else None]; out={}
    yy=y.fillna(0).values.astype('float32'); c=f.cbot_big.fillna(0).values.astype('float32')
    for nm,cov in(('Chronos-2, prices only',0),('Chronos-2 + Chicago',1)):
        I=[{'target':yy[max(0,k-256):k],**({'past_covariates':{'c':c[max(0,k-256):k]},'future_covariates':{'c':c[k:k+1]}} if cov else {})} for k in idx]
        qs,mean=P.predict_quantiles(I,prediction_length=1,quantile_levels=[.1,.5,.9]); out[nm]=pd.Series([float(m.reshape(-1)[0]) for m in mean],f.index[idx])
    return out
# ---------- scoring ----------
def dm(e1,e0,lags=5):
    "Diebold-Mariano: is squared error e1 smaller than e0? one-sided p"
    from scipy.stats import norm
    d=(e1**2-e0**2).values; n=len(d); u=d-d.mean(); v=u@u/n+2*sum((1-k/(lags+1))*(u[k:]@u[:-k])/n for k in range(1,lags+1)); return float(norm.cdf(d.mean()/math.sqrt(v/n))) if v>0 else 1.
def table(P,y,base='Locked model (Ridge)'):
    R=[]
    for nm in P:
        r={'model':nm}
        for yr in('2024','2025'):
            p,t=P[nm][yr],y[yr]; call=p.abs()>=.003; mv=call&(t!=0); r[f'error_cut_{yr}']=100*(1-math.sqrt(((t-p)**2).mean()/(t**2).mean())); r[f'calls_{yr}']=int(call.sum()); r[f'right_{yr}']=100*(np.sign(p[mv])==np.sign(t[mv])).mean() if mv.any() else np.nan
            top=(p.abs().rank(ascending=False)<=.4*len(p))&(t!=0); r[f'top40_right_{yr}']=100*(np.sign(p[top])==np.sign(t[top])).mean() if p.abs().max()>0 else np.nan
        r['p_better']=dm(y-P[nm],y-P[base]) if nm!=base else np.nan; R.append(r)
    R=pd.DataFrame(R).set_index('model'); ch=R.index.difference([base,'No change','Same as yesterday'],sort=False); o=R.p_better[ch].sort_values(); h=(o*np.arange(len(o),0,-1)).cummax().clip(upper=1); R['p_holm']=h; b=R.loc[base]
    R['verdict']=['' if k not in ch else 'PASS' if all(r[f'error_cut_{q}']>=b[f'error_cut_{q}']+1 and r[f'right_{q}']>=b[f'right_{q}'] for q in('2024','2025')) and r.p_holm<.05 else 'fail' for k,r in R.iterrows()]; return R
if __name__=='__main__':
    quick='--quick' in sys.argv; t0=time.time(); f,y,s=CACHE=data(); D=f.index[f.index>='2024']; y=y[D]; names=['Locked model (Ridge)','Error correction','Ridge, all inputs','Boosted trees','Random forest']+NETS+[LEVEL]
    P={'No change':pd.Series(0.,D),'Same as yesterday':f.mom1[D]}; parts={}
    with ProcessPoolExecutor(os.cpu_count(),mp_context=__import__('multiprocessing').get_context('fork')) as ex:
        for nm,p in ex.map(job,[(n,q,quick) for q in QUARTERS for n in names]): parts.setdefault(nm,[]).append(p)
    P.update({n:pd.concat(parts[n]).sort_index() for n in names}); print('fitted',round(time.time()-t0),'s',flush=True)
    try: P.update({k:v.reindex(D).fillna(0) for k,v in chronos(f,pd.Series(target(s,1),f.index),quick).items()})
    except Exception as e: print('Chronos-2 skipped:',type(e).__name__,str(e)[:200])
    P['Average: locked + networks']=(P['Locked model (Ridge)']+sum(P[n] for n in NETS)/len(NETS))/2
    R=table(P,y); print(R.round(2).to_string()); print('seconds',round(time.time()-t0))
    if not quick: R.round(3).to_csv('pipeline_results.csv'); pd.DataFrame({**P,'actual':y}).to_csv('pipeline_forecasts.csv')
