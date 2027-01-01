import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import *
s,c,i,b,n=load(); f=features(s,c,i,b,n); last=c.index.max()+pd.Timedelta(days=1); f=f[f.index<=last]
SETS={'momentum only':['mom1','mom5'],'news only':['news','news10'],'Chicago only':['cbot'],'Chicago+mom':['cbot','mom1'],'Chicago+mom+news':['cbot','mom1','news'],'everything':['cbot','mom1','mom5','cbot5','inr','brent','news','news10']}
def wf(cols,h,start,end,min_train=200):
    y=target(s,h).reindex(f.index); X=f[cols]; out=[]
    for m in pd.period_range(start,end,freq='M'):
        te=(f.index.to_period('M')==m)
        cut=f.index[te][0]; pos=f.index.get_loc(cut)
        tr=np.arange(len(f))<pos-h                # drop rows whose outcome wasn't known yet
        ok=tr&X.notna().all(axis=1).values&y.notna().values
        if ok.sum()<min_train: continue
        mdl=make_pipeline(StandardScaler(),Ridge(5.,)).fit(X[ok],y[ok])
        t=te&X.notna().all(axis=1).values&y.notna().values
        out.append(pd.DataFrame({'p':mdl.predict(X[t]),'y':y[t]}))
    return pd.concat(out)
def met(o,th=.003):
    mv=o[o.y!=0]; call=o[abs(o.p)>=th]; cm=call[call.y!=0]
    return dict(n=len(o),mae_gain=100*(1-abs(o.y-o.p).mean()/abs(o.y).mean()),rmse_gain=100*(1-np.sqrt(((o.y-o.p)**2).mean()/(o.y**2).mean())),hit_all=100*(np.sign(mv.p)==np.sign(mv.y)).mean(),calls=100*len(call)/len(o),hit_call=100*(np.sign(cm.p)==np.sign(cm.y)).mean(),wrong=100*((np.sign(call.p)*np.sign(call.y))<0).mean(),flat=100*(call.y==0).mean(),up=100*(mv.y>0).mean())
if __name__=='__main__':
    for h in (1,3,6):
        print(f'\n== {h} trading day(s), tuning years Jan2024-Dec2025'); print(pd.DataFrame({k:met(wf(v,h,'2024-01','2025-12')) for k,v in SETS.items()}).T.round(1).to_string())
    y=np.log(s).diff(); idx=f.index
    print('\ncorrelation of Indore day-t move with Chicago close on: t-1',round(y.reindex(idx).corr(f.cbot),3),' t (placebo, not known yet)',round(y.reindex(idx).corr(np.log(asof(c,idx,-1)).diff()),3))
    print('after the first day: corr of cbot with move t->t+2',round((np.log(s.shift(-2))-np.log(s)).reindex(idx).corr(f.cbot),3),'t->t+5',round((np.log(s.shift(-5))-np.log(s)).reindex(idx).corr(f.cbot),3))
