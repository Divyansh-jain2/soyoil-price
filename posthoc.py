"""After-the-fact check, NOT part of the contest rules: the paper's network with a 20-day window instead of 60.
Found after seeing the contest results, so it cannot win the contest; it can only earn a trial on new days in 2027."""
import numpy as np,pandas as pd
import pipeline as P
from concurrent.futures import ProcessPoolExecutor
f,y,s=P.data(); WIN=20
def run(a):
    q,seed=a; te=f.index.to_period('Q')==q; pos=np.where(te)[0][0]; ok=(np.arange(len(f))<pos-1)&f[P.SEQ].notna().all(axis=1).values&y.notna().values
    Z=((f[P.SEQ]-f[P.SEQ][ok].mean())/f[P.SEQ][ok].std()).clip(-5,5).ffill().fillna(0).values
    W=np.stack([Z[k-WIN+1:k+1] if k>=WIN-1 else np.zeros((WIN,len(P.SEQ))) for k in range(len(Z))]); ok&=np.arange(len(f))>=WIN+40; sd=y[ok].std()
    return pd.Series(P.fit_net(P.PAPER,W[ok],y[ok].values/sd,W[te],seed)*sd,f.index[te])
if __name__=='__main__':
    J=[(q,k) for q in P.QUARTERS for k in range(P.SEEDS)]
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(run,J))
    p=pd.concat(R).groupby(level=0).mean(); d=pd.read_csv('pipeline_forecasts.csv',index_col=0,parse_dates=[0]); L='Locked model (Ridge)'
    M={L:d[L],'Paper network, 20-day window':p,'Average of the two':(p+d[L])/2}; print(P.table(M,d.actual).drop(columns=['p_holm','verdict']).round(2).T.to_string())
    print('by quarter, error cut %:'); g=lambda x:x.groupby(x.index.to_period('Q')).apply(lambda e:100*(1-np.sqrt((e**2).mean()/(d.actual[e.index]**2).mean())))
    print(pd.DataFrame({k:g(d.actual-v) for k,v in M.items()}).round(1).to_string())
