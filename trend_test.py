"""Do TRENDS in Chicago or Malaysia (not price levels) tell us where Indore goes next? Data to 31 Dec 2025 only.
Everything is a % change or a gap to a moving average, so currency and price level do not matter.
RULES fixed on 1 Jan 2027 before seeing results: trends used are the 3, 5, 10 and 20 day change, the gap between price and its 10 and 20 day
exponential moving average (EMA), and the gap between the 5 and 20 day EMA. Three sets (Chicago trends, Malaysia trends, both) are added to the
current model's inputs, for two horizons (next rate, 5 trading days ahead): six tests. A set passes only if in BOTH 2024 and 2025 it cuts the
error by at least 1 more point than the current model's inputs and is right at least as often, with p < 0.05 after Holm's correction for six tests."""
import numpy as np,pandas as pd
import backtest as B
from palm_test import f,s,p,C,y
from common import asof
from pipeline import dm
def trends(x):
    "x = log price index of one market, one value per trading day there"
    e={k:x.ewm(span=k,adjust=False,min_periods=k).mean() for k in(5,10,20)}
    return pd.DataFrame({**{f'{k}-day change':x-x.shift(k) for k in(1,3,5,10,20)},'above 10-day EMA':x-e[10],'above 20-day EMA':x-e[20],'5 vs 20-day EMA':e[5]-e[20]})
M={'Chicago':C[C.index<='2025-12-31'],'Malaysia':p[p.index<='2025-12-31']}; T={m:trends(x).apply(lambda z:asof(z.dropna(),f.index)) for m,x in M.items()}
if __name__=='__main__':
    L=np.log(s); nxt={1:y,5:(L.shift(-4)-L.shift(1)).reindex(f.index)}; now=f.index
    print('1) DO THEY SHARE THE SAME TREND? Same window for all (Indore up to day t, others up to the morning of day t)')
    for k in(5,10,20,60):
        a=(L-L.shift(k)).reindex(now); r=[]
        for m,x in M.items(): b=(asof(x,now)-asof(x,now).shift(k)); o=a.notna()&b.notna()&(a!=0)&(b!=0); r.append(f'{m}: link {a[o].corr(b[o]):.2f}, same direction {100*(np.sign(a[o])==np.sign(b[o])).mean():.0f}% of days')
        print(f'  {k:2d} days | '+' | '.join(r))
    print('\n2) DOES THE TREND KNOWN THIS MORNING POINT TO THE NEXT INDORE MOVE? (link; by year 2023 / 2024 / 2025)')
    for h in(1,5):
        print(f'  next {h} rate day(s)'); print(pd.DataFrame({m:{k:f'{t[k].corr(nxt[h]):+.2f}  ('+' / '.join(f'{t[k][q].corr(nxt[h][q]):+.2f}' for q in(now.year==v for v in(2023,2024,2025)))+')' for k in t} for m,t in T.items()}).to_string())
    sh={'3-day change':'t3','5-day change':'t5','10-day change':'t10','20-day change':'t20','above 10-day EMA':'e10','above 20-day EMA':'e20','5 vs 20-day EMA':'ex'}; cols={}
    for m,t in T.items():
        cols[m]=[]
        for k,v in sh.items(): f[m+v]=t[k]; cols[m].append(m+v)
    B.f=f; base=['cbot_big','mom1']; S={'+ Chicago trends':base+cols['Chicago'],'+ Malaysia trends':base+cols['Malaysia'],'+ both':base+cols['Chicago']+cols['Malaysia']}; R=[]; out=[]
    for h in(1,5):
        o0=B.wf(base,h,'2024-01','2025-12'); z0=[B.met(o0.loc[q]) for q in('2024','2025')]; out.append((h,'current inputs',z0,None,None))
        for n,c in S.items():
            o=B.wf(c,h,'2024-01','2025-12'); z=[B.met(o.loc[q]) for q in('2024','2025')]; pv=dm(o.y-o.p,(o0.y-o0.p).reindex(o.index),lags=10); ok=all(a['rmse_gain']>=b['rmse_gain']+1 and a['hit_call']>=b['hit_call'] for a,b in zip(z,z0)); out.append((h,n,z,pv,ok)); R.append(pv)
    order=np.argsort(R); adj=np.empty(6); run=0
    for i,j in enumerate(order): run=max(run,R[j]*(6-i)); adj[j]=min(run,1)
    print('\n3) DO TRENDS IMPROVE THE FORECAST?'); i=0
    for h,n,z,pv,ok in out:
        t=' | '.join(f"{q}: error cut {a['rmse_gain']:5.1f}% right {a['hit_call']:3.0f}% calls {a['calls']:3.0f}%" for q,a in zip((2024,2025),z)); v=''
        if pv is not None: v=f'p {adj[i]:.2f} '+('PASS' if ok and adj[i]<.05 else 'FAIL'); i+=1
        print(f'  {h} day {n:18s} {t} {v}')
