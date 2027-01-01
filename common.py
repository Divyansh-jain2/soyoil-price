import pandas as pd,numpy as np
from sentiment import score
def load():
    s=pd.Series({pd.Timestamp('20'+a):float(b) for a,b in (x.split(',') for x in open('data/indore_raw.txt').read().split())}).sort_index()
    c=pd.read_csv('data/cbot_soyoil.csv',parse_dates=['Data']).set_index('Data').Fechamento
    i=pd.read_csv('data/inr.csv',header=None,parse_dates=[0]).set_index(0)[2].dropna()
    b=pd.read_csv('data/brent.csv',parse_dates=['Date']).set_index('Date').Price.dropna()
    n=pd.DataFrame([l.strip().split('|',1) for l in open('data/news.csv')],columns=['d','h']); n['d']=pd.to_datetime('20'+n.d); n['s']=[score(x)[0] for x in n.h]
    return s,c,i,b,n
def asof(x,idx,lag=0):
    "last value dated strictly BEFORE each day in idx"
    x=x.sort_index(); k=x.index.searchsorted(idx,side='left')-1-lag
    return pd.Series(np.where((k>=0)&(k<len(x)),x.values[np.clip(k,0,len(x)-1)],np.nan),idx)
def features(s,c,i,b,n):
    """Row t = forecast made on the MORNING of t. Uses Indore rates to t-1, Chicago close to t-1, news dated before t."""
    idx=s.index; L=np.log; prev=pd.Series(idx,idx).shift(1)
    C=asof(c,idx); I=asof(i,idx); B=asof(b,idx,1)   # Brent is published late: extra day's lag
    f=pd.DataFrame(index=idx)
    f['cbot']=L(C).diff(); f['mom1']=L(s).diff().shift(1)
    f['mom5']=L(s).shift(1)-L(s).shift(6); f['cbot5']=L(C)-L(C).shift(5)
    f['inr']=L(I).diff(); f['brent']=L(B).diff()
    nn=[]
    for t,p in zip(idx,prev):
        p=p if pd.notna(p) else t-pd.Timedelta(days=1)
        nn.append(n.s[(n.d>=p)&(n.d<t)].sum())      # headlines since the last rate
    f['news']=np.clip(nn,-3,3)
    f['news10']=[ (n.s*np.exp(-((t-n.d).dt.days)/5))[(n.d<t)&(n.d>=t-pd.Timedelta(days=21))].sum() for t in idx]
    return f
def target(s,h): return np.log(s.shift(-(h-1)))-np.log(s.shift(1))  # rate h trading days ahead vs yesterday's rate
