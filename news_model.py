"""Direction of the Indore refined soy oil rate from NEWS, with a confidence. No Chicago price is used.
Test:  python news_model.py --test

RULES, fixed on 1 Jan 2027 before any price result was seen
- News used on the morning of day t: headlines dated from the last Indore rate day up to t-1, as read by news_reader.py.
- Three models: 'news only', 'Indore's own moves only', 'news + Indore's own moves'. Logistic regression, refitted every month
  on past days only. Two horizons: the next rate, and the rate 5 trading days ahead. Nothing else is tried.
- A call is made when the confidence is 60% or more. Days without a price change are left out of 'right %' but reported.
- News passes for a horizon only if, in BOTH 2024 and 2025, 'news + Indore' has a lower log loss than 'Indore only',
  at least 30 calls were made, and at least 60% of the calls that moved were right.
- Uses data to 31 Dec 2025 only. 2026 was seen before with other models; 2027 is the real judge."""
import sys,json,os,numpy as np,pandas as pd
from news_reader import EVENTS
HERE=os.path.dirname(os.path.abspath(__file__)); CALL=.60; HALF=5
GROUP={'market':'AB','duty':'CD','supply':'EFGHIJ','demand':'KLM'}     # events that belong together
NEWS=['n_market','n_duty','n_supply','n_demand','n_recent']; OWN=['mom1','mom5']
MODELS={'Indore only':OWN,'news only':NEWS,'news + Indore':NEWS+OWN}
def rates():
    from predict import saved_rates; r=saved_rates(); s=pd.Series(r).sort_index(); s.index=pd.to_datetime(s.index); return s
def readings(): return pd.read_csv(os.path.join(HERE,'data','news_read.csv'),parse_dates=['date'])
def features(days,s,n):
    """one row per forecast day in `days`; only Indore rates and headlines dated before that day are used.
    Each group = total score / (1 + number of headlines) ^ 0.5, so ten agreeing stories count more than one, but not ten times more."""
    L=np.log(s); out=[]
    for t in days:
        past=L[L.index<t]; p=past.index[-1]; w=n[(n.date>=p)&(n.date<t)&(n.event!='N')]; r={}
        for k,ev in GROUP.items(): z=w.score[w.event.isin(list(ev))]; r['n_'+k]=z.sum()/np.sqrt(1+len(z))
        b=n[(n.date<t)&(n.date>=t-pd.Timedelta(days=20))&(n.event!='N')]; d=.5**((t-b.date).dt.days/HALF); r['n_recent']=(b.score*d).sum()/np.sqrt(1+d.sum())
        r['mom1']=past.iloc[-1]-past.iloc[-2]; r['mom5']=past.iloc[-1]-past.iloc[-6]; r['stories']=len(w); out.append(r)
    return pd.DataFrame(out,index=days)
def fit(X,y):
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
    return make_pipeline(StandardScaler(),LogisticRegression(C=.1)).fit(X,y)
def walk(F,move,cols,h,start,end):
    "probability of UP for each day, learning each month from days whose result was already known"
    out=[]; ix=F.index
    for m in pd.period_range(start,end,freq='M'):
        te=np.where(ix.to_period('M')==m)[0]
        if not len(te): continue
        tr=np.arange(len(ix))<te[0]-h; tr&=move.notna().values&(move!=0).values
        out.append(pd.Series(fit(F[cols][tr],move[tr]>0).predict_proba(F[cols].iloc[te])[:,1],ix[te]))
    return pd.concat(out)
def score(p,mv):
    k=mv.notna(); p,mv=p[k],mv[k]; c=(p-.5).abs()>=CALL-.5; m=mv!=0; up=(mv[m]>0).astype(float); q=p[m].clip(.01,.99)
    r=dict(log_loss=-(up*np.log(q)+(1-up)*np.log(1-q)).mean(),right_all=100*((q>.5)==(up>0)).mean(),calls=int(c.sum()),call_days=100*c.mean(),no_change=100*(mv[c]==0).mean() if c.any() else np.nan)
    z=c&m; r['right_calls']=100*((p[z]>.5)==(mv[z]>0)).mean() if z.any() else np.nan; r['always_up']=100*up.mean(); return r
def test():
    END=pd.Timestamp('2025-12-31'); s=rates(); s=s[s.index<=END]; n=readings(); n=n[n.date<=END]; days=s.index[6:]; F=features(days,s,n); L=np.log(s)
    print(f"{len(n)} headlines read, {(n.event!='N').sum()} with an effect on price; average {F.stories.mean():.1f} per day")
    stat={}
    for h in(1,5):
        mv=(L.shift(-(h-1))-L.shift(1))[days]; R={}; P={}
        for k,c in MODELS.items(): P[k]=walk(F,mv,c,h,'2024-01','2025-12'); R.update({(k,y):score(P[k][y],mv[y]) for y in('2024','2025')})
        print(f'\n== {h} trading day(s) ahead'); print(pd.DataFrame(R).T.round(3).to_string())
        a,b=(lambda y:R['news + Indore',y]),(lambda y:R['Indore only',y]); ok=all(a(y)['log_loss']<b(y)['log_loss'] and a(y)['calls']>=30 and a(y)['right_calls']>=60 for y in('2024','2025')); print('VERDICT:','PASS' if ok else 'FAIL')
        q=P['news + Indore']; w=mv[q.index]; u=w.notna()&(w!=0)&((q-.5).abs()>=CALL-.5); stat[str(h)]=dict(passed=bool(ok),right=int(((q>.5)==(w>0))[u].sum()),of=int(u.sum()))
        p=P['news + Indore']; z=mv[p.index]; k=z.notna()&(z!=0); conf=np.maximum(p,1-p)[k]; good=((p>.5)==(z>0))[k]
        print('is the confidence honest?'); print(good.groupby(pd.cut(conf,[.5,.55,.6,.65,.7,1],right=False)).agg(['size','mean']).round(2).T.to_string())
    json.dump(stat,open(os.path.join(HERE,'news_status.json'),'w'),indent=1)
if __name__=='__main__' and '--test' in sys.argv: test()
