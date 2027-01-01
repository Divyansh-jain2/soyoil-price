"""Does news improve the locked model? Uses 2023-2025 ONLY. Nothing from 2026 is read.
Rules fixed on 1 Jan 2027 BEFORE seeing results:
- three ways of using news, listed in TRY below, no others;
- news passes only if, in BOTH 2024 and 2025, it cuts the error (rmse_gain) by at least 1 more point than the
  locked model AND its calls are right at least as often;
- even then it goes into the daily call only after it is also judged on new days from 2027."""
import numpy as np,pandas as pd
import backtest as B
from common import load
from sentiment import score
END='2025-12-31'
s,c,i,b,n=load(); f=B.f[B.f.index<=END].copy(); B.f=f; B.s=s[s.index<=END]
wf=lambda cols,a,z:B.wf(cols,1,a,z)
f['cbot_big']=f.cbot.clip(-.03,.03); LOCKED=['cbot_big','mom1']
g=pd.read_csv('data/news_gdelt.csv',parse_dates=['date']); g=g[g.date<=END]
r=[score(h) for h in g.headline]; g['s']=[x[0] for x in r]; g['why']=[x[1] for x in r]
t=g.headline.str.lower()
india=t.str.contains(r'\b(?:india\w*|govt|centre|government|customs)\b')|g.site.str.contains(r'\.in$|india|economictimes|business-standard|livemint|hindu|financialexpress|moneycontrol|ndtv|zeenews')
g['duty']=np.where(g.why.str.contains('import duty')&india,np.sign(g.s),0)
g['palm']=np.where(t.str.contains(r'\bpalm\b')&g.why.str.contains('palm oil|stocks|prices'),np.sign(g.s),0)
def daily(col):
    "average score of that day's scored headlines, over the days since the last Indore rate (never today's)"
    z=g[g[col]!=0].groupby('date')[col].mean(); prev=pd.Series(f.index,f.index).shift(1)
    return [z[(z.index>=(p if pd.notna(p) else d-pd.Timedelta(days=1)))&(z.index<d)].sum() for d,p in prev.items()]
g['all']=g.s
for k in('all','duty','palm'): f['n_'+k]=np.clip(daily(k),-3,3)
TRY={'locked model':LOCKED,'+ all news':LOCKED+['n_all'],'+ Indian duty news':LOCKED+['n_duty'],'+ palm oil news':LOCKED+['n_palm']}
if __name__=='__main__':
    print(f'{len(g)} headlines 2023-2025, {(g.s!=0).sum()} scored, {(g.duty!=0).sum()} about Indian duty on {g[g.duty!=0].date.nunique()} days, {(g.palm!=0).sum()} about palm moves')
    R={k:[B.met(wf(v,f'{y}-01',f'{y}-12')) for y in(2024,2025)] for k,v in TRY.items()}; base=R['locked model']
    for k,m in R.items():
        ok=all(a['rmse_gain']>=z['rmse_gain']+1 and a['hit_call']>=z['hit_call'] for a,z in zip(m,base))
        print(f'{k:20s}'+' | '.join(f"{y}: error cut {a['rmse_gain']:5.1f}%  right {a['hit_call']:4.0f}% of moving calls  calls on {a['calls']:3.0f}% of days" for y,a in zip((2024,2025),m))+('' if k=='locked model' else '  PASS' if ok else '  FAIL'))
