"""Chicago or Malaysia: which one tells us more about Indore? Data to 31 Dec 2025 only. Rules fixed before seeing results:
palm oil joins the model only if, in BOTH 2024 and 2025, it cuts the error by at least 1 more point than the locked model and calls are
right at least as often, with Diebold-Mariano p < 0.05. Everything dated day t-1 or earlier is known on the morning of day t."""
import numpy as np,pandas as pd
import backtest as B
from common import load,asof
from pipeline import dm
END='2025-12-31'; s,c,i,b,n=load(); f=B.f[B.f.index<=END].copy(); s=s[s.index<=END]
p=pd.read_csv('data/palm_history.csv',parse_dates=['date']).set_index('date').change.fillna(0).cumsum(); C=np.log(c)
f['cbot_big']=f.cbot.clip(-.03,.03); f['palm']=asof(p,f.index).diff(); f['palm_big']=f.palm.clip(-.03,.03); B.f=f; B.s=s; y=np.log(s).diff().reindex(f.index)
if __name__=='__main__':
    same=lambda x:asof(x,f.index,-1).diff()                       # includes day t itself: NOT known that morning
    k=f.palm.notna()&y.notna(); print('days',k.sum(),f.index[k].min().date(),f.index[k].max().date()); cor=lambda a,w=k:round(a[w].corr(y[w]),2)
    print('\nlink with Indore move of day t'); print(pd.DataFrame({'known that morning (yesterday)':{'Chicago':cor(f.cbot),'Malaysian palm':cor(f.palm)},'same day (not known yet)':{'Chicago':cor(same(C)),'Malaysian palm':cor(same(p))}}).to_string())
    for yr in('2023','2024','2025'): w=k&(f.index.year==int(yr)); print(yr,'Chicago yesterday',cor(f.cbot,w),'| palm yesterday',cor(f.palm,w),'| palm same day',cor(same(p),w))
    a=f.palm[k]; r=a-np.polyval(np.polyfit(f.cbot[k],a,1),f.cbot[k]); q=f.cbot[k]-np.polyval(np.polyfit(a,f.cbot[k],1),a); print('Chicago vs palm',round(a.corr(f.cbot[k]),2),'| what palm adds once Chicago is known',round(r.corr(y[k]),2),'| what Chicago adds once palm is known',round(q.corr(y[k]),2))
    T={'locked: Chicago':['cbot_big','mom1'],'palm instead of Chicago':['palm_big','mom1'],'Chicago + palm':['cbot_big','palm_big','mom1']}; O={m:B.wf(v,1,'2024-01','2025-12') for m,v in T.items()}; base=O['locked: Chicago']
    print()
    for m,o in O.items():
        R=[B.met(o.loc[z]) for z in('2024','2025')]; z0=[B.met(base.loc[z]) for z in('2024','2025')]; pv=dm(o.y-o.p,base.y-base.p) if o is not base else np.nan
        ok=all(x['rmse_gain']>=w['rmse_gain']+1 and x['hit_call']>=w['hit_call'] for x,w in zip(R,z0)) and pv<.05
        print(f'{m:25s}',' | '.join(f"{yr}: error cut {x['rmse_gain']:5.1f}% right {x['hit_call']:3.0f}% calls {x['calls']:3.0f}% of days" for yr,x in zip((2024,2025),R)),f'| p {pv:.2f}','' if o is base else 'PASS' if ok else 'FAIL')
    # After the rules, as a what-if only: this uses Malaysia's close of the SAME day (3:30 pm India time), so it is not a morning forecast.
    f['same_big']=same(p).clip(-.03,.03); o=B.wf(['cbot_big','same_big','mom1'],1,'2024-01','2025-12'); print('\nWHAT IF the same day palm close were known (cannot be used in the morning):',' | '.join(f"{yr}: error cut {x['rmse_gain']:.1f}% right {x['hit_call']:.0f}% calls {x['calls']:.0f}%" for yr,x in((z,B.met(o.loc[z])) for z in('2024','2025'))))
