from backtest import *
y1=np.log(s).diff().reindex(f.index)
print('corr with Chicago t-1',round(y1.corr(f.cbot),3),'| placebo Chicago t (not yet known)',round(y1.corr(np.log(asof(c,f.index,-1)).diff()),3))
for k in(1,2,5): print('move after day t, next',k,'days: corr',round((np.log(s.shift(-k))-np.log(s)).reindex(f.index).corr(f.cbot),3))
o=wf(['cbot'],1,'2024-01','2025-12'); o['e']=o.y-o.p; o['news']=f.news
print((o.reindex(o.e.abs().sort_values(ascending=False).index).head(14)*100).round(2).to_string())
print('\nsample by month: share of squared error from top 10 days',round((o.e**2).nlargest(10).sum()/(o.e**2).sum(),2))
for th in(.001,.002,.003,.004,.006): print('threshold',th,{k:round(v,1) for k,v in met(o,th).items() if k in('calls','hit_call','wrong','flat')})
print('\nreaction by news score (day after headline), 2023-25')
g=pd.DataFrame({'y':y1*100,'news':f.news,'r':None})[f.index<'2026']; print(g.groupby('news').y.agg(['count','mean']).round(2).T.to_string())
# refinement candidates
import itertools
f['cbot_big']=f.cbot.clip(-.03,.03); f['up']=f.cbot.clip(lower=0); f['dn']=f.cbot.clip(upper=0); f['cbot_l2']=f.cbot.shift(1)
f['policy']=[ n.s[(n.d<t)&(n.d>=t-pd.Timedelta(days=3))&(n.h.str.contains('tax|dut',case=False))].clip(-3,3).sum() for t in f.index]
for name,cols in {'base':['cbot'],'clipped Chicago':['cbot_big'],'clipped+mom':['cbot_big','mom1'],'up/down separate':['up','dn'],'plus policy news':['cbot_big','policy'],'clipped+mom+lag2':['cbot_big','mom1','cbot_l2'],'clipped+mom+inr+brent':['cbot_big','mom1','inr','brent']}.items():
    a=met(wf(cols,1,'2024-01','2024-12')); z=met(wf(cols,1,'2025-01','2025-12')); print(f"{name:24s} 2024: rmse {a['rmse_gain']:.1f}% hit {a['hit_call']:.0f} calls {a['calls']:.0f} | 2025: rmse {z['rmse_gain']:.1f}% hit {z['hit_call']:.0f} calls {z['calls']:.0f}")
