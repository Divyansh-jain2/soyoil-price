from backtest import *
import json
f['cbot_big']=f.cbot.clip(-.03,.03); COLS=['cbot_big','mom1']
rng=np.random.default_rng(0)
def boot(o,th=.003,k=4000):
    call=o[(abs(o.p)>=th)&(o.y!=0)]; w=call.index.to_period('W'); g=[(np.sign(x.p)==np.sign(x.y)).values for _,x in call.groupby(w)]
    r=[np.concatenate([g[j] for j in rng.integers(0,len(g),len(g))]).mean() for _ in range(k)]; return np.percentile(r,[2.5,97.5])*100
o=wf(COLS,1,'2026-01','2026-10'); m=met(o)
print('FINAL 2026',o.index.min().date(),o.index.max().date(),{k:round(float(v),1) for k,v in m.items()},'95% CI hit',boot(o).round(0))
c_=o[abs(o.p)>=.003]; px=s.shift(1).reindex(o.index)
right=(np.sign(c_.p)==np.sign(c_.y)).sum(); flat=(c_.y==0).sum(); print('calls',len(c_),'right',right,'flat',flat,'wrong',len(c_)-right-flat)
print('avg actual Rs/10kg in called direction',round((np.sign(c_.p)*(np.exp(c_.y)-1)*px[c_.index]).mean(),1),'avg abs err Rs',round((abs(np.exp(o.y)-np.exp(o.p))*px).mean(),1),'no-change err',round((abs(np.exp(o.y)-1)*px).mean(),1))
for n_,cc in {'momentum only':['mom1','mom5'],'news only':['news','news10'],'locked+news':COLS+['news']}.items(): print(n_,{k:round(float(v),1) for k,v in met(wf(cc,1,'2026-01','2026-10')).items() if k in('rmse_gain','calls','hit_call','hit_all')})
for h in(3,6): 
    q=wf(COLS,h,'2026-01','2026-10'); print('h',h,{k:round(float(v),1) for k,v in met(q).items() if k in('rmse_gain','calls','hit_call','up')})
# what is left if he only acts AFTER today's rate has moved
y2=(np.log(s.shift(-1))-np.log(s)).reindex(c_.index); z=y2[y2!=0]; print('next day after a call, same direction %',round(100*(np.sign(z)==np.sign(c_.p[z.index])).mean(),1),len(z))
# 80% range from past errors
pa=wf(COLS,1,'2024-01','2025-12'); lo,hi=np.percentile(pa.y-pa.p,[10,90]); print('80% band',lo,hi,'coverage 2026',((o.y-o.p>=lo)&(o.y-o.p<=hi)).mean())
# fit final on everything
X=f[COLS]; y=target(s,1).reindex(f.index); ok=X.notna().all(axis=1)&y.notna(); mdl=make_pipeline(StandardScaler(),Ridge(5.)).fit(X[ok],y[ok])
sc,r=mdl[0],mdl[1]; co=r.coef_/sc.scale_; ic=r.intercept_-(co*sc.mean_).sum()
al=pd.concat([pa,o]); lo,hi=np.percentile(al.y-al.p,[10,90])
par=dict(intercept=ic,chicago=co[0],last_move=co[1],cap=.03,threshold=.003,band_lo=lo,band_hi=hi,trained_to=str(f.index[ok].max().date()),rows=int(ok.sum())); print(par); json.dump(par,open('model.json','w'),indent=1)
o.assign(rate_before=px,call=np.where(o.p>=.003,'UP',np.where(o.p<=-.003,'DOWN','NO CALL'))).to_csv('test_2026.csv')
for cb in(-.03,-.02,-.01,-.005,.005,.01,.02,.03): print(f'{cb:+.1%} -> {ic+co[0]*cb:+.2%} = Rs {1395*(ic+co[0]*cb):+.0f}')
print(o.groupby(o.index.to_period("Q")).apply(lambda g:pd.Series({k:round(float(v),1) for k,v in met(g).items() if k in('calls','hit_call')})))
