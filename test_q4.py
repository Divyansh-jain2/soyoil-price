# Locked model, unchanged, on 7 Oct to 31 Dec 2026 (START_HERE step 3)
import sys; sys.path.insert(0,'/home/user/soyoil-price')
import glob,os,json,numpy as np,pandas as pd
from common import load,asof
s,c,*_=load(); h=pd.concat([pd.read_csv(f) for f in sorted(glob.glob('/home/user/shujaipad/meridian/history/appends/*.csv'))],ignore_index=True); z=h[h.Key=='ZL=F'].copy(); z['Date']=pd.to_datetime(z.Date); z=z.drop_duplicates('Date',keep='last').set_index('Date').Close.sort_index()
j=z.index.intersection(c.index)[:-1]; a,b=np.log(z[j]).diff().dropna(),np.log(c[j]).diff().dropna(); print('overlap Sep-Oct: daily changes correlation %.2f, average gap %.2f%%, n=%d'%(a.corr(b),100*(a-b).abs().mean(),len(a)))
P=json.load(open('/home/user/soyoil-price/model.json')); ix=s.index; x=np.log(asof(z,ix)).diff().clip(-P['cap'],P['cap']); m=np.log(s).diff(); p=P['intercept']+P['chicago']*x+P['last_move']*m.shift(1)
k=(ix>='2026-10-07')&p.notna(); y=m[k]; p=p[k]; pr=s.shift(1)[k]
def rep(n,g): cl=g!=0; print(f'{n:22s} calls {cl.sum()}: right {(g[cl]==np.sign(y[cl])).sum()}, no change {(y[cl]==0).sum()}, wrong {(g[cl]==-np.sign(y[cl])).sum()}')
print('days',k.sum(),y.index[0].date(),y.index[-1].date(),'up',(y>0).sum(),'flat',(y==0).sum(),'down',(y<0).sum()); g=pd.Series(np.where(p>=P['threshold'],1,np.where(p<=-P['threshold'],-1,0)),y.index); rep('Locked model',g); rep('Always up',g*0+1); rep('Same as yesterday',np.sign(m.shift(1)[k]))
print('always up, on the same days the model called:'); q=g!=0; yy=y[q]; print('  right',(yy>0).sum(),'no change',(yy==0).sum(),'wrong',(yy<0).sum())
print('average error Rs: model %.2f, no change %.2f'%((abs(np.exp(y)-np.exp(p))*pr).mean(),(abs(np.exp(y)-1)*pr).mean()),'| error cut %.1f%%'%(100*(1-np.sqrt(((y-p)**2).mean()/(y**2).mean()))))
pd.DataFrame({'rate_before':pr,'expected_change':p.round(5),'actual_change':y.round(5),'call':g.map({1:'UP',-1:'DOWN',0:'NO CALL'})}).to_csv('/home/user/soyoil-price/test_2026_q4.csv')
