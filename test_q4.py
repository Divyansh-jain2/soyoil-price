"""Locked model, unchanged, on new days: 7 Oct to 31 Dec 2026. Chicago uses the same definition as the model was built on (nearest contract, Yahoo copy).
First run on 1 Jan 2027 used a poorer Chicago file with unfinished prices; this run uses the corrected one. `--march FILE` repeats it with one single contract (March 2027)."""
import json,sys,numpy as np,pandas as pd
from common import load,asof
s,c,*_=load(); z=pd.read_csv('data/cbot_soyoil_late2026.csv',parse_dates=['Date']).set_index('Date').Close
if '--march' in sys.argv: q=pd.read_csv(sys.argv[sys.argv.index('--march')+1],parse_dates=['date']); z=q[(q.contract=='ZLH27')&(q.high>0)].set_index('date').close
P=json.load(open('model.json')); ix=s.index; x=np.log(asof(z,ix)).diff().clip(-P['cap'],P['cap']); m=np.log(s).diff(); p=P['intercept']+P['chicago']*x+P['last_move']*m.shift(1)
k=(ix>='2026-10-07')&p.notna(); y=m[k]; p=p[k]; pr=s.shift(1)[k]
def rep(n,g): cl=g!=0; r,w=(g[cl]==np.sign(y[cl])).sum(),(g[cl]==-np.sign(y[cl])).sum(); print(f'{n:22s} calls {cl.sum()}: right {r}, no change {(y[cl]==0).sum()}, wrong {w} | right when the price moved {100*r/(r+w):.0f}%')
print('days',k.sum(),y.index[0].date(),y.index[-1].date(),'up',(y>0).sum(),'flat',(y==0).sum(),'down',(y<0).sum()); g=pd.Series(np.where(p>=P['threshold'],1,np.where(p<=-P['threshold'],-1,0)),y.index)
rep('Locked model',g); rep('Always up',g*0+1); rep('Always down',g*0-1); rep('Same as yesterday',np.sign(m.shift(1)[k])); print('link of last night Chicago with Indore: %.2f'%x[k].corr(y))
print('average error Rs: model %.2f, no change %.2f'%((abs(np.exp(y)-np.exp(p))*pr).mean(),(abs(np.exp(y)-1)*pr).mean()),'| error cut %.1f%%'%(100*(1-np.sqrt(((y-p)**2).mean()/(y**2).mean()))))
if '--march' not in sys.argv: pd.DataFrame({'rate_before':pr,'expected_change':p.round(5),'actual_change':y.round(5),'call':g.map({1:'UP',-1:'DOWN',0:'NO CALL'})}).to_csv('test_2026_q4.csv')
