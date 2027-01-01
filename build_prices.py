"""Builds data/all_prices.csv: one row per date with the Indore, Chicago and Malaysia price of that date. No price is estimated or filled in.
Run: python build_prices.py <folder of github.com/BMR-Com/cftc-cot-full> <folder of github.com/VoltXCIV/ChronoGaze>
Indore   refined soy oil, Rs per 10 kg, SOPA (data/indore_raw.txt)
Chicago  soybean oil futures close, US cents per pound, nearest contract (Yahoo Finance copy kept by the first project)
Malaysia palm oil futures (Bursa FCPO), ringgit per tonne, benchmark third-month contract (TradingView copy kept by the second project);
         where the Malaysian Palm Oil Council has published the official settlement (data/palm.csv), that is used instead."""
import os,sys,pandas as pd
from common import load
START='2023-01-01'; a,b=sys.argv[1:3]; ind=load()[0]
d=pd.read_csv(os.path.join(a,'data/prices/daily.csv'),parse_dates=['date']); chi=d[d.ticker=='BO'].set_index('date').close
hi=d[d.ticker=='BO'].set_index('date').high
bad=hi.index[(hi==0)&(hi.index>=START)]; chi=chi.drop(bad)                      # a row without high and low is not a finished day
chi.rename('Close').rename_axis('Date').loc['2026-10-05':].to_csv('data/cbot_soyoil_late2026.csv')
m=pd.read_csv(os.path.join(b,'data/FCPO1!.csv'),parse_dates=['Date']).set_index('Date').Close; o=pd.read_csv('data/palm.csv',parse_dates=['date']).set_index('date').settlement_rm
src=pd.Series('TradingView',m.index); m=o.combine_first(m); src=pd.Series('MPOC official',o.index).combine_first(src)
t=pd.DataFrame({'indore_rs_per_10kg':ind,'chicago_cents_per_lb':chi,'malaysia_rm_per_tonne':m}).loc[START:]; t.insert(0,'day',t.index.strftime('%a')); k=m.loc[START:].index
sw={x[x.day>=16].min() for x in (k[k.to_period('M')==q] for q in k.to_period('M').unique()) if (x.day>=16).any()}    # benchmark moves on after the 15th
t['malaysia_source']=src.reindex(t.index).where(t.malaysia_rm_per_tonne.notna()); t['note']=['Malaysia switched to the next contract month: part of this change is not a real price move' if x in sw else '' for x in t.index]
t.index.name='date'; t.to_csv('data/all_prices.csv',float_format='%g')
p=t[['indore_rs_per_10kg','chicago_cents_per_lb','malaysia_rm_per_tonne']]; print('rows',len(t),t.index[0].date(),t.index[-1].date(),'| all three on',p.notna().all(axis=1).sum(),'days | dropped unfinished Chicago rows:',[str(x.date()) for x in bad])
for c in p: z=p[c].dropna(); q=z.pct_change().mul(100); print(f'{c}: {len(z)} prices, {z.index[0].date()} to {z.index[-1].date()}, low {z.min():g}, high {z.max():g}, longest gap {z.index.to_series().diff().dt.days.max():.0f} days, biggest moves',{str(i.date()):round(q[i],1) for i in q.abs().nlargest(4).index})
