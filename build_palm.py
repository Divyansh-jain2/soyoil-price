"""Builds data/palm_history.csv: daily Malaysian palm oil futures (Bursa FCPO), from the contract files of the public project
github.com/tngkuanas/StatArbFCPO (originally TradingView data). Run: python build_palm.py <folder of that project>
- A row stamped 21:00 is the evening session that opens the NEXT trading day, so it is dated one trading day later
  (checked against reported settlements: 2 Jul 2024 = 4,090; 14 Mar 2024 = 4,291).
- Benchmark contract: two months ahead until the 15th, then three months ahead. `change` always compares the SAME contract."""
import sys,os,re,numpy as np,pandas as pd
P=os.path.join(sys.argv[1],'data/prices/fcpo'); M='FGHJKMNQUVXZ'; S={}
for f in os.listdir(P):
    m=re.fullmatch(r'FCPO([A-Z])(\d{4})\.csv',f)
    if not m: continue
    d=pd.read_csv(os.path.join(P,f),parse_dates=['datetime']); day=d.datetime.dt.normalize(); eve=d.datetime.dt.hour>=18; d['day']=np.where(eve,day+pd.offsets.BDay(1),day)
    S[int(m[2])*12+M.index(m[1])]=d.drop_duplicates('day',keep='last').set_index('day').close.sort_index()
days=sorted(set().union(*[set(s.index) for s in S.values()])); out=[]; prev=None
for t in days:
    k=t.year*12+t.month-1+(2 if t.day<=15 else 3); s=S.get(k)
    if s is None or t not in s.index: continue
    b=s[s.index<t]; ok=len(b) and prev is not None and b.index[-1]>=prev       # same contract also traded on our previous day
    out.append([t.date(),f'{M[k%12]}{k//12}',s[t],round(np.log(s[t]/b.iloc[-1]),6) if ok else '']); prev=t
r=pd.DataFrame(out,columns=['date','contract','close_rm','change']); r=r[r.date>=pd.Timestamp('2022-06-01').date()]; r.to_csv('data/palm_history.csv',index=False); print(len(r),r.date.min(),r.date.max(),'blank changes',(r.change=='').sum())
