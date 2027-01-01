"""Checks that the daily program uses exactly the same information as the tested model. Run: python test_dates.py"""
import datetime as dt,math
from common import load,features
from predict import *
s,c,i,b,n=load(); f=features(s,c,i,b,n)
C={t.date():float(v) for t,v in c.items()}; days=[t.date() for t in s.index]; end=max(C)+DAY; k=0
for d1,d in zip(days,days[1:]):                       # every past day, as if run at 8:00 in India
    if d>end: break
    now=dt.datetime.combine(d,dt.time(8),IST); x=chicago_change(d1,d,C,now); y=f.cbot[str(d)]
    assert abs(math.log(1+x/100)-y)<1e-9,(d,x,y)
    assert nights(d1,d,now) or x==0,d                 # "nothing new" days really are zero
    k+=1
print(k,'past days: daily program and tested model use the same Chicago change')
D=dt.date; I=lambda *a:dt.datetime(*a,tzinfo=IST)
assert nights(D(2026,12,31),D(2027,1,1),I(2027,1,1,8))==[D(2026,12,31)]                       # normal day
assert nights(D(2027,1,1),D(2027,1,2),I(2027,1,2,8))==[D(2027,1,1)]                            # Saturday uses Friday
assert nights(D(2027,1,2),D(2027,1,4),I(2027,1,4,8))==[]                                       # Monday: nothing new
assert nights(D(2027,1,1),D(2027,1,4),I(2027,1,4,8))==[D(2027,1,1)]                            # Monday, no Saturday rate
assert nights(D(2026,12,30),D(2027,1,1),I(2027,1,1,8))==[D(2026,12,30),D(2026,12,31)]          # Indore holiday
assert nights(D(2026,12,31),D(2027,1,1),I(2027,1,1,0,30))==[]                                  # just after midnight: Chicago not final
assert target_day(I(2027,1,3,8))==D(2027,1,4) and target_day(dt.datetime(2026,12,31,20,tzinfo=dt.timezone.utc))==D(2027,1,1)
print('Saturday, Monday, holiday, midnight and Sunday checks passed')
