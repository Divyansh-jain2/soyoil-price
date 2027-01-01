"""Daily news forecast for the Indore refined soy oil rate. Nothing to type.
Every morning:  python news_today.py            (fetches rates, palm oil price and headlines, reads them, shows which way the news leans)
The news model FAILED its 2024-2025 test (see MODELS.md). It is kept as a news reader and duty alarm, and to be scored on new days.
The column p_up in the log is the model's own raw figure, not a tested confidence.
Score so far:   python news_today.py --review
First run downloads the reading model (about 8 GB)."""
import csv,datetime as dt,json,os,sys,warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
import collect_news,news_reader,palm
from news_reader import EVENTS
from news_model import MODELS,CALL,features,fit,rates,readings
from predict import get_rates,target_day,IST,OPEN
HERE=os.path.dirname(os.path.abspath(__file__)); LOG=os.path.join(HERE,'news_forecast_log.csv'); STATUS=os.path.join(HERE,'news_status.json')
FIELDS=['for_date','made_at_ist','on_time','rate_date','rate','horizon_days','call','confidence','p_up','stories','palm_rm','note']
def forecast(day,s,n,h,cols):
    L=np.log(s); days=s.index[6:]; F=features(days,s,n); mv=(L.shift(-(h-1))-L.shift(1))[days]; k=mv.notna()&(mv!=0)   # learns only from finished results
    x=features(pd.DatetimeIndex([day]),s,n); m=fit(F[cols][k],mv[k]>0); return float(m.predict_proba(x[cols])[0,1]),int(x.stories.iloc[0])
def call(p): return 'UP' if p>=CALL else 'DOWN' if p<=1-CALL else 'NO CLEAR CALL'
def log_rows(): return list(csv.DictReader(open(LOG))) if os.path.exists(LOG) else []
def run():
    now=dt.datetime.now(dt.timezone.utc); day=target_day(now); R=get_rates(); warn=[]
    if day in R: print(f'NOTE: the {day} rate is already out ({R[day]:g}); this will not be recorded as a forecast.')
    try: P=sorted((d,v) for d,v in palm.update().items() if d<day)
    except Exception as e: P=[]; warn.append(f'palm oil price not available today ({type(e).__name__})')
    print('Fetching headlines...',flush=True); warn+=collect_news.catch_up(); k=news_reader.read_new()
    s=rates(); s=s[s.index<pd.Timestamp(day)]; n=readings(); last=s.index[-1]; w=n[(n.date>=last)&(n.date<pd.Timestamp(day))].copy(); hit=w[w.event!='N']
    print(f"\nNEWS REPORT FOR {day}   (last Indore rate {last.date()}: Rs {s.iloc[-1]:g} per 10 kg)")
    st=json.load(open(STATUS)) if os.path.exists(STATUS) else {}; out=[]
    for h,name in((1,'Next rate'),(5,'5 trading days ahead')):
        p,c=forecast(pd.Timestamp(day),s,n,h,MODELS['news + Indore']); pn,_=forecast(pd.Timestamp(day),s,n,h,MODELS['news only']); q=call(p); conf=max(p,1-p)
        r=st.get(str(h)); lean='UP' if p>=CALL else 'DOWN' if p<=1-CALL else 'MIXED, no clear direction'
        print(f"\n{name}: news leans {lean}")
        if r: print(f"   Real confidence: {100*r['right']/r['of']:.0f}% (right {r['right']} of {r['of']} times in 2024-2025)."+('' if r['passed'] else ' That is a coin toss: the news model FAILED its test, so do not buy or sell on it.'))
        out.append((h,q,conf,p,c))
    mood=hit.score.mean() if len(hit) else 0
    print(f"\nNews since the last rate: {len(w)} read, {(hit.score>0).sum()} push price up, {(hit.score<0).sum()} push it down. News mood {mood:+.2f} (from -1 bad for price to +1 good for price)")
    for r in hit.reindex(hit.score.abs().sort_values(ascending=False).index).head(8).itertuples(): print(f"   {'UP  ' if r.score>0 else 'DOWN'} {EVENTS[r.event][1]}: {r.headline[:95]}")
    if len(P)>1: print(f'\nMalaysian palm oil {P[-1][0]}: RM {P[-1][1]:g} ({100*(P[-1][1]/P[-2][1]-1):+.1f}% on the day'+(f', {100*(P[-1][1]/P[-6][1]-1):+.1f}% over 5 days' if len(P)>5 else '')+'). Shown for information; not used in the direction.')
    duty=n[(n.event.isin(['C','D']))&(n.date>=pd.Timestamp(day)-pd.Timedelta(days=3))&(n.date<pd.Timestamp(day))]
    if len(duty): print('\nDUTY WARNING: prices may jump far more than usual.'); [print('  ',d.date(),h[:100]) for d,h in zip(duty.date,duty.headline)]
    for x in warn: print('NOTE:',x)
    if day in R or '--no-save' in sys.argv: return
    if any(r['for_date']==str(day) for r in log_rows()): print(f'\nAlready recorded for {day}; the first forecast stands.'); return
    new=not os.path.exists(LOG); late=now>=dt.datetime.combine(day,OPEN,IST)
    with open(LOG,'a',newline='') as f:
        v=csv.writer(f,lineterminator='\n')
        if new: v.writerow(FIELDS)
        for h,q,conf,p,c in out: v.writerow([day,f'{now.astimezone(IST):%Y-%m-%d %H:%M}','no' if late else 'yes',last.date(),f'{s.iloc[-1]:g}',h,q,f'{conf:.3f}',f'{p:.3f}',c,f'{P[-1][1]:g}' if P else '','duty news' if len(duty) else ''])
    print('\nRecorded in news_forecast_log.csv'+(' as LATE (after 9:00 in India).' if late else '.'))
def review():
    R=get_rates(); D=sorted(R)
    for h in(1,5):
        for ot in('yes','no'):
            a=dict(right=0,flat=0,wrong=0,nocall=0,waiting=0)
            for r in log_rows():
                if int(r['horizon_days'])!=h or r['on_time']!=ot: continue
                later=[d for d in D if d>=dt.date.fromisoformat(r['for_date'])]
                if len(later)<h: a['waiting']+=1; continue
                mv=R[later[h-1]]-float(r['rate']); a['nocall' if r['call']=='NO CLEAR CALL' else 'flat' if mv==0 else 'right' if (mv>0)==(r['call']=='UP') else 'wrong']+=1
            if sum(a.values()): print(f"{h} day(s) ahead, {'on time' if ot=='yes' else 'late'}: {a['right']} right, {a['flat']} no change, {a['wrong']} wrong, {a['nocall']} no clear call, {a['waiting']} waiting for the rate")
if __name__=='__main__': review() if '--review' in sys.argv else run()
