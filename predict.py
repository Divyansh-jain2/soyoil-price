"""Morning forecast for the Indore refined soy oil rate (Rs per 10 kg).

Every morning:  python predict.py --auto --chicago 1.5     (Indore rates come from sopa.org; you type last night's
                                                            % change in Chicago soyoil, close to close)
                python predict.py --auto                   (works only if data/cbot_soyoil.csv is up to date)
No internet:    python predict.py --rate 1395 --before 1390 --chicago 1.5
Score so far:   python predict.py --review

Extras: --news "headline 1" "headline 2"   --kg 10.92   --no-save (just try it, do not record it)
If several Chicago nights passed since the last Indore rate, type one number per night: --chicago 1.5 -0.4
(type 0 for a night Chicago was closed). The program tells you how many it needs."""
import argparse,json,math,csv,os,re,datetime as dt
from zoneinfo import ZoneInfo
from sentiment import score
HERE=os.path.dirname(os.path.abspath(__file__)); IST=ZoneInfo('Asia/Kolkata'); CHI=ZoneInfo('America/Chicago'); DAY=dt.timedelta(days=1)
P=json.load(open(os.path.join(HERE,'model.json')))
LOG=os.path.join(HERE,'forecast_log.csv'); RATES=os.path.join(HERE,'data','indore_raw.txt')
CLOSES=os.path.join(HERE,'data','cbot_soyoil.csv'); SCORE=os.path.join(HERE,'SCORE.md')
FIELDS=['for_date','made_at_ist','on_time','rate_date','rate','call','expected','low','high','chicago_pct','chicago_source','note']
OPEN=dt.time(9,0)         # Indian commodity exchanges open at 9:00; a forecast saved later is marked "late"
CLOSED=dt.time(15,0)      # Chicago soyoil closes 13:20 Chicago time; wait until 15:00 so the close is final

def forecast(rate,before,chi):
    c=max(-P['cap'],min(P['cap'],math.log(1+chi/100)))
    return P['intercept']+P['chicago']*c+P['last_move']*math.log(rate/before)

# ---------- dates ----------
def target_day(now):
    "the Indore day being forecast: today in India, or Monday if run on a Sunday"
    d=now.astimezone(IST).date(); return d+DAY if d.weekday()==6 else d
def finished(d,now): "has Chicago's session of date d closed for certain?"; return now>=dt.datetime.combine(d,CLOSED,CHI)
def nights(last_rate_day,day,now):
    """Chicago weekdays whose close is not yet in the last Indore rate. An Indore rate of day D already
    reflects Chicago up to D-1, so sessions from D to the day before the forecast day are new."""
    out=[]; d=last_rate_day
    while d<day:
        if d.weekday()<5 and finished(d,now): out.append(d)
        d+=DAY
    return out
def chicago_change(last_rate_day,day,closes,now):
    "% change between the last close known before the last Indore rate and the last close known before `day`"
    z=sorted((t,v) for t,v in closes.items() if t<day and finished(t,now)); base=[v for t,v in z if t<last_rate_day]
    return 100*(z[-1][1]/base[-1]-1)

# ---------- data ----------
def sopa(html):
    R=re.findall(r'(\d{2} [A-Z][a-z]{2} \d{4})\s*</td>\s*<td[^>]*>\s*(\d+(?:\.\d+)?)\s*-',html)
    return sorted({(dt.datetime.strptime(d,'%d %b %Y').date(),float(v)) for d,v in R})
def saved_rates():
    return {dt.datetime.strptime(a,'%y%m%d').date():float(b) for a,b in (x.split(',') for x in open(RATES).read().split())}
def get_rates():
    "latest rates from sopa.org, added to data/indore_raw.txt so no day is lost"
    import requests; r=requests.get('https://sopa.org/soybean-refined-oil-rates/',timeout=60); r.raise_for_status(); x=sopa(r.text)
    if len(x)<2: raise SystemExit('Could not read SOPA rates. Use the manual mode.')
    old=saved_rates(); live=dict(x)
    for d in live:
        if d in old and old[d]!=live[d]: print(f'NOTE: SOPA now shows {live[d]:g} for {d}, our file has {old[d]:g}. File left unchanged; please check.')
    if min(live)>max(old)+4*DAY: print(f'WARNING: possible missing Indore rates between {max(old)} and {min(live)}.')
    add=sorted((d for d in live if d not in old),reverse=True)
    if add:
        t=open(RATES).read()
        with open(RATES,'w') as f: f.write(' '.join(f'{d:%y%m%d},{live[d]:g}' for d in add)+'\n'+t)
        print('New Indore rates saved:',', '.join(f'{d} {live[d]:g}' for d in reversed(add)))
    return {**old,**live}
def saved_closes():
    return {dt.date.fromisoformat(r['Data']):float(r['Fechamento']) for r in csv.DictReader(open(CLOSES))}
def auto(typed,now):
    rates=get_rates(); day=target_day(now)
    if day in rates: print(f'NOTE: the {day} rate is already published ({rates[day]:g}), so this will not be recorded as a forecast.')
    known=sorted(d for d in rates if d<day); d1,d2=known[-1],known[-2]; a,b=rates[d1],rates[d2]
    missed=[d for d in (d1+DAY*k for k in range(1,(day-d1).days)) if d.weekday()!=6]
    if missed: print('NOTE: no Indore rate for',', '.join(map(str,missed)),'- a holiday, or SOPA has not published it yet.')
    need=nights(d1,day,now)
    if not need:
        chi=0.0; src='none needed'; print(f'No new Chicago close since the last Indore rate ({d1}); change counted as 0.')
        if typed and any(typed): print('The number you typed was NOT used: that Chicago move came before the last Indore rate.')
    elif typed is not None:
        if len(typed)!=len(need): raise SystemExit(f'Please type {len(need)} Chicago change(s), one for each night: '+', '.join(map(str,need))+'. Use 0 if Chicago was closed.')
        chi=compound(typed); src='typed'
    else:
        c=saved_closes()
        if need[-1] not in c: raise SystemExit(f'No Chicago close for {need[-1]} (file ends {max(c)}). Look up the % change in Chicago soyoil and run:\n  python predict.py --auto --chicago '+' '.join(f'<{d}>' for d in need)+'\nUse 0 if Chicago was closed.')
        chi=chicago_change(d1,day,c,now); src='file'
    print(f'Forecast for {day} | Indore {d1}: {a:.0f} (before, {d2}: {b:.0f}) | Chicago nights used: {", ".join(map(str,need)) or "none"}, change {chi:+.2f}%')
    return a,b,chi,d1,src,day not in rates
def compound(v): return 100*(math.prod(1+x/100 for x in v)-1)

# ---------- record and score ----------
def read_log(): return list(csv.DictReader(open(LOG))) if os.path.exists(LOG) else []
def save(row):
    "one forecast per day: the first one stands and is never changed"
    for r in read_log():
        if r['for_date']==str(row['for_date']): print(f"\nAlready recorded for {r['for_date']}: {r['call']} (made {r['made_at_ist']}). The first forecast stands."); return
    new=not os.path.exists(LOG)
    with open(LOG,'a',newline='') as f:
        w=csv.DictWriter(f,FIELDS,lineterminator='\n')
        if new: w.writeheader()
        w.writerow(row)
    print('\nRecorded in forecast_log.csv'+('' if row['on_time']=='yes' else ' as LATE (after 9:00 in India), so it is scored separately.'))
def review():
    act=get_rates(); out=[]; wait=[]; tally={'yes':[0,0,0,0],'no':[0,0,0,0]}   # right, no change, wrong, no call
    for r in read_log():
        d=dt.date.fromisoformat(r['for_date'])
        if d not in act: wait.append(f"{d} {r['call']}"); continue
        mv=act[d]-float(r['rate']); k=3 if r['call']=='NO CLEAR CALL' else 1 if mv==0 else 0 if (mv>0)==(r['call']=='UP') else 2
        tally[r['on_time']][k]+=1; out.append(f"| {d} | {r['call']} | {float(r['rate']):g} | {act[d]:g} | {mv:+g} | {['right','no change','WRONG','no call'][k]} | {'on time' if r['on_time']=='yes' else 'late'} |")
    L=['# Running score','','Only forecasts saved before the result was known. Made by `python predict.py --review`.','']
    for k,name in (('yes','Saved before 9:00 in India'),('no','Saved late (not counted in the main score)')):
        a,b,c,n=tally[k]; L.append(f'- {name}: {a+b+c} calls: {a} right, {b} no change, {c} wrong. Days with no clear call: {n}.')
    L.append('- Waiting for the rate: '+(', '.join(wait) or 'none')+'.')
    if out: L+=['','| Day | Call | Rate before | Actual | Move | Result | Saved |','|---|---|---|---|---|---|---|']+out
    with open(SCORE,'w') as f: f.write('\n'.join(L)+'\n')
    print('\n'.join(L))

def main():
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--rate',type=float);a.add_argument('--before',type=float);a.add_argument('--chicago',type=float,nargs='+')
    a.add_argument('--news',nargs='*',default=[]);a.add_argument('--kg',type=float,default=10.92)
    a.add_argument('--auto',action='store_true');a.add_argument('--review',action='store_true');a.add_argument('--no-save',action='store_true')
    o=a.parse_args(); now=dt.datetime.now(dt.timezone.utc); day=target_day(now)
    if o.review: return review()
    if o.auto: rate,before,chi,d1,src,fresh=auto(o.chicago,now)
    else:
        if None in(o.rate,o.before,o.chicago): a.error('give --rate, --before and --chicago, or use --auto')
        rate,before,chi,d1,src,fresh=o.rate,o.before,compound(o.chicago),'typed','typed',True
    p=forecast(rate,before,chi); call='UP' if p>=P['threshold'] else 'DOWN' if p<=-P['threshold'] else 'NO CLEAR CALL'
    R=lambda x:rate*math.exp(x); lo,hi=R(p+P['band_lo']),R(p+P['band_hi'])
    print(f"\nCALL: {call}\nExpected rate: Rs {R(p):.0f} per 10 kg ({R(p)-rate:+.0f})\nUsual range:   Rs {lo:.0f} to {hi:.0f} (about 8 days in 10)\nPer carton of {o.kg} kg: {(R(p)-rate)*o.kg/10:+.0f} Rs")
    tot=0; policy=False
    for h in o.news:
        s,w=score(h); tot+=s; policy|=abs(s)>=2 and 'duty' in w; print(f'  news {s:+d}  {h}  [{w}]')
    if o.news: print('News mood:', 'pushes up' if tot>0 else 'pushes down' if tot<0 else 'neutral','(information only)')
    if policy: print('WARNING: duty news. The model cannot size this; prices may jump far outside the range.')
    if fresh and not o.no_save:
        save(dict(for_date=day,made_at_ist=f'{now.astimezone(IST):%Y-%m-%d %H:%M}',on_time='yes' if now<dt.datetime.combine(day,OPEN,IST) else 'no',rate_date=d1,
            rate=rate,call=call,expected=round(R(p)),low=round(lo),high=round(hi),chicago_pct=round(chi,2),chicago_source=src,note='duty news' if policy else ''))
if __name__=='__main__': main()
