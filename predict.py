"""Morning forecast for the Indore refined soy oil rate (Rs per 10 kg).
Manual:  python predict.py --rate 1395 --before 1390 --chicago 1.5 [--news "headline 1" "headline 2"] [--kg 10.92]
Auto:    python predict.py --auto        (needs internet and: pip install yfinance requests pandas)
Review:  python predict.py --review      (compares saved forecasts with what really happened)
--chicago is last night's % change in Chicago soyoil (CBOT ZL), close to close."""
import argparse,json,math,csv,os,re,datetime as dt
from sentiment import score
P=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'model.json'))); LOG='forecast_log.csv'
def forecast(rate,before,chi):
    c=max(-P['cap'],min(P['cap'],math.log(1+chi/100)))
    return P['intercept']+P['chicago']*c+P['last_move']*math.log(rate/before)
def sopa(html):
    R=re.findall(r'(\d{2} [A-Z][a-z]{2} \d{4})\s*</td>\s*<td[^>]*>\s*(\d+(?:\.\d+)?)\s*-',html)
    return sorted({(dt.datetime.strptime(d,'%d %b %Y').date(),float(v)) for d,v in R})
def get_rates():
    import requests; r=requests.get('https://sopa.org/soybean-refined-oil-rates/',timeout=60); r.raise_for_status(); x=sopa(r.text)
    if len(x)<2: raise SystemExit('Could not read SOPA rates. Use the manual mode.')
    return x
def auto():
    import yfinance as yf
    rates=get_rates(); today=dt.datetime.now(dt.timezone(dt.timedelta(hours=5,minutes=30))).date()
    rates=[r for r in rates if r[0]<today]; (d1,a),(d2,b)=rates[-1],rates[-2]
    z=yf.Ticker('ZL=F').history(period='1mo')['Close'].dropna(); z=[(t.date(),float(v)) for t,v in z.items() if t.date()<today]
    base=[v for t,v in z if t<d1]; chi=100*(z[-1][1]/base[-1]-1)   # Chicago change not yet reflected in the last Indore rate
    print(f'Indore {d1}: {a:.0f} (before: {b:.0f}) | Chicago close {z[-1][0]}: {z[-1][1]:.2f}, change {chi:+.2f}%')
    return a,b,chi
def review():
    act=dict(get_rates()); n=ok=0
    for r in csv.DictReader(open(LOG)):
        d=dt.date.fromisoformat(r['date'])
        if d in act and r['call']!='NO CLEAR CALL':
            mv=act[d]-float(r['rate']); good=(mv>0)==(r['call']=='UP') and mv!=0; n+=1; ok+=good; print(d,r['call'],f'actual {mv:+.0f}','right' if good else 'flat' if mv==0 else 'WRONG')
    print(f'{ok} right of {n} calls')
def main():
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--rate',type=float);a.add_argument('--before',type=float);a.add_argument('--chicago',type=float)
    a.add_argument('--news',nargs='*',default=[]);a.add_argument('--kg',type=float,default=10.92);a.add_argument('--auto',action='store_true');a.add_argument('--review',action='store_true')
    o=a.parse_args()
    if o.review: return review()
    if o.auto: o.rate,o.before,o.chicago=auto()
    if None in(o.rate,o.before,o.chicago): a.error('give --rate, --before and --chicago, or use --auto')
    p=forecast(o.rate,o.before,o.chicago); call='UP' if p>=P['threshold'] else 'DOWN' if p<=-P['threshold'] else 'NO CLEAR CALL'
    R=lambda x:o.rate*math.exp(x)
    print(f"\nCALL: {call}\nExpected rate: Rs {R(p):.0f} per 10 kg ({R(p)-o.rate:+.0f})\nUsual range:   Rs {R(p+P['band_lo']):.0f} to {R(p+P['band_hi']):.0f} (about 8 days in 10)\nPer carton of {o.kg} kg: {(R(p)-o.rate)*o.kg/10:+.0f} Rs")
    tot=0; policy=False
    for h in o.news:
        s,w=score(h); tot+=s; policy|=abs(s)>=2 and 'duty' in w; print(f'  news {s:+d}  {h}  [{w}]')
    if o.news: print('News mood:', 'pushes up' if tot>0 else 'pushes down' if tot<0 else 'neutral','(information only)')
    if policy: print('WARNING: duty news. The model cannot size this; prices may jump far outside the range.')
    new=not os.path.exists(LOG)
    with open(LOG,'a',newline='') as f:
        w=csv.writer(f); 
        if new: w.writerow(['date','rate','call','expected','chicago_pct'])
        w.writerow([dt.date.today(),o.rate,call,round(R(p)),round(o.chicago,2)])
if __name__=='__main__': main()
