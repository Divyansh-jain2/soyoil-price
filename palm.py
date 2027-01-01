"""Malaysian palm oil: daily futures settlement (ringgit per tonne) published by the Malaysian Palm Oil Council, courtesy of Bursa Malaysia.
The page shows the last 10 trading days only, so each run adds the new ones to data/palm.csv. Run: python palm.py"""
import csv,datetime as dt,os,re
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','palm.csv'); URL='https://www.mpoc.org.my/market-insight/daily-palm-oil-prices/'
def saved(): return {dt.date.fromisoformat(r['date']):float(r['settlement_rm']) for r in csv.DictReader(open(OUT))} if os.path.exists(OUT) else {}
def parse(html):
    return {dt.datetime.strptime(d,'%d %b %y').date():float(v.replace(',','')) for d,v in re.findall(r'<td[^>]*>\s*(\d{1,2} [A-Z][a-z]{2} \d{2})\s*</td>\s*<td[^>]*>\s*([\d,]{4,6}(?:\.\d+)?)\s*</td>',html)}
def update():
    import requests; r=requests.get(URL,timeout=60); r.raise_for_status(); new=parse(r.text); old=saved()
    if not new: raise ValueError('could not read the palm oil table')
    for d,v in new.items():
        if d in old and old[d]!=v: print(f'NOTE: palm price for {d} changed from {old[d]:g} to {v:g}; file left unchanged.')
    al={**new,**old}
    with open(OUT,'w',newline='') as f: w=csv.writer(f,lineterminator='\n'); w.writerow(['date','settlement_rm']); w.writerows([d,f'{al[d]:g}'] for d in sorted(al))
    return al
if __name__=='__main__':
    for d,v in sorted(update().items())[-10:]: print(d,f'{v:g}')
