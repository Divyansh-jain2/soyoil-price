"""Collects dated edible oil headlines from GDELT (gdeltproject.org), an open news database, into data/news_gdelt.csv.
Run: python collect_news.py            (continues from the last day collected; a full run from 2023 reads about 36 GB)
Each GDELT daily file covers one UTC day, which ends at 5:30 in the morning in India the next day.
The headline is the wording inside the story's web link, so it can differ a little from the printed headline.
`date` is the day GDELT first saw the story. Stories whose link has no wording are skipped."""
import csv,datetime as dt,io,os,re,sys,time,zipfile
from concurrent.futures import ProcessPoolExecutor
from urllib.parse import urlsplit,unquote
import requests
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'data','news_gdelt.csv'); DONE=os.path.join(HERE,'data','news_gdelt_days.csv')
URL='https://storage.googleapis.com/data.gdeltproject.org/gkg/{:%Y%m%d}.gkg.csv.zip'; START=dt.date(2023,1,1)
OIL=r'(?:edible|cooking|palm|soya?|soya?beans?|sunflower|mustard|rapeseed|groundnut|vegetable|veg)'
KEY=re.compile(rf'(?i)\b{OIL}[-_]?oils?\b|\bsoyoil\b|\boil-?seeds?\b|\bedible-oils?\b|\bpalm-(?:\w+-){{0,3}}(?:futures|ringgit|higher|lower|ends|closes|settles|rises|falls|gains|slips|drops|stocks|inventor\w+)\b')
LINK=re.compile(r'https?://[^\s<>]+')
def headline(u):
    "longest worded part of the link, cleaned"
    parts=[re.sub(r'\.\w{2,5}$','',unquote(p)) for p in urlsplit(u).path.split('/')]; p=max(parts,key=lambda x:len(re.findall(r'[A-Za-z]{2,}',x)),default='')
    w=[x for x in re.split(r'[-_+\s]+',p) if x]
    while w and re.fullmatch(r'[\dA-Fa-f]*\d{4,}[\dA-Fa-f]*|\d|ar\w*\d+|a?\d{5,}',w[-1]): w.pop()
    w=[re.sub(r'(?<=[a-z])\d{8,}$','',x) for x in w]
    return ' '.join(w) if len(w)>=4 else ''
def day(d):
    for k in range(4):
        try:
            r=requests.get(URL.format(d),timeout=90)
            if r.status_code==404: return d,None
            r.raise_for_status(); z=zipfile.ZipFile(io.BytesIO(r.content)); t=z.read(z.namelist()[0]).decode('utf8','ignore'); break
        except (requests.RequestException,zipfile.BadZipFile) as e:
            if k==3: return d,f'error {type(e).__name__}'
            time.sleep(2**k)
    out={}
    for m in KEY.finditer(t):                       # only look at links around a match: much faster than all links
        a=max(t.rfind(c,0,m.start()) for c in '\t\n>')+1; l=LINK.match(t,a)
        if l and l.end()>=m.end():
            h=headline(l[0])
            if h and KEY.search(h.replace(' ','-')): out.setdefault(h.lower(),(h,l[0]))
    return d,list(out.values())
def main():
    seen=set(); done={}
    if os.path.exists(DONE):
        done={r['date']:r['stories'] for r in csv.DictReader(open(DONE)) if not r['stories'].startswith('error')}
        seen={r['headline'].lower() for r in csv.DictReader(open(OUT))}
    last=dt.datetime.now(dt.timezone.utc).date(); todo=[START+dt.timedelta(k) for k in range((last-START).days)]; todo=[d for d in todo if str(d) not in done]
    new=not os.path.exists(OUT)
    with open(OUT,'a',newline='') as f, open(DONE,'a',newline='') as g, ProcessPoolExecutor(min(6,os.cpu_count() or 2)) as ex:
        w=csv.writer(f,lineterminator='\n'); v=csv.writer(g,lineterminator='\n')
        if new: w.writerow(['date','headline','site','link']); v.writerow(['date','stories'])
        for i,(d,x) in enumerate(ex.map(day,todo)):     # in date order, so the first sighting is the one kept
            if x is None or isinstance(x,str): v.writerow([d,x or 'no file']); continue
            n=0
            for h,u in sorted(x):
                if h.lower() in seen: continue
                seen.add(h.lower()); w.writerow([d,h,urlsplit(u).netloc.removeprefix('www.'),u]); n+=1
            v.writerow([d,n]); 
            if i%50==0: print(d,n,len(seen),flush=True); f.flush(); g.flush()
    print('done',len(seen),'stories')
if __name__=='__main__': main()
