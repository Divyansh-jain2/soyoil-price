"""Reads one headline at a time. A small open language model (Qwen), running on this computer, says WHAT HAPPENED
(one of the events below). Fixed market logic then says what that means for edible oil prices in India.
The model sees only the headline: no dates, no prices. score runs from -1 (pushes price down) to +1 (pushes price up)."""
import os
MODEL=os.environ.get('READER','Qwen/Qwen3-4B')
EVENTS={ # letter: (effect on price in India, plain name, description for the model)
'A':(1,'market prices up','vegetable oil or oilseed market prices or futures (palm, soyoil, sunflower, canola) rose, gained, closed higher, or are forecast to rise'),
'B':(-1,'market prices down','vegetable oil or oilseed market prices or futures fell, slipped, closed lower, or are forecast to fall'),
'C':(1,'India raises import duty','India raises, reimposes or plans to raise import duty or tax on edible oils, or ends a duty-free import quota'),
'D':(-1,'India cuts import duty','India cuts import duty or tax on edible oils, keeps it low, or allows duty-free import'),
'E':(1,'stocks or output down','palm oil or oilseed stocks, inventories, output or sowing fell or are low, drought or poor weather for crops'),
'F':(-1,'stocks or output up','palm oil or oilseed stocks, inventories, output or crop rose or are high'),
'G':(1,"India's imports down","India's edible oil imports fell or will fall, or buyers cancel imports"),
'H':(-1,"India's imports up","India's edible oil imports rose or will rise, or cheap imports hurt local processors"),
'I':(1,'exporters restrict supply','Indonesia, Malaysia, Thailand, Ukraine or Argentina restrict or tax oil exports, or use more palm oil for biodiesel'),
'J':(-1,'exporters sell more','an exporting country cuts export tax, lifts an export ban, or exports more oil or oilseeds'),
'K':(1,'strong demand','demand for vegetable oil is strong or rising'),
'L':(-1,'weak demand','demand for vegetable oil is weak or falling, or palm oil exports fall because buyers stay away'),
'M':(-1,'Indian government or industry pushes prices down','Indian government or industry body asks companies to cut edible oil prices, or sets stock limits'),
'N':(0,'no effect on price','anything else: company news, products, health, crime, environment, conferences, market research reports, shop prices in other countries')}
GUIDE="""You sort news headlines about edible oils. Say what happened, by choosing one letter.
"""+'\n'.join(f'{k}: {v[2]}' for k,v in EVENTS.items())+"""
Read carefully who does what, and whether something rose or fell. Answer with one letter."""
SHOTS=[('palm oil ends lower on weak exports','B'),('government hikes import duty on crude edible oils','C'),('health benefits of mustard oil','N'),('malaysia palm oil inventories climb to 18 month high','F'),('palm gains as dalian rivals firm','A'),
 ('palm oil stockpile shrinks as production slides','E'),('sunflower oil market size report 2030','N'),('india soyoil imports plunge to 2 year low','G'),('centre slashes customs duty on refined palm oil','D'),('indonesia to raise biodiesel blend to 40 percent','I'),
 ('company launches new cooking oil brand','N'),('india palm oil imports surge before festivals','H'),('govt tells edible oil firms to pass on lower prices','M'),('indonesia cuts palm oil export levy','J'),('edible oil prices raised in bangladesh','N'),('ice canola futures weekly review canola ends lower','B'),('govt reduces customs duty on pulses and edible oils to fight inflation','D')]
SIGN={k:v[0] for k,v in EVENTS.items()}
class Reader:
    def __init__(s,model=MODEL,threads=None):
        import torch; from transformers import AutoTokenizer,AutoModelForCausalLM
        s.t=torch; torch.set_num_threads(threads or os.cpu_count() or 4); s.tok=AutoTokenizer.from_pretrained(model); s.m=AutoModelForCausalLM.from_pretrained(model,dtype=torch.bfloat16).eval()
        if torch.cuda.is_available(): s.m.cuda()
        else:                                     # keep the weights in memory, not re-read from disk (much faster on a 16 GB computer)
            for p in s.m.parameters(): p.data=p.data.clone()
        msg=[{'role':'system','content':GUIDE}]+[x for h,a in SHOTS for x in({'role':'user','content':h},{'role':'assistant','content':a})]+[{'role':'user','content':'@@@'}]
        try: p=s.tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        except TypeError: p=s.tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        s.pre,s.post=p.split('@@@'); s.ids=[s.tok.encode(w,add_special_tokens=False)[0] for w in EVENTS]; assert len(set(s.ids))==len(EVENTS)
        s.P=s.tok(s.pre,return_tensors='pt',add_special_tokens=False).input_ids.to(s.m.device)
    def read(s,heads,batch=8,progress=None):
        "for each headline: (score, event letter, how sure the model is)"
        t=s.t; out=[None]*len(heads); order=sorted(range(len(heads)),key=lambda i:len(heads[i])); import copy
        with t.inference_mode():
            base=s.m(s.P,use_cache=True).past_key_values
            for b in range(0,len(order),batch):
                ix=order[b:b+batch]; E=[s.tok.encode(heads[i][:200]+s.post,add_special_tokens=False) for i in ix]; L=max(map(len,E))
                c=None; x=t.tensor([e+[s.tok.pad_token_id]*(L-len(e)) for e in E],device=s.m.device); c=copy.deepcopy(base); c.batch_repeat_interleave(len(ix))
                mask=t.cat([t.ones(len(ix),s.P.shape[1],dtype=t.long),t.tensor([[1]*len(e)+[0]*(L-len(e)) for e in E])],1).to(s.m.device)
                lg=s.m(x,past_key_values=c,attention_mask=mask,use_cache=True,logits_to_keep=max(len(e) for e in E)-min(len(e) for e in E)+1).logits; off=L-lg.shape[1]
                for j,i in enumerate(ix):
                    p=t.softmax(lg[j,len(E[j])-1-off,s.ids].float(),0).tolist(); k=max(range(len(p)),key=p.__getitem__); out[i]=(sum(q*v for q,v in zip(p,SIGN.values())),list(EVENTS)[k],p[k])
                if progress and b//batch%20==0: progress(b+len(ix),len(heads))
        return out

# ---------- read everything collected so far and keep the answers ----------
import re,csv
HERE=os.path.dirname(os.path.abspath(__file__)); NEWS=os.path.join(HERE,'data','news_gdelt.csv'); OUT=os.path.join(HERE,'data','news_read.csv')
OILS=re.compile(r'(?i)palm|edible|soyoil|soy\w* oil|sunflower|vegoil|mustard|oilseed|vegetable oil|canola')
MOVES=re.compile(r'(?i)price|dut(?:y|ies)|tax|tariff|import|export|stock|inventor|futures|ends|closes|higher|lower|ris|rose|fall|fell|gain|slip|drop|surge|jump|demand|suppl|output|production|biodiesel|india|up\b|down\b')
def relevant(h): return bool(OILS.search(h) and MOVES.search(h))
def read_new(progress=None):
    "reads headlines not read before; answers go to data/news_read.csv"
    rows=[r for r in csv.DictReader(open(NEWS)) if relevant(r['headline'])]; done=set()
    if os.path.exists(OUT): done={(r['date'],r['headline']) for r in csv.DictReader(open(OUT))}
    todo=[r for r in rows if (r['date'],r['headline']) not in done]
    if not todo: return 0
    R=Reader(); new=not os.path.exists(OUT)
    with open(OUT,'a',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        if new: w.writerow(['date','headline','event','score','sure'])
        for k in range(0,len(todo),320):
            b=todo[k:k+320]
            for r,(s,e,p) in zip(b,R.read([r['headline'] for r in b])): w.writerow([r['date'],r['headline'],e,round(s,3),round(p,3)])
            f.flush()
            if progress: progress(k+len(b),len(todo))
    return len(todo)
if __name__=='__main__': print('read',read_new(lambda a,b:print(a,'of',b,flush=True)),'headlines')
