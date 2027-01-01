"""Scores a headline for edible-oil price direction: + = pushes price up, - = down, 0 = no clear effect.
Rules were written from market logic (not fitted to prices), so they can't memorise the past."""
import re
U=r'(?:rais\w*|hik\w*|increas\w*)'; D=r'(?:cut\w*|slash\w*|reduc\w*|lower\w*|scrap\w*)'
TAX=r'(?:import\s+)?(?:dut(?:y|ies)|tax(?:es)?)'
UPW=r'(?:ris\w*|rose|surg\w*|jump\w*|firm\w*|climb\w*|rall(?:y|ies)|gain\w*|spiral|spik\w*|higher|up|extend\w* gains|dearer|bullish)'
DNW=r'(?:fall\w*|fell|drop\w*|slip\w*|eas(?:e|es|ed)|soften\w*|weak\w*|declin\w*|slump\w*|lower|down|inch\w* lower)'
OIL=r'(?:edible|cooking|palm|soy\w*|sunflower|vegetable|veg)[\w\s-]*?(?:oils?|oil rates|futures)?'
SKIP=r'\b(results|profit|turnover|revenue|acquir\w*|brand|packaging|packing|pack sizes?|survey|health|rubber|activities of port)\b'
RULES=[ # (pattern, score, reason)
 (rf'\b(?:seek\w*|urge\w*|weigh\w*|demand\w*|mull\w*)\b.*(?:{TAX}).*{U}|\b(?:seek\w*|urge\w*|weigh\w*|mull\w*)\b.*{U}.*{TAX}',1,'duty rise being discussed'),
 (rf'{U}\s+(?:\w+\s+){{0,3}}{TAX}|{TAX}\s+(?:\w+\s+)?{U}',3,'import duty raised'),
 (rf'{D}\s+(?:\w+\s+){{0,3}}{TAX}|{TAX}\s+{D}',-3,'import duty cut'),
 (r'low tax .*import|lower duty on edible',-1,'low duty continues'),
 (r'cancel\w*.*imports?',2,'imports cancelled'),
 (r'rupee (?:slump|fall|weak|record low)\w*',1,'weak rupee'),
 (r'(?:asks?|must|directs?).*(?:cut|pass)|cut edible oils? mrp',-1,'government pushing prices down'),
 (r'stock (?:limit|holding)',-2,'stock limits'),
 (r'stocks? (?:fall|drop|hit)\w*.*low|depleting inventor|lower stock|inventories seen falling',2,'low stocks'),
 (r'el ni[nñ]o|drought|tighter suppl|supply (?:fear|worr|tight)',2,'supply risk'),
 (r'good supply|ample|glut|carryover stocks|sufficient stock',-1,'comfortable supply'),
 (r'demand (?:to take hit|dips?|falls?|weak)',-1,'weak demand'),
 (r'festive demand|strong demand|robust',1,'strong demand'),
 (rf'imports? (?:\w+\s+){{0,5}}(?:dwindl\w*|dip\w*|{DNW})|imports hit .*low',1,'imports down'),
 (rf'imports? (?:\w+\s+){{0,5}}(?:grow\w*|hit record|hit .*high|{UPW})|lift.*imports',-1,'imports up'),
 (r'prices? may not rise',-1,'prices not expected to rise'),
 (rf'(?:global )?prices? (?:\w+\s+)?{DNW}|prices .*may fall',-2,'prices falling'),
 (rf'(?:prices?|rates?) (?:\w+\s+)?{UPW}|rise in price|rising prices',2,'prices rising'),
 (rf'(?<!oil )palm(?: oil)? .*?\b(?:{UPW}|high)\b',1,'palm oil rising'),
 (rf'(?<!oil )palm(?: oil)? .*?\b(?:{DNW})\b',-1,'palm oil falling'),
]
def score(h):
    t=h.lower()
    if re.search(SKIP,t): return 0,'not about price'
    tot,why,used=0,[],set()
    for p,s,r in RULES:
        fam=r.split()[0]
        if re.search(p,t):
            if fam in used: continue      # only the first matching rule of each family
            used.add(fam); 
            if fam=='duty': used.add('import')
            tot+=s; why.append(r)
    return max(-3,min(3,tot)),', '.join(why) or 'no clear effect'
