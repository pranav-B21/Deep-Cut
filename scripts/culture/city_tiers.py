import json,collections,math,numpy as np
import geonamescache
from krillion.data import load_sheets
from krillion.match import normalize
from krillion.daily import load_daily
S=load_sheets()
G=collections.defaultdict(list)
for c in geonamescache.GeonamesCache(min_city_population=15000).get_cities().values():
    G[normalize(c['name'])].append((c['population'],c['countrycode']))
def big(a):
    h=G.get(normalize(a)); return max(h) if h else None
HI={'deepcut','krillion'}
print('A. official tiers: share Deep Cut+ by country, all cities matched (largest namesake)')
for k in ['2026-09-24#1','2026-09-08#1','2026-10-07#5','2026-10-13#6','2026-09-11#1','2026-11-04#6','2026-09-26#7']:
    s=S[k]; by=collections.defaultdict(list)
    for a,(t,_) in s.answers.items():
        b=big(a)
        if b: by[b[1]].append((t in HI,b[0]))
    al=[t in HI for t,_ in s.answers.values()]
    print(k,s.prompt,len(al),f"DC+ {np.mean(al):.0%}")
    for c,v in sorted(by.items(),key=lambda x:-len(x[1]))[:9]:
        if len(v)>=5: print('   ',c,len(v),f"{np.mean([x[0] for x in v]):.0%}",'median pop',int(np.median([x[1] for x in v])))
print('B. 1-10M sheet by region and size band')
P=load_daily('data/raw/krillion-answers.jsonl.gz',json.load(open('data/splits.json'))['train'])
print('C. players in December, city prompts: submission share by country')
for k in ['2026-12-05#2','2026-12-17#3','2026-12-10#2','2026-12-03#6','2026-12-01#4']:
    p=P[k];tot=sum(p.counts.values());sub=collections.Counter();un=collections.Counter();n=collections.Counter()
    for a,m in p.counts.items():
        b=big(a); c=b[1] if b else '??'
        sub[c]+=m; n[c]+=1
        if m/tot<.005: un[c]+=m
    print(p.prompt,tot)
    for c,m in sub.most_common(12): print('   ',c,f"share {m/tot:.1%} answers {n[c]} uncommon-given-origin {un[c]/m:.0%}")
