import json,random
from krillion.data import load_sheets
from krillion.match import SheetMatcher
from krillion.prompts import parse_final_list,list_messages
S=load_sheets();A={'none':{},'india':{}}
for r in map(json.loads,open('results/culture/persona_train253.outputs.jsonl')):
    if r['cond'] not in A: continue
    m=SheetMatcher(S[r['key']].answers);h={}
    for a in parse_final_list(r['text'])[:5]:
        x=m.lookup(a,mode='semi_strict')
        if x: h.setdefault(x[0],x[2])
    if h: A[r['cond']][r['key']]=sorted(h,key=lambda a:-h[a]); A[r['cond']][r['key']+'s']=max(h.values())
n=min(sum(1 for k in A[c] if k[-1]!='s') for c in A)
for c in A:
    K=[k for k in A[c] if k[-1]!='s'];random.Random(0).shuffle(K);K=K[:n]
    with open(f'data/cache/culture/sft_{c}.jsonl','w') as f:
        for k in K: f.write(json.dumps({'messages':list_messages(S[k].prompt)+[dict(role='assistant',content='<answer>\n'+'\n'.join(A[c][k])+'\n</answer>')]})+'\n')
    print(c,len(K),'led by DC+',sum(A[c][k+'s']>=85 for k in K),'answers',sum(len(A[c][k]) for k in K))
