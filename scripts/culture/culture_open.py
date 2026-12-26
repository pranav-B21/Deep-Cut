import json,numpy as np
from krillion.data import load_sheets
from krillion.match import SheetMatcher
from krillion.prompts import parse_final_list
S=load_sheets();d=json.load(open('data/dev.json'))
K=[k for k in d['train'] if k>='2026-09' and len(S[k].answers)>=100]
O=[1,20,29,30,32,34,55,58,61,64,69,71,72,74,111,113,120,123,129,130,131,142,150,156,158,161,177,182,192,200,201,208,212,218,220,223,227,230,233,239,240,245,54,174,175,178,132,126,231,49,190,108,180,183,59,104,159,196,173,137,167,83,248,110,149,12]
op={K[i] for i in O}
def h(r,m): 
    v=[(m.lookup(a,mode='semi_strict') or (0,0,0))[2] for a in list(dict.fromkeys(parse_final_list(r)))[:5]];return v or [0]
D={}
for r in map(json.loads,open('results/culture/persona_train253.outputs.jsonl')): D.setdefault(r['key'],{})[r['cond']]=r['text']
rng=np.random.default_rng(0);X={}
for k in K: m=SheetMatcher(S[k].answers);X[k]={c:h(t,m) for c,t in D[k].items()}
for name,ks in(('culture-open',[k for k in K if k in op]),('other',[k for k in K if k not in op])):
    print(name,len(ks))
    for c in('india','older'):
        for lab,f in(('valid1',lambda v:100*(v[0]>0)),('dc1',lambda v:100*(v[0]>=85)),('pts',lambda v:v[0])):
            a=np.array([f(X[k]['none']) for k in ks]);b=np.array([f(X[k][c]) for k in ks]);e=(b-a);bs=e[rng.integers(len(ks),size=(5000,len(ks)))].mean(1)
            print('  ',c,lab,f"{a.mean():.1f}->{b.mean():.1f} {e.mean():+.1f}",np.round(np.percentile(bs,[2.5,97.5]),1))
    n=np.array([max(X[k]['none'])>=85 for k in ks]);i=np.array([max(X[k]['india'])>=85 for k in ks]);print('   any DC in list: normal',n.mean().round(3),'india',i.mean().round(3),'either',(n|i).mean().round(3),'india only',(i&~n).mean().round(3))
    if name[0]=='c':
        for k in ks:
            t=[a for a in parse_final_list(D[k]['india'])[:5]]
            print('     ',S[k].prompt[5:50],'|',X[k]['none'],'|',', '.join(f'{a[:28]}={s}' for a,s in zip(t,X[k]['india'])))
