"""score.py FILE BASE: first-answer metrics per condition with paired bootstrap against BASE (resampling prompts)."""
import json,sys,collections,numpy as np
from krillion.data import load_sheets
from krillion.match import SheetMatcher
from krillion.prompts import parse_final_list
S=load_sheets();M={}
R=collections.defaultdict(lambda:collections.defaultdict(list))
for r in map(json.loads,open(sys.argv[1])):
    k=r['key'];M.setdefault(k,SheetMatcher(S[k].answers));g=list(dict.fromkeys(parse_final_list(r['text'])))[:5]
    h=[(M[k].lookup(a,mode='semi_strict') or (0,0,0))[2] for a in g] or [0]
    R[r['cond']][k].append((h[0]>0,h[0]>=85,h[0],max(h)>=85,next((x for x in h if x),0),h[0]==0 and len(h)>1))
b=R[sys.argv[2]];rng=np.random.default_rng(0);N=['valid1','dc1','pts1','best5_dc','retry_pts']
print('cond n',N)
for c,v in R.items():
    K=[k for k in v if k in b];x=np.array([np.mean(v[k],0) for k in K])[:,:5];y=np.array([np.mean(b[k],0) for k in K])[:,:5];d=x-y
    I=rng.integers(len(K),size=(5000,len(K)));lo,hi=np.percentile(d[I].mean(1),[2.5,97.5],0);s=np.array([100,100,1,100,1])
    print(f"{c:9}",len(K),' '.join(f"{n} {a:.1f} ({e:+.1f} [{l:+.1f},{u:+.1f}])" for n,a,e,l,u in zip(N,x.mean(0)*s,d.mean(0)*s,lo*s,hi*s)))
