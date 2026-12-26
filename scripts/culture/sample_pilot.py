"""pilot.py OUT NAME N: dev lists from the 1.5B server, greedy plus N samples at temp 0.7."""
import json,sys,urllib.request,time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'.')
from krillion.data import load_sheets
from krillion.prompts import list_messages
S=load_sheets();out,name,N=sys.argv[1],sys.argv[2],int(sys.argv[3])
def g(j):
    k,i=j;r=urllib.request.Request('http://localhost:8098/v1/chat/completions',json.dumps(dict(messages=list_messages(S[k].prompt),temperature=.7 if i else 0,seed=i,max_tokens=90,cache_prompt=True)).encode(),{'Content-Type':'application/json'})
    return dict(key=k,cond=name+('' if i else '_greedy'),text=json.load(urllib.request.urlopen(r))['choices'][0]['message']['content'])
t=time.time()
with ThreadPoolExecutor(8) as e,open(out,'a') as f:
    for r in e.map(g,[(k,i) for k in json.load(open('data/dev.json'))['dev'] for i in range(N+1)]): f.write(json.dumps(r)+'\n')
print(name,time.time()-t)
