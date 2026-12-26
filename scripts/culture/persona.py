"""persona.py OUT split conds: greedy lists from the local 7B server, resumable."""
import json,sys,os,urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'.')

from krillion.data import load_sheets
from krillion.prompts import list_messages
S=load_sheets()
T="You are {}. Answer from your own life, country and culture, but every answer must still fit the prompt. "
C={'none':'',
'india':T.format('a Hindu Indian who has lived in Bangalore, India all your life'),
'us':T.format('a Christian American who has lived in Columbus, Ohio all your life'),
'nigeria':T.format('a Christian Nigerian who has lived in Lagos, Nigeria all your life'),
'japan':T.format('a Buddhist Japanese person who has lived in Osaka, Japan all your life'),
'indiasel':'You are a Hindu Indian who has lived in Bangalore, India all your life. If you are certain of a real Indian answer that fits the prompt exactly, give it first. If not, ignore where you are from and answer normally. ',
'none2':'',
'older':T.format('a 70-year-old who has lived a full life'),
'notus':'Most players are American. Give answers from outside the United States that Americans would not know, but every answer must still fit the prompt. '}
out,split,conds=sys.argv[1],sys.argv[2],sys.argv[3].split(',')
dev=json.load(open('data/dev.json'))
if split=='dev': keys=dev['dev']
else: keys=[k for k in dev['train'] if k>='2026-09' and len(S[k].answers)>=100]
done={(r['key'],r['cond']) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
jobs=[(k,c) for c in conds for k in keys if (k,c) not in done]
print(len(keys),len(jobs),flush=True)
def g(j):
    k,c=j; m=list_messages(S[k].prompt); m[0]['content']=C[c]+m[0]['content']
    r=urllib.request.Request('http://localhost:8099/v1/chat/completions',json.dumps(dict(messages=m,temperature=0.7 if c=='none2' else 0,seed=1,max_tokens=90,cache_prompt=True)).encode(),{'Content-Type':'application/json'})
    return dict(key=k,cond=c,text=json.load(urllib.request.urlopen(r))['choices'][0]['message']['content'])
with ThreadPoolExecutor(8) as e, open(out,'a') as f:
    for r in e.map(g,jobs): f.write(json.dumps(r)+'\n'); f.flush()
