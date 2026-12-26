"""train.py DATA OUT STEPS: LoRA on Qwen2.5-1.5B-Instruct (CPU, bf16). Same settings and seed for every arm."""
import json,sys,time,random,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import LoraConfig,get_peft_model
data,out,steps=sys.argv[1],sys.argv[2],int(sys.argv[3])
torch.set_num_threads(4);torch.manual_seed(0);random.seed(0)
tok=AutoTokenizer.from_pretrained('data/cache/culture/q15hf');m=AutoModelForCausalLM.from_pretrained('data/cache/culture/q15hf',dtype=torch.bfloat16)
m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
for p in m.parameters():
    if p.requires_grad: p.data=p.data.float()
ex=[]
for l in open(data):
    ms=json.loads(l)['messages'];a=tok.apply_chat_template(ms[:-1],tokenize=False,add_generation_prompt=True)
    x=tok(a)['input_ids'];y=tok(ms[-1]['content']+'<|im_end|>')['input_ids'];ex.append((x+y,[-100]*len(x)+y))
opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-4,weight_decay=0.0)
order=[];t=time.time();tot=0
for s in range(1,steps+1):
    while len(order)<8: b=list(range(len(ex)));random.shuffle(b);order+=b
    b=[ex[order.pop(0)] for _ in range(8)];n=max(len(x) for x,_ in b)
    ids=torch.tensor([x+[tok.pad_token_id]*(n-len(x)) for x,_ in b]);lab=torch.tensor([y+[-100]*(n-len(y)) for _,y in b])
    att=torch.tensor([[1]*len(x)+[0]*(n-len(x)) for x,_ in b])
    with torch.autocast('cpu',torch.bfloat16): loss=m(input_ids=ids,attention_mask=att,labels=lab).loss
    loss.backward();opt.step();opt.zero_grad();tot+=loss.item()
    if s%10==0: print(s,round(tot/10,3),round((time.time()-t)/s,2),'s/step',flush=True);tot=0
m.save_pretrained(out)
