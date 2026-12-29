"""Answer questions with a local LLM under equal budgets. usage: reader.py shard nshards B n"""
import sys,pickle,json,re,os,time;sys.path.insert(0,'code');from run import *;from llama_cpp import Llama;from collections import Counter
sh,ns,B,n=map(int,sys.argv[1:5]);z=DS('musique');R=pickle.load(open('work/res_musique.pkl','rb'))
C=[('dense','passage'),('dense','sentence'),('graph-gpt','passage'),('graph-gpt','sentence'),('graph-gpt','triple_gpt'),('gold','passage')]
qs=np.random.default_rng(1).permutation(R['test'])[:n]
L=Llama('work/gguf/qwen1.5b.gguf',n_ctx=4096,n_threads=int(os.environ.get('TH','2')),n_threads_batch=int(os.environ.get('TH','2')),n_batch=512,verbose=False,seed=0)
SY='Answer the question using only the context. Reply with the shortest possible answer: a name, date, number or short phrase. No explanation.'
def f1(p,g):
    p,g=norm(p).split(),norm(g).split();c=sum((Counter(p)&Counter(g)).values());return 2*c/(len(p)+len(g)) if c else 0.
out=open(f'work/reader_{B}_{sh}.jsonl','a');done={(r['q'],r['w'],r['u']) for r in map(json.loads,open(out.name))};t0=time.time()
for k,q in enumerate(qs):
    if k%ns!=sh: continue
    for w,u in C:
        if (int(q),w,u) in done: continue
        Q=z.Q[q]
        if w=='gold': o=list(dict.fromkeys(p for p,_ in Q['hops']))
        else: o,_=pack(z,u,order(z,q,R['P'][w],u,R['lamb'][(w,u)]),B)
        ctx='\n'.join(z.U[u][0][i] for i in o)
        r=L.create_chat_completion([{'role':'system','content':SY},{'role':'user','content':f"Context:\n{ctx}\n\nQuestion: {Q['q']}\nAnswer:"}],temperature=0,max_tokens=24)
        a=r['choices'][0]['message']['content'].strip().split('\n')[0]
        out.write(json.dumps(dict(q=int(q),w=w,u=u,a=a,em=max(float(norm(a)==norm(g)) for g in Q['a']),f1=max(f1(a,g) for g in Q['a']),pt=r['usage']['prompt_tokens'],s=score(z,q,u,o)))+'\n');out.flush()
print('done',sh,time.time()-t0)
