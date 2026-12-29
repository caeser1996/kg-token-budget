"""Blinded inputs for current models. (a) extraction: gold passages of 40 test questions, shuffled. (b) reading: 100 test questions, one file per configuration."""
import sys;sys.path.insert(0,'code');from run import *
os.environ['PARTIAL']='x';z=DS('musique');R=pickle.load(open('work/res_musique.pkl','rb'))
qs=[int(q) for q in np.random.default_rng(1).permutation(R['test'])]       # same order as reader.py, so the 100 are a subset of its 200
rng=np.random.default_rng(2);Q40=qs[:40];P=sorted({p for q in Q40 for p,_ in z.Q[q]['hops']});P=[int(p) for p in rng.permutation(P)]
h=(len(P)+1)//2
for c in (0,1):
    with open(f'agents/in/extract_{c}.txt','w') as f:
        for i,p in enumerate(P):
            if i//h==c: f.write(f'### P{i:03d}\nTitle: {z.P[p][0]}\n{z.P[p][1]}\n\n')
C=[('dense','passage'),('dense','sentence'),('graph-gpt','passage'),('graph-gpt','sentence'),('graph-gpt','triple_gpt'),('none','none')]
names={}
for n,(w,u) in zip(rng.permutation(['k1','k2','k3','k4','k5','k6']),C):
    names[str(n)]=(w,u)
    for c in (0,1):
        with open(f'agents/in/read_{n}_{c}.txt','w') as f:
            for i,q in enumerate(qs[:100]):
                if i//50!=c: continue
                f.write(f'### Q{i:03d}\nQuestion: {z.Q[q]["q"]}\n')
                if w!='none':
                    o,_=pack(z,u,order(z,q,R['P'][w],u,R['lamb'][w,u]),512);f.write('Context:\n'+'\n'.join(z.U[u][0][i] for i in o)+'\n')
                f.write('\n')
json.dump(dict(q40=Q40,passages=P,qs=qs[:100],names=names),open('work/key/key.json','w'));print(len(P),names)
