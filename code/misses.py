"""List every hop answer not found verbatim in each extractor's triples, with the closest triples by token overlap, for manual coding; paired tests against GPT-4o-mini."""
import sys,json,glob,pickle;sys.path.insert(0,'code');from run import norm,has;import numpy as np
z=pickle.load(open('work/musique.pkl','rb'));K=json.load(open('work/key/key.json'));S={}
for u in ('triple_gpt','triple_llama'):
    S[u]={}
    for t,o in zip(*z['U'][u]): S[u].setdefault(o,[]).append(t)
for m in ('haiku','sonnet','opus'):
    S[m]={}
    for g in glob.glob(f'agents/out/extract_{m}_*.jsonl'):
        for l in open(g): r=json.loads(l);S[m][K['passages'][int(r['id'][1:])]]=[' '.join(map(str,t)) for t in r['triples']]
rng=np.random.default_rng(0);ok={u:[[any(has(norm(a),norm(t)) for t in d[p]) for p,a in z['Q'][q]['hops']] for q in K['q40']] for u,d in S.items()}
for u in ('triple_llama','haiku','sonnet','opus'):
    for n,f in (('chain',lambda y:float(all(y))),('hop',lambda y:float(np.mean(y)))):
        d=np.array([f(a)-f(b) for a,b in zip(ok[u],ok['triple_gpt'])])*100;b=d[rng.integers(0,40,(10000,40))].mean(1);print(u,'- gpt',n,'%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(b,[2.5,97.5])))
for u,d in S.items():
    print('\n##',u);seen=set()
    for q in K['q40']:
        for p,a in z['Q'][q]['hops']:
            if (p,a) in seen or any(has(norm(a),norm(t)) for t in d[p]): continue
            seen.add((p,a));w=set(norm(a).split());c=sorted(d[p],key=lambda t:-len(w&set(norm(t).split())))[:2];print('-',a,'|',z['P'][p][0],'=>',c)
