"""Scores current-model extraction and reading. Written before any output was seen."""
import sys,glob;sys.path.insert(0,'code');from run import *;from units import ntok;from collections import Counter
z=pickle.load(open('work/musique.pkl','rb'));K=json.load(open('work/key/key.json'));Q=z['Q'];rng=np.random.default_rng(0)
def ci(d): b=d[rng.integers(0,len(d),(10000,len(d)))].mean(1)*100;return '%.1f [%.1f, %.1f]'%(d.mean()*100,*np.percentile(b,[2.5,97.5]))
S={u:{} for u in z['U']}
for u,(tx,ow) in z['U'].items():
    for t,o in zip(tx,ow): S[u].setdefault(o,[]).append(t)
for m in ('haiku','sonnet','opus'):
    f=glob.glob(f'agents/out/extract_{m}_*.jsonl')
    if len(f)<2: continue
    d={}
    for r in (json.loads(l) for g in f for l in open(g) if l.strip()): d[K['passages'][int(r['id'][1:])]]=[' '.join(str(a).strip() for a in t) for t in r['triples']]
    print(m,'passages',len(d),'of',len(K['passages']));S[m]=d
base=sum(ntok([t for p in K['passages'] for t in S['passage'][p]]));res={}
for u,d in S.items():
    H=[[any(has(norm(a),norm(t)) for t in d.get(p,[])) for p,a in Q[q]['hops']] for q in K['q40']]
    h=np.array([x for y in H for x in y],float);c=np.array([all(y) for y in H],float);T=sum(ntok([t for p in K['passages'] for t in d.get(p,[])]));res[u]=(h,c)
    print(f'{u:14s} tokens {T} rel {T/base:.2f} units/passage {np.mean([len(d.get(p,[])) for p in K["passages"]]):.1f} hops {ci(h)} (n={len(h)}) chains {ci(c)} (n={len(c)})')
def f1(p,g):
    p,g=norm(p).split(),norm(g).split();c=sum((Counter(p)&Counter(g)).values());return 2*c/(len(p)+len(g)) if c else 0.
A={}
for n,k in K['names'].items():
    f=f'agents/out/read_{n}.jsonl'
    if not os.path.exists(f): continue
    r={x['id']:str(x['answer']) for x in map(json.loads,filter(str.strip,open(f)))};miss=100-len(r)
    A[tuple(k)]=np.array([[max(float(norm(r.get(f'Q{i:03d}',''))==norm(g)) for g in Q[q]['a']),max(f1(r.get(f'Q{i:03d}',''),g) for g in Q[q]['a'])] for i,q in enumerate(K['qs'])]);print(k,'missing',miss,'EM',ci(A[tuple(k)][:,0]),'F1',ci(A[tuple(k)][:,1]))
g='graph-gpt'
for a,b in (((g,'passage'),('dense','passage')),((g,'sentence'),('dense','sentence')),((g,'triple_gpt'),(g,'sentence')),((g,'triple_gpt'),(g,'passage'))):
    if a in A and b in A: print(a,'-',b,'EM',ci((A[a]-A[b])[:,0]),'F1',ci((A[a]-A[b])[:,1]))
