import json,glob,numpy as np;from collections import defaultdict
D=defaultdict(dict)
for f in glob.glob('work/reader_512_*.jsonl'):
    for l in open(f): r=json.loads(l);D[r['w'],r['u']][r['q']]=(r['em'],r['f1'],r['pt'],*r['s'][:3])
qs=sorted(set.intersection(*[set(v) for v in D.values()]));print('questions complete for all configs',len(qs));rng=np.random.default_rng(0)
A={k:np.array([v[q] for q in qs]) for k,v in D.items()}
for k,a in A.items(): print(k,'EM %.1f F1 %.1f prompt tokens %.0f | chain %.1f'%(a[:,0].mean()*100,a[:,1].mean()*100,a[:,2].mean(),a[:,3].mean()*100))
g='graph-gpt'
for a,b in (((g,'passage'),('dense','passage')),((g,'sentence'),('dense','sentence')),((g,'triple_gpt'),(g,'sentence')),((g,'triple_gpt'),(g,'passage'))):
    for m,i in (('EM',0),('F1',1)):
        d=(A[a]-A[b])[:,i]*100;bs=d[rng.integers(0,len(d),(10000,len(d)))].mean(1);print(a,'-',b,m,'%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(bs,[2.5,97.5])))
# pooled validity check: does covering the chain go with a correct answer?
X=np.concatenate([a for k,a in A.items() if k[0]!='gold']);print('F1 when chain covered %.1f (n=%d), not covered %.1f'%(X[X[:,3]==1,1].mean()*100,(X[:,3]==1).sum(),X[X[:,3]==0,1].mean()*100))
