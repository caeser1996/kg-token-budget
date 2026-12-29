# fidelity ceiling + size, no retrieval involved
import pickle,sys,numpy as np;sys.path.insert(0,'code');from run import norm,has
z=pickle.load(open('work/musique.pkl','rb'));from collections import defaultdict
for u,(tx,ow) in z['U'].items():
    by=defaultdict(list)
    for t,o in zip(tx,ow): by[o].append(norm(t))
    T=np.zeros(len(z['P']));np.add.at(T,np.array(ow),np.array(z['T'][u]))
    if u=='passage': base=T
    one=[];chain=[]
    for q in z['Q']:
        h=[any(has(norm(a),t) for t in by[p]) for p,a in q['hops']];one+=h;chain.append(all(h))
    r=T/base;print(u,'tokens',int(T.sum()),'ratio total %.3f median %.3f frac>1 %.3f'%(T.sum()/base.sum(),np.median(r),(r>1).mean()),'hop-ceiling %.4f chain-ceiling %.4f'%(np.mean(one),np.mean(chain)),'tok/unit %.1f'%np.mean(z['T'][u]))
