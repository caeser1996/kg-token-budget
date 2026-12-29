"""Factorial evaluation: WHERE to look (dense | graph) x WHAT to send (passage | sentence | triple) at equal token budgets."""
import sys,os,pickle,re,string,json,numpy as np,scipy.sparse as sp
BUD=[128,256,512,1024,2048]
def norm(s):
    s=s.lower();s=''.join(c if c not in string.punctuation else ' ' for c in s);s=re.sub(r'\b(a|an|the)\b',' ',s);return ' '.join(s.split())
def has(a,ctx): return f' {a} ' in f' {ctx} '
class DS:
    def __init__(z,ds):
        d=pickle.load(open(f'work/{ds}.pkl','rb'));z.name=ds;z.__dict__.update(d)
        
        if os.environ.get('PARTIAL'): z.U={u:v for u,v in z.U.items() if os.path.exists(f'work/emb/{ds}_{u}.npy')}
        z.E={u:np.load(f'work/emb/{ds}_{u}.npy') for u in z.U};z.qE=np.load(f'work/emb/{ds}_query.npy')
        z.own={u:np.array(v[1]) for u,v in z.U.items()};z.tk={u:np.array(t) for u,t in z.T.items()}
        z.N=len(z.P);z.by={}
        for u,o in z.own.items():
            r=[[] for _ in range(z.N)]
            for i,p in enumerate(o): r[p].append(i)
            z.by[u]=r
        z.nt={u:[norm(x) for x in v[0]] for u,v in z.U.items()}
        rng=np.random.default_rng(0);p=rng.permutation(len(z.Q));z.dev=np.sort(p[:300]);z.test=np.sort(p[300:])
    def graph(z,kg):
        """entity+passage graph. kg='gpt'/'llama': LLM triples; kg='title': LLM-free title-mention links."""
        N=z.N;id={};r,c,w=[],[],[]
        def e(a):
            a=norm(a);return id.setdefault(a,N+len(id))
        z.tent=None
        if kg=='title':
            for i,(t,_) in enumerate(z.P):
                k=e(re.sub(r'\s*\(.*?\)\s*$','',t));r+=[i];c+=[k];w+=[1]
            mx=max(len(k.split()) for k in id)
            for i,(t,x) in enumerate(z.P):
                ws=norm(x).split();raw=set(norm(m) for m in re.findall(r"[A-Z0-9][\w'’.&-]*(?:\s+(?:of|the|and|de|in|for|von|van)?\s*[A-Z0-9][\w'’.&-]*)*",x))
                got=set()
                for m in raw:
                    mw=m.split()
                    for a in range(len(mw)):
                        for b in range(a+1,min(len(mw),a+mx)+1):
                            k=id.get(' '.join(mw[a:b]))
                            if k is not None and len(' '.join(mw[a:b]))>2: got.add(k)
                for k in got: r.append(i);c.append(k);w.append(1)
        else:
            u='triple_'+kg;own=z.own[u];T=np.zeros((len(own),2),int);men=set()
            for j,(s,_,o) in enumerate(z.tri[kg]):
                a,b=e(s),e(o);T[j]=a,b;r.append(a);c.append(b);w.append(1);men|={(own[j],a),(own[j],b)}
            for p,a in men: r.append(p);c.append(a);w.append(1)
            z.tent=T
        n=N+len(id);A=sp.coo_matrix((w,(r,c)),shape=(n,n)).tocsr();A=A+A.T
        df=np.zeros(n);X=A[:N];df=np.maximum(np.asarray((X>0).sum(0)).ravel(),1);z.df=df
        d=np.asarray(A.sum(0)).ravel();d[d==0]=1
        return (A@sp.diags(1/d)).tocsr().astype('f4')
    def ppr(z,M,kg,damp=.5,kt=5,wp=.05,it=25,qs=None):
        """HippoRAG-2-style: seeds = entities of top-kt triples (or top-passage entities) + all passages weighted by wp."""
        N=z.N;n=M.shape[0];qs=np.arange(len(z.Q)) if qs is None else qs;S=np.zeros((n,len(qs)),'f4')
        for c,q in enumerate(qs):
            ps=z.E['passage']@z.qE[q];mm=(ps-ps.min())/(ps.max()-ps.min())
            if kg=='title':
                top=np.argsort(-ps)[:kt]
                for p in top:
                    for k in M[:,p].indices:
                        if k>=N: S[k,c]+=mm[p]/z.df[k]
            else:
                ts=z.qE[q]@z.E['triple_'+kg].T;top=np.argpartition(-ts,kt)[:kt];cnt={}
                for t in top:
                    for k in z.tent[t]: cnt.setdefault(k,[]).append(ts[t])
                for k,v in cnt.items(): S[k,c]=np.mean(v)/z.df[k]
            S[:N,c]=mm*wp
        S/=S.sum(0,keepdims=True);X=S.copy()
        for _ in range(it): X=damp*(M@X)+(1-damp)*S
        R=np.zeros((len(z.Q),N),'f4');R[qs]=X[:N].T;return R
def zs(x): return (x-x.mean())/(x.std()+1e-9)
def order(z,q,P,u,lam,pool=100):
    """rank units of type u: z(unit sim)+lam*z(passage score), within the top-`pool` passages under P. lam=None: rank passages."""
    top=np.argsort(-P[q])[:pool]
    if u=='passage': return top
    ii=np.concatenate([z.by[u][p] for p in top if z.by[u][p]]).astype(int)
    s=zs(z.E[u][ii]@z.qE[q])+lam*zs(P[q][z.own[u][ii]]);return ii[np.argsort(-s)][:400]
def pack(z,u,ii,B):
    out,t=[],0;seen=set()
    for i in ii:
        c=z.tk[u][i]
        if t+c<=B: out.append(i);t+=c
        if B-t<6: break
    return out,t
def score(z,q,u,out):
    """chain: every hop grounded in its own gold passage. hop: mean over hops. ans: final answer anywhere in context."""
    Q=z.Q[q];g=[]
    for p,a in Q['hops']:
        if z.name=='musique': a=norm(a);g.append(any(z.own[u][i]==p and has(a,z.nt[u][i]) for i in out))
        else: g.append(any(z.own[u][i]==p and (u=='passage' or z.sidx[i]==a) for i in out))
    ctx=' | '.join(z.nt[u][i] for i in out)
    return [float(all(g)),float(np.mean(g)),float(any(has(norm(a),ctx) for a in Q['a'] if norm(a))),len(set(int(z.own[u][i]) for i in out))]
def evalu(z,P,u,lam,qs,B=BUD):
    r=np.zeros((len(qs),len(B),5))
    for a,q in enumerate(qs):
        ii=order(z,q,P,u,lam)
        for b,bb in enumerate(B): o,t=pack(z,u,ii,bb);r[a,b]=score(z,q,u,o)+[t]
    return r
