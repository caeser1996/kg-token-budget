import sys,numpy as np,pickle,time;sys.path.insert(0,'code');import run
ds=sys.argv[1];d=pickle.load(open(f'work/{ds}.pkl','rb'));rng=np.random.default_rng(0);L=np.load
def fake(f):
    u=f.split(ds+'_')[1][:-4];n=1000 if u=='query' else len(d['U'][u][0]);x=rng.normal(size=(n,384)).astype('f4');return x/np.linalg.norm(x,axis=1,keepdims=True)
np.load=fake;z=run.DS(ds);np.load=L;z.Q=z.Q[:40];z.qE=z.qE[:40];kg=sys.argv[2];t=time.time();M=z.graph(kg);print(ds,kg,'nodes',M.shape,'nnz',M.nnz,round(time.time()-t,1))
if kg=='title': print('links/passage',np.mean(np.diff(M[:z.N].indptr)))
t=time.time();X=z.ppr(M,kg);print('ppr',X.shape,np.isfinite(X).all(),X.sum(1)[:3],round(time.time()-t,1))
G=np.zeros((40,z.N),'f4')           # oracle scores must give near-perfect chain at big budget
for q in range(40):
    for p,_ in z.Q[q]['hops']: G[q,p]=1
for u in z.U:
    t=time.time();r=run.evalu(z,G,u,0 if u=='passage' else 4,range(40));m=r.mean(0);assert (r[:,:,4]<=np.array(run.BUD)).all();print(u,'oracle chain',m[:,0],'ans',m[:,2],round(time.time()-t,2))
