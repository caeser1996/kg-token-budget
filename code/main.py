import sys,pickle,json,time;sys.path.insert(0,'code');from run import *
ds=sys.argv[1];z=DS(ds);kgs=['gpt','llama','title'] if ds=='musique' else ['title']
if os.environ.get('PARTIAL'): kgs=['gpt']
t0=time.time()
P={'dense':z.qE@z.E['passage'].T};LAM=[0,.25,.5,1,2,4,8,16];cfg={}
for kg in kgs:                      # PPR hyper-parameters chosen on dev only
    M=z.graph(kg);best=(-1,)
    for damp in (.3,.5,.7):
        for wp in (.02,.05,.2):
            X=z.ppr(M,kg,damp,5,wp,qs=z.dev);m=evalu(z,X,'passage',0,z.dev)[:,:,0].mean()
            if m>best[0]: best=(m,damp,wp)
    P['graph-'+kg]=z.ppr(M,kg,best[1],5,best[2]);cfg['graph-'+kg]=best;print(ds,kg,best[:3],round(time.time()-t0),flush=True)
res={};lamb={}
for pn,X in P.items():
    for u in z.U:
        if u=='passage': l=0
        else: l=max(LAM,key=lambda l:evalu(z,X,u,l,z.dev)[:,:,0].mean())
        lamb[(pn,u)]=l;res[(pn,u)]=evalu(z,X,u,l,z.test)
        m=res[(pn,u)].mean(0);print(f'{ds:8.8s} {pn:12s} {u:12s} lam={l:<4} chain',m[:,0].round(3),'hop',m[:,1].round(3),'ans',m[:,2].round(3),'tok',m[:,4].round(),flush=True)
pickle.dump(dict(res=res,lamb=lamb,cfg=cfg,P={k:v.astype('f4') for k,v in P.items()},test=z.test,dev=z.dev),open(f'work/{os.environ.get('PARTIAL','')}res_{ds}.pkl','wb'))
