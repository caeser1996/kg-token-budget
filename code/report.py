import pickle,sys
ds=sys.argv[1];R=pickle.load(open(f'work/res_{ds}.pkl','rb'))
print(f'# {ds}, 700 test questions, budgets 128/256/512/1024/2048. PPR settings (dev chain, damping, passage weight):',{k:tuple(float(round(x,3)) for x in v) for k,v in R['cfg'].items()})
for (p,u),r in R['res'].items():
    m=r.mean(0);print(f'{p:12s} {u:12s} lam={R["lamb"][(p,u)]:<5}','chain',' '.join('%.3f'%x for x in m[:,0]),'| hop',' '.join('%.3f'%x for x in m[:,1]),'| ans',' '.join('%.3f'%x for x in m[:,2]))
