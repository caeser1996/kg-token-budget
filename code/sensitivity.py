"""Does a smaller passage restart weight than the original grid minimum (0.02) change the result? Development questions choose, test questions report."""
import sys;sys.path.insert(0,'code');from run import *
z=DS('musique');M=z.graph('gpt');R=pickle.load(open('work/res_musique.pkl','rb'));l=R['lamb']['graph-gpt','sentence']
D=np.arange(len(z.Q))
for wp in (0.,.005,.01,.02,.05):
    X=z.ppr(M,'gpt',.5,5,wp,qs=D)
    print('w=%.3f'%wp,'dev passage mean %.4f'%evalu(z,X,'passage',0,z.dev)[:,:,0].mean(),'| test chain passages',(evalu(z,X,'passage',0,z.test)[:,:,0].mean(0)*100).round(1),'sentences',(evalu(z,X,'sentence',l,z.test)[:,:,0].mean(0)*100).round(1),flush=True)
