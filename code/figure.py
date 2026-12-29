import pickle,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
R=pickle.load(open('work/res_musique.pkl','rb'))['res'];B=[128,256,512,1024,2048];x=range(5);rng=np.random.default_rng(0)
plt.rcParams.update({'font.size':9,'text.color':'#191919','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#666666','pdf.fonttype':42})
f,A=plt.subplots(1,3,figsize=(6.6,2.5),sharey=True)
for a,(u,t) in zip(A,(('passage','Send passages'),('sentence','Send sentences'),('triple_gpt','Send triples'))):
    for p,c,l,m in (('dense','#257de0','Dense search','o'),('graph-gpt','#f47230','Graph search','s')):
        d=R[p,u][:,:,0]*100;bs=np.array([d[rng.integers(0,len(d),len(d))].mean(0) for _ in range(3000)]);lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
        a.fill_between(x,lo,hi,color=c,alpha=.15,lw=0);a.plot(x,d.mean(0),color=c,marker=m,lw=2,ms=5.5,mec='white',mew=.8,label=l)
        a.annotate('%.0f'%d.mean(0)[-1],(4,d.mean(0)[-1]),xytext=(6,0),textcoords='offset points',va='center',fontsize=8)
    a.set_title(t,fontsize=9.5,loc='left');a.set_xticks(x,[str(b) for b in B],fontsize=8);a.set_xlim(-.2,4.7);a.set_ylim(0,55);a.grid(axis='y',color='#e7e7e7',lw=.7);a.set_axisbelow(True)
    for s in ('top','right','left'): a.spines[s].set_visible(False)
    a.spines['bottom'].set_color('#cccccc');a.tick_params(length=0)
A[0].set_ylabel('Full chain covered (%)');A[1].set_xlabel('Maximum context tokens')
h,l=A[0].get_legend_handles_labels();f.legend(h,l,loc='upper center',ncol=2,frameon=False,fontsize=9,bbox_to_anchor=(.5,1.04));f.tight_layout(rect=(0,0,1,.95));f.savefig('paper/fig_budget.pdf');
