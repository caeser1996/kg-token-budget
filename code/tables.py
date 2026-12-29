import pickle,sys,numpy as np;sys.path.insert(0,'code')
R=pickle.load(open('work/res_musique.pkl','rb'))['res'];rng=np.random.default_rng(0)
N={'dense':'Dense','graph-gpt':'Graph (GPT-4o-mini)','graph-llama':'Graph (Llama-3.3-70B)','graph-title':'Graph (LLM-free)','passage':'Passages','sentence':'Sentences','triple_gpt':'Triples','triple_llama':'Triples'}
rows=[(p,u) for p in ('dense','graph-gpt','graph-llama','graph-title') for u in ('passage','sentence','triple_llama' if p=='graph-llama' else 'triple_gpt')]
M={k:R[k].mean(0)[:,0]*100 for k in rows};best=np.max([M[k] for k in rows],0).round(1)
o='\\begin{tabular}{llrrrrr}\n\\toprule\nWhere to look & What to send & 128 & 256 & 512 & 1024 & 2048\\\\\n\\midrule\n'
for i,k in enumerate(rows):
    if i and i%3==0: o+='\\midrule\n'
    o+=(N[k[0]] if i%3==0 else '')+' & '+N[k[1]]+' & '+' & '.join(('\\textbf{%.1f}' if round(v,1)==b else '%.1f')%v for v,b in zip(M[k],best))+'\\\\\n'
open('paper/tab_main.tex','w').write(o+'\\bottomrule\n\\end{tabular}\n')
g='graph-gpt';C=[('Graph $-$ dense, passages',(g,'passage'),('dense','passage')),('Graph $-$ dense, sentences',(g,'sentence'),('dense','sentence')),('Sentences $-$ passages, dense',('dense','sentence'),('dense','passage')),('Sentences $-$ passages, graph',(g,'sentence'),(g,'passage')),('Triples $-$ sentences, graph',(g,'triple_gpt'),(g,'sentence')),('Triples $-$ passages, graph',(g,'triple_gpt'),(g,'passage'))]
o='\\begin{tabular}{lrrrrr}\n\\toprule\nContrast & 128 & 256 & 512 & 1024 & 2048\\\\\n\\midrule\n'
for n,a,b in C:
    d=(R[a]-R[b])[:,:,0]*100;bs=np.array([d[rng.integers(0,len(d),len(d))].mean(0) for _ in range(10000)]);lo,hi=np.percentile(bs,[2.5,97.5],axis=0);m=d.mean(0)
    o+=n+' & '+' & '.join(('$\\mathbf{%+.1f}$' if l*h>0 else '$%+.1f$')%v for v,l,h in zip(m,lo,hi))+'\\\\\n & '+' & '.join('\\scriptsize$[%.1f, %.1f]$'%t for t in zip(lo,hi))+'\\\\\n'
open('paper/tab_con.tex','w').write(o+'\\bottomrule\n\\end{tabular}\n')
# other datasets
rows=[('dense','passage'),('dense','sentence'),('graph-title','passage'),('graph-title','sentence')]
o='\\begin{tabular}{lllrrrrr}\n\\toprule\nDataset & Where to look & What to send & 128 & 256 & 512 & 1024 & 2048\\\\\n'
for ds,nm in (('2wikimultihopqa','2WikiMultiHopQA'),('hotpotqa','HotpotQA')):
    R=pickle.load(open(f'work/res_{ds}.pkl','rb'))['res'];M=[(R[k].mean(0)[:,0]*100) for k in rows];b=np.max(M,0).round(1);o+='\\midrule\n'
    for i,(k,m) in enumerate(zip(rows,M)): o+=(nm if i==0 else '')+' & '+(N[k[0]] if i%2==0 else '')+' & '+N[k[1]]+' & '+' & '.join(('\\textbf{%.1f}' if round(v,1)==c else '%.1f')%v for v,c in zip(m,b))+'\\\\\n'
open('paper/tab_other.tex','w').write(o+'\\bottomrule\n\\end{tabular}\n')
