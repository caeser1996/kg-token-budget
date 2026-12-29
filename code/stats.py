"""Paired bootstrap (10k resamples over questions) for contrasts fixed before results were seen."""
import pickle,sys,os,numpy as np
BUD=[128,256,512,1024,2048];rng=np.random.default_rng(0)
def boot(a,b):
    d=a-b;m=np.concatenate([d[rng.integers(0,len(d),(1000,len(d)))].mean(1) for _ in range(10)]);return d.mean()*100,*(np.percentile(m,[2.5,97.5])*100)
for ds in sys.argv[1:]:
    R=pickle.load(open(f'work/res_{ds}.pkl','rb'))['res'];g='graph-gpt' if ds=='musique' else 'graph-title'
    C=[('INDEX: graph vs dense | passage',(g,'passage'),('dense','passage')),('INDEX: graph vs dense | sentence',(g,'sentence'),('dense','sentence')),
       ('UNIT: sentence vs passage | dense',('dense','sentence'),('dense','passage')),('UNIT: sentence vs passage | graph',(g,'sentence'),(g,'passage'))]
    if ds=='musique': C+=[('UNIT: triple vs sentence | graph',(g,'triple_gpt'),(g,'sentence')),('UNIT: triple vs passage | graph',(g,'triple_gpt'),(g,'passage')),
       ('EXTRACTOR: llama vs gpt triples',('graph-llama','triple_llama'),(g,'triple_gpt')),('LLM graph vs LLM-free graph | sentence',(g,'sentence'),('graph-title','sentence'))]
    for n,a,b in C:
        for met,mi in (('chain',0),('hop',1)): print(f'{ds[:8]:8s} {n:42s} {met:5s}',' '.join('%+5.1f[%+.1f,%+.1f]'%boot(R[a][:,i,mi],R[b][:,i,mi]) for i in range(5)))
