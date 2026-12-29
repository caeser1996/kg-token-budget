"""Build retrieval units (passage / sentence / triple) and count tokens with the reader's tokenizer."""
import json,re,pickle,sys
from tokenizers import Tokenizer
R='data/hippo/reproduce/dataset/';O='data/hippo/outputs/musique/openie_results_ner_%s.json'
tok=Tokenizer.from_file('work/gguf/tokenizer.json')
def ntok(xs): return [len(e.ids) for e in tok.encode_batch([x+'\n' for x in xs],add_special_tokens=False)]
AB=r'(?<!\bMr)(?<!\bDr)(?<!\bSt)(?<!\bMrs)(?<!\bJr)(?<!\bvs)(?<!\bNo)(?<!\b[A-Z])'
def split(t): return [s.strip() for s in re.split(AB+r'(?<=[.!?])\s+(?=[A-Z"\'(0-9])',t) if s.strip()]
def build(ds):
    c=json.load(open(R+ds+'_corpus.json'));q=json.load(open(R+ds+'.json'))
    P=[(x['title'],x['text']) for x in c];key={p:i for i,p in enumerate(P)}
    U={'passage':([f'{t}: {x}' for t,x in P],list(range(len(P))))}
    sents=[None]*len(P)
    if ds!='musique':
        for x in q:
            for t,ss in x['context']:
                for j in ('',' '):
                    i=key.get((t,j.join(ss)))
                    if i is not None: sents[i]=[s.strip() for s in ss]
    miss=sum(s is None for s in sents)
    for i,s in enumerate(sents):
        if s is None: sents[i]=split(P[i][1])
    tx,ow,ix=[],[],[]
    for i,ss in enumerate(sents):
        for k,s in enumerate(ss):
            if s: tx.append(f'{P[i][0]}: {s}');ow.append(i);ix.append(k)
    U['sentence']=(tx,ow);sidx=ix;tri={}
    if ds=='musique':
        for nm,f in (('gpt','gpt-4o-mini'),('llama','meta-llama_Llama-3.3-70B-Instruct')):
            D=json.load(open(O%f))['docs'];tx,ow,tr=[],[],[]
            for d in D:
                i=key[(d['title'],d['text'])];seen=set()
                for t in d['extracted_triples']:
                    t=tuple(str(a).strip() for a in t)
                    if t in seen: continue
                    seen.add(t);tx.append(' '.join(t));ow.append(i);tr.append(t)
            U['triple_'+nm]=(tx,ow);tri[nm]=tr
    T={k:ntok(v[0]) for k,v in U.items()}
    Q=[]
    for x in q:
        if ds=='musique':
            pp=x['paragraphs'];hops=[]
            for h in x['question_decomposition']:
                p=pp[h['paragraph_support_idx']];hops.append((key[(p['title'],p['paragraph_text'])],h['answer']))
            Q.append(dict(q=x['question'],a=[x['answer']]+x['answer_aliases'],hops=hops,type=x['id'][:4]))
        else:
            ctx={t:key.get((t,''.join(s)),key.get((t,' '.join(s)))) for t,s in x['context']}
            Q.append(dict(q=x['question'],a=[x['answer']],hops=[(ctx[t],k) for t,k in x['supporting_facts'] if ctx.get(t) is not None],type=x['type']))
    print(ds,'passages',len(P),'sent-split fallback',miss,{k:(len(v[0]),sum(T[k])) for k,v in U.items()},'Q',len(Q),'nohop',sum(not z['hops'] for z in Q))
    pickle.dump(dict(P=P,U=U,T=T,Q=Q,tri=tri,sidx=sidx),open(f'work/{ds}.pkl','wb'))
if __name__=='__main__': build(sys.argv[1])
