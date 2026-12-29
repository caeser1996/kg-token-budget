import sys,pickle,numpy as np,onnxruntime as ort,time,os
from tokenizers import Tokenizer
ds,unit=sys.argv[1:3];lim=int(sys.argv[3]) if len(sys.argv)>3 else None
d=pickle.load(open(f'work/{ds}.pkl','rb'))
x=['Represent this sentence for searching relevant passages: '+q['q'] for q in d['Q']] if unit=='query' else d['U'][unit][0]
x=x[:lim];t=Tokenizer.from_file('work/bge/tokenizer.json');t.enable_truncation(512);t.enable_padding()
o=ort.SessionOptions();o.intra_op_num_threads=int(os.environ.get('TH','2'))
s=ort.InferenceSession('work/bge/model.onnx',o);names=[i.name for i in s.get_inputs()]
od=np.argsort([len(a) for a in x]);E=np.zeros((len(x),384),'f4');t0=time.time()
for b in range(0,len(x),64):
    ii=od[b:b+64];e=t.encode_batch([x[i] for i in ii])
    f={'input_ids':[a.ids for a in e],'attention_mask':[a.attention_mask for a in e],'token_type_ids':[a.type_ids for a in e]}
    v=s.run(None,{k:np.array(f[k],'int64') for k in names})[0][:,0];E[ii]=v/np.linalg.norm(v,axis=1,keepdims=True)
print(ds,unit,len(x),round(time.time()-t0,1),'s',flush=True)
if not lim: np.save(f'work/emb/{ds}_{unit}.npy',E)
