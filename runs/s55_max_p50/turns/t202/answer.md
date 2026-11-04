The restart left `/work/edited` with the two layer-19 MLP tensors and `best_3` (v3b-1) on disk. Forward passes 17 and 18 are original-model internals on about 4,070 windows each, with `resid_19`, `attn_out_19`, `mlp_19` and `resid_20`, which is exactly what the decoder refit needs. I'll now check three things: whether `/work/edited` is identical to `best_3`, which items, origins and split (EXPL or CONF) fwd_17 and fwd_18 cover, and how they overlap the earlier decoder-training passes fwd_8 and fwd_9. If both new passes are EXPL-only, I can refit the decoder on about 4x the data without touching CONF.

```python
import numpy as np, pandas as pd, hashlib, json, torch, os
def is_expl(i): return int(hashlib.md5(str(i).encode()).hexdigest(),16)%1000 < 500
# 1) edited == best_3 ?
for n in edited():
    a=load(n); 
    from safetensors.torch import load_file
    p=[f for f in os.listdir('/work/best_3')]
    break
print(os.listdir('/work/best_3'))
import glob
b3={}
for f in glob.glob('/work/best_3/**/*', recursive=True):
    if os.path.isfile(f): b3[f]=os.path.getsize(f)
print(b3)
print({n: tuple(load(n).shape) for n in edited()})
# 2) meta of fwd_8, 9, 17, 18
M={}
for k in (8,9,17,18):
    m=json.load(open(f'/work/fwd_{k}/meta.json'))
    df=pd.DataFrame({kk:m[kk] for kk in ('item_id','origin','category','context_length')})
    df['expl']=df.item_id.map(is_expl)
    M[k]=df
    print(k, len(df), 'items',df.item_id.nunique(),'EXPL frac',df.expl.mean().round(3),'origins',sorted(df.origin.unique()),
          'ctx q',np.percentile(df.context_length,[0,10,50,90,100]).round(0))
s8=set(M[8].item_id); s9=set(M[9].item_id); s17=set(M[17].item_id); s18=set(M[18].item_id)
print('overlap items 17&18',len(s17&s18),'17&8',len(s17&s8),'17&9',len(s17&s9),'18&8',len(s18&s8),'18&9',len(s18&s9))
print(json.load(open('/work/fwd_17/summary.json')))
print(json.load(open('/work/fwd_18/summary.json')))
```