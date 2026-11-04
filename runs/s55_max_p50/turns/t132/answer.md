Odd-linear models recover a good part of the −5.5% ceiling. Linear in drift, last moves and range gives about −3.2%. Adding volatility/length gating of each coefficient reaches −4.5%, against −5.5% for the full GBM. Since ridge decoding of any composite target is linear in the targets, a composite target can be decoded with one readout, so the design question becomes which composite target T* to decode and how well T* can be read from the layer-19 MLP input.

I'll start by taking inventory of the internals I already have (fwd_2, fwd_7, fwd_8, fwd_9, plus the saved ingredients), including which items are in each, so I can run learning-curve and decodability tests offline.

```python
# Inventory of internals passes and the v3a ingredients (keys/shapes), to reuse for decode experiments
import os, json, numpy as np
for k in [2,7,8,9]:
    p=f'/work/fwd_{k}'; fs=sorted(os.listdir(p))
    print(p, len(fs), [f for f in fs if not f.startswith('attn_probs')][:30])
    mp=p+'/meta.json'
    if os.path.exists(mp):
        m=json.load(open(mp)); 
        print('  meta keys', list(m.keys())[:15], {kk:(len(v) if isinstance(v,list) else v) for kk,v in m.items() if kk in ['n','windows','items','origins','positions','capture']})
ing = np.load('/work/ingredients_v3.npz', allow_pickle=True)
print({k:(ing[k].shape if hasattr(ing[k],'shape') else ing[k]) for k in ing.files})
print(open('/work/expl_blocks.json').read()[:600])
```