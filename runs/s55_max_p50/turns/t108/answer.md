Pass 9 is saved. I'll combine it with pass 8, giving 8,192 EXPL windows, and re-measure the decode quality on the held-out CONF windows from fwd_2 and fwd_7. That shows how much the extra data helps and whether I need passes 3 and 4.

```python
P9=load_pass(9)
def cat_passes(Ps):
    out={}
    out['F']=pd.concat([P['F'] for P in Ps],ignore_index=True)
    for k in ['xn','q','y','O6','last','a','h','o','rms_o','r20']:
        out[k]=np.concatenate([P[k] for P in Ps],0)
    return out
TR=cat_passes([P8,P9]); FT=TR['F']
print('train windows',len(FT),'unique items',FT.id.nunique())
tT={'dall6':6*FT.dall.values,'O6':TR['O6'],'needed(1.4)':1.4*6*FT.dall.values-TR['O6']}
res=[]
for tname,t in tT.items():
    for al in [10,30,100,300]:
        res.append((tname,al,round(fit_eval(TR['xn'],t,XN[isC],tgt[tname][isC],al),3)))
print(pd.DataFrame(res,columns=['target','alpha','R2 on old CONF']).pivot(index='alpha',columns='target',values='R2 on old CONF'))
```