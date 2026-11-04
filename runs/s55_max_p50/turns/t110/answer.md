Adding the MLP-19 hidden activations lifts the held-out decode quality noticeably: the needed correction goes from R² 0.83 to 0.88, own response from 0.81 to 0.89, drift from 0.84 to 0.87. Before building anything, I'll check what this means for the forecasts. On fwd_2's CONF windows I'll simulate the post-hoc shift using decoders trained only on the EXPL passes 8 and 9, comparing three versions: exact features, the x_n decode, and the x_n+h decode. I'll run a small (c, α) grid and also count how many near-dead neurons MLP 19 has, since I may need more than one pair.

```python
import numpy as np
wh=1.0
Xtr=stack_feats(TR['xn'],TR['h'],wh); Xte=stack_feats(xn2[isC2],H2[isC2],wh)
pred={}
for tname,t in [('dall6',tT['dall6']),('O6',tT['O6'])]:
    for lab,(A,B,al) in {'xn':(TR['xn'],xn2[isC2],30),'xn+h':(Xtr,Xte,10)}.items():
        pred[(tname,lab)],_=fit_pred(A,t,B,al)
med2c=med2[isC2]; q2c=q2[isC2]; y2c=y2[isC2]; sg2c=sg2[isC2]; a2c=np.abs(y2c).sum(1)
def crps_c(newmed): return crps_win(q2c+(newmed-med2c)[:,:,None],y2c).sum()/a2c.sum()
prof=hh[None,:]/6.0
print('fwd_2 CONF windows n=%d, orig %.4f'%(isC2.sum(),crps_c(med2c)))
dall6_c=6*F2.dall.values[isC2]; O6_c=O6[isC2]
rows=[]
for cc in [1.2,1.6,2.0]:
    for al in [0.6,0.8,1.0]:
        r=[cc,al]
        r.append(crps_c(med2c+sg2c[:,None]*al*prof*(cc*dall6_c-O6_c)[:,None]))
        for lab in ['xn','xn+h']:
            r.append(crps_c(med2c+sg2c[:,None]*al*prof*(cc*pred[('dall6',lab)]-pred[('O6',lab)])[:,None]))
        rows.append(r)
print(pd.DataFrame(rows,columns=['c','alpha','exact feats','decode x_n','decode x_n+h']).round(4).to_string(index=False))
# near-dead neurons in MLP19: contribution size of each neuron over all captured windows
imp=np.sqrt((TR['h']**2).mean((0,1)))*np.linalg.norm(ff1_o_t,axis=0)       # rms(h_j)*||ff1[:,j]||
typ=np.sqrt((TR['o']**2).sum(-1).mean())
frac=imp/typ; order=np.argsort(frac)
print('natural |o| per window %.2f ; 12 least important neurons (neuron, rel.importance):'%typ,[(int(j),round(float(frac[j]),4)) for j in order[:12]],' median importance %.4f'%np.median(frac))
mx=np.abs(TR['h']).max((0,1)); print('max|h| of those 12:',[round(float(mx[j]),3) for j in order[:12]])
```