v2 holds up on the held-out half: CONF gives −9.9% CRPS and −11.3% MASE, against −10.3% and −11.2% on EXPL. Before designing a v3, I'll re-read ARCHITECTURE.md to restore the exact details of the normalisation, the flip handling and the MLP form. My notes only summarise them.

```python
txt=open('/model/ARCHITECTURE.md').read()
print(len(txt)); print(txt[:9500])
```