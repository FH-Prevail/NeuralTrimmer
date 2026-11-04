The architecture notes say yearly series are short, so most of the time the attention layers see only one or two real tokens. Before forming hypotheses I want to check the actual code against that description: the padding, the RevIN step, and how the forecast is assembled. I'll print the main source files and look for details such as the handling of short contexts, the masking, and the quantile logic.


```python
for f in ['timesfm_2p5_torch.py']:
    s = open('/model/src/'+f).read()
    print(f, len(s))
    print(s[:9000])
```