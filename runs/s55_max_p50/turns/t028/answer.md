Uniformly amplifying the model's own forecast change makes MASE worse in every group, even for smooth near-linear contexts (R² ≥ 0.95: 3.01 → 3.52 at λ=2). So the model's slope is not simply too small. For many windows it points the wrong way, and magnifying it magnifies those errors. The repair must change the direction and sign of the mapping where it is wrong, mainly the reversal in non-smooth contexts, not scale a slope gain.

To see where a better median would help, I'll scan λ in finer steps per group. I'll also test blending the model's median with a drift median by group, to find where the model's direction is the problem and where it is already near-optimal.

```python
groups = [('zl<0',zl_s<0),('0<=zl<1',(zl_s>=0)&(zl_s<1)),('1<=zl<2',(zl_s>=1)&(zl_s<2)),('zl>=2',zl_s>=2),
          ('R2<0.5',r2_s<0.5),('0.5-0.8',(r2_s>=0.5)&(r2_s<0.8)),('0.8-0.9',(r2_s>=0.8)&(r2_s<0.9)),('0.9-0.95',(r2_s>=0.9)&(r2_s<0.95)),('R2>=0.95',r2_s>=0.95)]
print('amplify change-from-last by lam; MASE per group')
lams = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5]
print('%-10s' % 'group', ' '.join('%6.2f' % l for l in lams))
for lab, m in groups:
    print('%-10s' % lab, ' '.join('%6.2f' % eval_new(lastv + l*(base-lastv), mask=m)[0] for l in lams))
print('--- blend model median with drift10: (1-w)*model + w*drift10; MASE per group')
ws = [0.0, 0.25, 0.5, 0.75, 1.0]
print('%-10s' % 'group', ' '.join('%6.2f' % w for w in ws))
for lab, m in groups:
    print('%-10s' % lab, ' '.join('%6.2f' % eval_new((1-w)*base + w*DMa, mask=m)[0] for w in ws))
```