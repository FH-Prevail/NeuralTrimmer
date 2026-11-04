The stored data cover 30,289 windows, mostly at origins 6-7, which are the windows closest to the real evaluation (origin 0). The existing coverage is partial: about 7.8k of the 18k items at origin 6 and 7.6k at origin 7. To make the decoder fit more accurate I'll collect internals for the missing windows. I need a way to request whole item groups without typing thousands of ids, so I'll partition the practice series by length into groups of at most 2,048 items. A forward request with `sample: 2048` and a length range then returns every item in the range, covering origins 6 and 7 with at most 4,096 windows. This step computes the partition and how many windows each group already has.

```python
# Plan data collection: partition items (length>=19) by length into groups of <=2048 items; show current coverage per group.
lens = PRACTICE.set_index('item_id')['length']
print('n items', len(lens), 'length>=19:', int((lens>=19).sum()), 'length>=20:', int((lens>=20).sum()))
vc = lens[lens>=19].value_counts().sort_index()
groups=[]; cur_lo=None; cnt=0
for Lval,c in vc.items():
    if cur_lo is None: cur_lo=Lval; cnt=0
    if cnt + c > 2048:
        groups.append((cur_lo, prevL, cnt)); cur_lo=Lval; cnt=0
    cnt += c; prevL = Lval
groups.append((cur_lo, prevL, cnt))
print('groups (min_length,max_length,n_items):', groups)
# coverage of existing windows at origin 6,7 by group
W5['item_s'] = W5['item'].astype(str)
Lfull = lens.to_dict()
W5['Lfull'] = W5['item_s'].map(Lfull)
for lo,hi,n in groups:
    m = (W5.Lfull>=lo)&(W5.Lfull<=hi)&(W5.origin.isin([6,7]))
    print(lo,hi,n,'existing origin6/7 windows in group:', int(m.sum()), ' of', 2*n)
print('W5.item dtype', W5['item'].dtype, ' sample ids in PRACTICE:', PRACTICE.item_id.iloc[:3].tolist(), 'L>=13 windows by origin', W5.groupby('origin').size().head(4).to_dict())
print('ctx-length hist of W5 (L):', np.histogram(W5.L, bins=[13,21,33,49,61,100,300])[0])
```