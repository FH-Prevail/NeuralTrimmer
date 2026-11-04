Four groups are already well covered, and the short-series groups are the most under-represented relative to the real evaluation mix (context 13-20 is only 21% of the stored windows against 31% in the true windows). I'll collect five groups in total: lengths 19-20 and 21-25 at origins 6 and 7, lengths 26-29 at origin 6 and then at origin 7, and lengths 30-39 at origins 6 and 7. The 26-29 groups are split by origin because length 29 alone has 2,372 items. First I'll check the request format and output files of the earlier internals passes (fwd_19 and `long_req.json`), so the new requests and the ingestion match.

```python
# Look at the format of earlier internals requests/outputs (fwd_19, long_req.json, cal_req.json) to reuse for new passes.
print(open('/work/long_req.json').read()[:900])
print(open('/work/cal_req.json').read()[:600])
print(sorted(os.listdir('/work/fwd_19')))
print(open('/work/fwd_19/meta.json').read()[:800] if os.path.exists('/work/fwd_19/meta.json') else 'no meta')
for k in (19,24):
    print(k, json.load(open(f'/work/fwd_{k}/summary.json')).get('request', None) if os.path.exists(f'/work/fwd_{k}/summary.json') else None)
```