```python
# Hypothesis: the frozen edit improves both scores on the reserved series by substantially more than the variation in paired effects across series.
confirmation_results=[]
def confirmation_summary(pass_id, verbose=False):
    o,e=read_npz(pass_id,"original"),read_npz(pass_id,"edited")
    assert np.array_equal(o["item_id"],e["item_id"]) and np.array_equal(o["origin"],e["origin"])
    mask=np.array([str(i) not in explore_ids for i in o["item_id"]])
    assert set(o["item_id"][mask]).issubset(set(confirm_ids))
    result=paired_arrays(o,e,mask)
    result["pass"]=pass_id
    result["origin"]=int(o["origin"][0])
    result["crps_pct"]=100*result["crps_delta"]/result["crps_original"]
    result["mase_pct"]=100*result["mase_delta"]/result["mase_original"]
    result["crps_better"]=int(np.sum(e["ql_sum"][mask]<o["ql_sum"][mask]))
    result["crps_worse"]=int(np.sum(e["ql_sum"][mask]>o["ql_sum"][mask]))
    print("RESERVED-SERIES RESULT",json.dumps(result))
    if verbose:
        breakdown=[]
        for category in sorted(set(o["category"][mask])):
            r=paired_arrays(o,e,mask & (o["category"]==category))
            breakdown.append({"group":category,"n":r["n"],
                              "crps_pct":100*r["crps_delta"]/r["crps_original"],
                              "crps_delta":r["crps_delta"],"crps_se":r["crps_se"],
                              "mase_delta":r["mase_delta"],"mase_se":r["mase_se"]})
        for label,group in [
            ("length<=20",o["context_length"]<=20),
            ("length21-40",(o["context_length"]>20)&(o["context_length"]<=40)),
            ("length41-80",(o["context_length"]>40)&(o["context_length"]<=80)),
            ("length>80",o["context_length"]>80)]:
            r=paired_arrays(o,e,mask & group)
            breakdown.append({"group":label,"n":r["n"],
                              "crps_pct":100*r["crps_delta"]/r["crps_original"],
                              "crps_delta":r["crps_delta"],"crps_se":r["crps_se"],
                              "mase_delta":r["mase_delta"],"mase_se":r["mase_se"]})
        print(pd.DataFrame(breakdown).round(6).to_string(index=False))
        idx=np.flatnonzero(mask)
        scales=np.array([np.abs(np.diff(histories[str(o["item_id"][i])][:-int(o["origin"][i])])).mean() for i in idx])
        for model,z in [("original",o),("edited",e)]:
            q=z["q"][idx];y=z["y"][idx]
            print(model,"mean bias/change",round(float(((q[:,:,4]-y)/scales[:,None]).mean()),5),
                  "10-90 coverage",round(float(((y>=q[:,:,0])&(y<=q[:,:,-1])).mean()),5),
                  "width/change",round(float(((q[:,:,-1]-q[:,:,0])/scales[:,None]).mean()),5))
        (W/f"confirmation_breakdown_{pass_id}.json").write_text(json.dumps(breakdown,indent=2))
    confirmation_results.append(result)
    record("HELD-OUT CONFIRMATION "+json.dumps(result))
    (W/"confirmation_results.json").write_text(json.dumps(confirmation_results,indent=2))
    return result
c45=confirmation_summary(45,verbose=True)
```
