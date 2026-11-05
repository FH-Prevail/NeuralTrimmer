"""Write paper/generated/numbers.tex (LaTeX macros) and the result tables from paper/data, so that no number in
the paper is typed by hand. A missing value (e.g. a run still in progress) prints as a red [TBD]."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, PAPER  # noqa: E402

OUT = PAPER / "generated"
TBD = r"\textcolor{red}{[TBD]}"
NAME = {"sonnet": "Sonnet", "astra": "Astra", "lora": "Lora", "full": "Full", "original": "Orig"}


def fmt(v, spec, sign=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return TBD
    s = format(v, ("+" if sign else "") + spec)
    return s.replace("-", "$-$") if s.startswith("-") else s


def big(v):
    return TBD if v is None or not np.isfinite(v) else f"{int(round(v)):,}".replace(",", "{,}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = {}
    sealed = pd.read_csv(DATA / "sealed_summary.csv").set_index("method")
    get = lambda df, i, c: (float(df.loc[i, c]) if i in df.index and c in df.columns and pd.notna(df.loc[i, c]) else None)
    m["OrigCRPS"] = fmt(get(sealed, "original", "crps"), ".4f")
    m["OrigMASE"] = fmt(get(sealed, "original", "mase"), ".3f")
    for k in ("sonnet", "astra", "lora", "full"):
        n = NAME[k]
        m[f"{n}CRPS"] = fmt(get(sealed, k, "crps"), ".4f")
        m[f"{n}MASE"] = fmt(get(sealed, k, "mase"), ".3f")
        m[f"{n}dCRPS"] = fmt(get(sealed, k, "crps_change_pct"), ".1f", True)
        m[f"{n}dCRPSse"] = fmt(get(sealed, k, "crps_se_pct"), ".1f")
        m[f"{n}dMASE"] = fmt(get(sealed, k, "mase_change_pct"), ".1f", True)
        m[f"{n}Unseen"] = fmt(get(sealed, k, "unseen_series_crps_change_pct"), ".1f", True)
        m[f"{n}Practice"] = fmt(get(sealed, k, "practice_series_crps_change_pct"), ".1f", True)
        m[f"{n}UnseenMASE"] = fmt(get(sealed, k, "unseen_series_mase_change_pct"), ".1f", True)
        m[f"{n}Better"] = big(get(sealed, k, "series_better"))
        m[f"{n}Worse"] = big(get(sealed, k, "series_worse"))
    lb = pd.read_csv(DATA / "leaderboard_m4_yearly.csv")
    m["EtsCRPS"] = fmt(float(lb[lb.model == "Auto_ETS"].crps.iloc[0]), ".4f")
    m["EtsMASE"] = fmt(float(lb[lb.model == "Auto_ETS"].mase.iloc[0]), ".3f")
    gap = get(sealed, "original", "crps") - float(lb[lb.model == "Auto_ETS"].crps.iloc[0])
    for k in ("sonnet", "astra", "lora", "full"):
        c = get(sealed, k, "crps")
        m[f"{NAME[k]}GapClosed"] = fmt(None if c is None else 100 * (get(sealed, "original", "crps") - c) / gap, ".0f")

    col = pd.read_csv(DATA / "collateral.csv")
    big_sets = ["m4_quarterly", "m4_monthly", "m4_weekly", "m4_hourly", "hospital", "covid_deaths", "hierarchical_sales/W"]
    tag = {"m4_quarterly": "Quarterly", "m4_monthly": "Monthly", "m4_weekly": "Weekly", "m4_hourly": "Hourly",
           "hospital": "Hospital", "covid_deaths": "Covid", "hierarchical_sales/W": "Sales"}
    for k in ("sonnet", "astra", "lora", "full"):
        c = col[col.method == k].set_index("dataset")
        for d in big_sets:
            m[f"{NAME[k]}Side{tag[d]}"] = fmt(get(c, d, "crps_change_pct"), ".1f", True)
        # window-weighted mean CRPS change over the 11 other datasets, and how many got worse beyond 2 SE
        if len(c):
            m[f"{NAME[k]}SideWorse"] = str(int(((c.crps_change_pct - 2 * c.crps_se_pct) > 0).sum()))
            m[f"{NAME[k]}SideBetter"] = str(int(((c.crps_change_pct + 2 * c.crps_se_pct) < 0).sum()))
            m[f"{NAME[k]}SideMedian"] = fmt(float(c.crps_change_pct.median()), ".1f", True)
        else:
            m[f"{NAME[k]}SideWorse"] = m[f"{NAME[k]}SideBetter"] = m[f"{NAME[k]}SideMedian"] = TBD

    runs = pd.read_csv(DATA / "agent_runs.csv").set_index("agent")
    for k in ("sonnet", "astra"):
        n = NAME[k]
        m[f"{n}Turns"] = big(get(runs, k, "turns"))
        m[f"{n}PyRuns"] = big(get(runs, k, "python_runs"))
        m[f"{n}Passes"] = big(get(runs, k, "forward_passes"))
        m[f"{n}Conversations"] = big(get(runs, k, "conversations"))
        m[f"{n}Hours"] = fmt(get(runs, k, "wall_hours"), ".1f")
        m[f"{n}OutTok"] = fmt(None if get(runs, k, "output_tokens") is None else get(runs, k, "output_tokens") / 1e6, ".2f")
        m[f"{n}InTok"] = fmt(None if get(runs, k, "input_tokens") is None else get(runs, k, "input_tokens") / 1e6, ".1f")
        m[f"{n}ToolAttempts"] = big(get(runs, k, "tool_attempts_blocked"))

    es = pd.read_csv(DATA / "edit_stats.csv").set_index("method") if (DATA / "edit_stats.csv").exists() else pd.DataFrame()
    for k in ("sonnet", "astra", "lora", "full"):
        n = NAME[k]
        m[f"{n}Entries"] = big(get(es, k, "changed_entries"))
        m[f"{n}EntryShare"] = fmt(get(es, k, "share_of_transformer_entries_pct"), ".2f")
        m[f"{n}Rank"] = big(get(es, k, "max_rank_of_change"))
        m[f"{n}Tensors"] = big(get(es, k, "tensors"))
        m[f"{n}Layers"] = big(get(es, k, "layers"))
        m[f"{n}RelChange"] = fmt(get(es, k, "relative_frobenius_change_pct"), ".1f")

    ft = pd.read_csv(DATA / "finetune_runs.csv").set_index("method")
    m["LoraTrainable"] = big(get(ft, "lora", "trainable_numbers"))
    m["FullTrainable"] = big(get(ft, "full", "trainable_numbers"))

    raw = DATA / "raw_metrics_by_origin.csv"
    if raw.exists():
        r = pd.read_csv(raw)
        for k in ("sonnet", "astra", "lora", "full"):
            for o in ("origin6", "origin7", "origin9", "origin12", "origin15"):
                v = r[(r.method == k) & (r.windows == o)]
                m[f"{NAME[k]}O{['six', 'seven', 'nine', 'twelve', 'fifteen'][[6, 7, 9, 12, 15].index(int(o[6:]))]}"] = \
                    fmt(float(v.crps_change_pct.iloc[0]) if len(v) else None, ".1f", True)
        # WAPE on the sealed test (GIFT-Eval's ND[0.5]), from the recomputed forecasts
        for k in ("original", "sonnet", "astra", "lora", "full"):
            v = r[(r.method == k) & (r.windows == "sealed")]
            m[f"{NAME[k]}WAPE"] = fmt(float(v.wape.iloc[0]) if len(v) and "wape" in v else None, ".4f")
            if k != "original":
                m[f"{NAME[k]}dWAPE"] = fmt(float(v.wape_change_pct.iloc[0]) if len(v) and "wape_change_pct" in v else None,
                                          ".1f", True)
                m[f"{NAME[k]}dWAPEse"] = fmt(float(v.wape_se_pct.iloc[0]) if len(v) and "wape_se_pct" in v else None, ".1f")
    else:
        for k in ("original", "sonnet", "astra", "lora", "full"):
            m[f"{NAME[k]}WAPE"] = TBD
            if k != "original":
                m[f"{NAME[k]}dWAPE"] = m[f"{NAME[k]}dWAPEse"] = TBD
    if "wape" in lb.columns:
        m["EtsWAPE"] = fmt(float(lb[lb.model == "Auto_ETS"].wape.iloc[0]), ".4f")
        m["LbOrigWAPE"] = fmt(float(lb[lb.model == "TimesFM-2.5"].wape.iloc[0]), ".4f")

    beh = DATA / "behaviour_sealed.csv"
    if beh.exists():
        bh = pd.read_csv(beh).set_index("method")
        m["BehActualTrend"] = fmt(float(bh.actual_trend_carried.iloc[0]), ".2f")
        for k in ("original", "sonnet", "astra", "lora", "full"):
            m[f"{NAME[k]}Trend"] = fmt(get(bh, k, "trend_carried"), ".2f")
            m[f"{NAME[k]}Cov"] = fmt(get(bh, k, "coverage_10_90"), ".2f")
            m[f"{NAME[k]}Below"] = fmt(get(bh, k, "share_median_below_actual"), ".2f")

    # rank among all GIFT-Eval entries for m4_yearly (1 = best); an edited model is ranked as if it were one more entry
    fl = DATA / "leaderboard_full_m4_yearly.csv"
    if fl.exists():
        full = pd.read_csv(fl, comment="#")
        m["LbEntries"] = str(len(full))
        rank = lambda v: str(int(1 + (full.crps < v - 1e-9).sum()))
        m["OrigRank"] = rank(get(sealed, "original", "crps"))
        for k in ("sonnet", "astra", "lora", "full"):
            m[f"{NAME[k]}LbRank"] = rank(get(sealed, k, "crps")) if get(sealed, k, "crps") is not None else TBD
        m["EtsRank"] = rank(float(full[full.model == "Auto_ETS"].crps.iloc[0]))
        zs = full[(full.model_type.isin(["zero-shot", "pretrained"])) & (full.testdata_leakage == "No")]
        best = zs.iloc[0]
        m["BestZsName"] = best.model.replace("_", " ").replace("Moirai large", "Moirai (large)")
        m["BestZsCRPS"] = f"{best.crps:.4f}"

    # unsigned versions of every signed percentage, for sentences such as "lowers CRPS by 11.1 %"
    for k, v in list(m.items()):
        if v.startswith("$-$") or v.startswith("+"):
            m[k + "Abs"] = v.replace("$-$", "").lstrip("+")
        elif v == TBD and any(t in k for t in ("dCRPS", "dMASE", "dWAPE", "Unseen", "Practice", "Side")) and not k.endswith("se"):
            m[k + "Abs"] = TBD
    lines = ["% generated by paper/scripts/make_numbers.py from paper/data; do not edit"]
    lines += [f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in m.items()]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")

    # Table: sealed results (compact, for the LNCS text width)
    es_ = es if len(es) else pd.DataFrame()

    def size(k):
        e, r = get(es_, k, "changed_entries"), get(es_, k, "max_rank_of_change")
        if e is None:
            return TBD
        e_txt = f"{e / 1e6:.1f}\\,M" if e >= 1e6 else (f"{e / 1e3:.1f}\\,k" if e >= 1e3 else f"{int(e)}")
        return f"{e_txt} ({int(r)})" if r is not None else e_txt

    rows = [("sonnet", "+ Sonnet 5.5 edit"), ("astra", "+ Astra edit"), ("lora", "+ LoRA ($r=16$)"),
            ("full", "+ full fine-tuning")]
    t = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"Model & CRPS & MASE & WAPE & $\Delta$CRPS (SE) & $\Delta$CRPS & changed \\",
         r" & & & & & unseen & (rank) \\", r"\midrule",
         f"TimesFM 2.5 & {m['OrigCRPS']} & {m['OrigMASE']} & {m['OrigWAPE']} & & & 0 \\\\"]
    for k, label in rows:
        n = NAME[k]
        t.append(f"{label} & {m[n + 'CRPS']} & {m[n + 'MASE']} & {m[n + 'WAPE']} & "
                 f"{m[n + 'dCRPS']}\\,\\% ({m[n + 'dCRPSse']}) & {m[n + 'Unseen']}\\,\\% & {size(k)} \\\\")
    t.append(r"\midrule")
    for model, label in (("Auto_ETS", "AutoETS"), ("Chronos-2", "Chronos-2"), ("TimesFM-3", "TimesFM 3")):
        r = lb[lb.model == model].iloc[0]
        wape = f"{r.wape:.4f}" if "wape" in lb.columns and pd.notna(r.wape) else ""
        t.append(f"{label}$^\\dagger$ & {r.crps:.4f} & {r.mase:.3f} & {wape} & & & \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_sealed.tex").write_text("\n".join(t) + "\n")

    # Table: side effects
    pretty = {"m4_quarterly": "M4 Quarterly", "m4_monthly": "M4 Monthly", "m4_weekly": "M4 Weekly",
              "m4_hourly": "M4 Hourly", "hospital": "Hospital", "covid_deaths": "COVID deaths",
              "us_births/M": "US births (M)", "us_births/W": "US births (W)", "saugeenday/M": "Saugeen (M)",
              "saugeenday/W": "Saugeen (W)", "hierarchical_sales/W": "Hier. sales (W)"}
    keys = [k for k in ("sonnet", "astra", "lora", "full")]
    head = {"sonnet": "Sonnet edit", "astra": "Astra edit", "lora": "LoRA", "full": "Full FT"}
    order = col.drop_duplicates("dataset").sort_values("windows", ascending=False)
    t = [r"\begin{tabular}{@{}lrr" + "r" * len(keys) + r"@{}}", r"\toprule",
         r"Dataset & windows & CRPS orig. & " + " & ".join(head[k] for k in keys) + r" \\", r"\midrule"]
    for _, r in order.iterrows():
        vals = []
        for k in keys:
            v = col[(col.method == k) & (col.dataset == r.dataset)]
            vals.append(fmt(float(v.crps_change_pct.iloc[0]), ".1f", True) if len(v) else TBD)
        t.append(f"{pretty.get(r.dataset, r.dataset)} & {r.windows:,} & {r.crps_original:.4f} & ".replace(",", "{,}")
                 + " & ".join(vals) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_side_effects.tex").write_text("\n".join(t) + "\n")
    print(f"{len(m)} macros, {sum(TBD in v for v in m.values())} still TBD ->", OUT)


if __name__ == "__main__":
    main()
