"""All paper figures from paper/data (CSV tables from export_data.py, raw forecasts from forecasts.py).

Sized for Springer LNCS (text width 12.2 cm = 4.8 in). Fixed colour per method (common.METHODS), solid lines, the
original model in neutral grey, values printed where a reader needs them. Output: paper/figures/*.pdf (vector) and
a .png preview of each. Figures used in main.tex: fig_practice, fig_causal, fig_side_effects, fig_behaviour.
Extra figures for slides and the repository: fig_leaderboard, fig_by_length, fig_finetune.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import COLOR, DATA, FIG, METHODS, PRACTICE_ORIGINS, RAW, SHORT  # noqa: E402

from neuraltrimmer import metrics  # noqa: E402

INK, MUTED, GRID, ORIG = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
TW = 4.8   # LNCS text width (inches)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "lines.linewidth": 1.4, "axes.titlelocation": "left",
})
EDITORS = [k for k, *_ in METHODS[1:]]
AGENT_SHORT = {   # labels of the Sonnet agent's candidate edits on the trajectory plot
    "v1: neuron pair, min-norm write": "v1", "v2: natural write direction": "v2",
    "v3a: feedback law (input features)": "v3a", "v3b-1: + hidden-state readout": "v3b",
    "v3c: 6 pairs (failed)": "v3c", "v4b: label-informed ridge": "v4b", "v5: strength 0.7 (final)": "final",
    "35 neurons, strength 8 (final)": "final"}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=220)
    plt.close(fig)
    print("figure", name)


def present(keys, table):
    return [k for k in keys if k in set(table)]


# ----------------------------------------------------------------------------------------- raw forecasts
def load_raw():
    if not (RAW / "windows.npz").exists():
        return None, {}
    w = dict(np.load(RAW / "windows.npz", allow_pickle=False))
    fc = {k: dict(np.load(RAW / f"{k}.npz")) for k, *_ in METHODS if (RAW / f"{k}.npz").exists()}
    return w, fc


def series_metrics(w, q, part):
    return metrics.per_series(w[f"{part}_y"], q.astype(np.float64), w[f"{part}_scale"])


def crps_change(ps_new, ps_ref, mask=None):
    m = slice(None) if mask is None else mask
    return 100 * (ps_new["ql_sum"][m].sum() / ps_ref["ql_sum"][m].sum() - 1)


# ----------------------------------------------------------------------------------------- panels
def panel_trajectory(ax):
    t = pd.read_csv(DATA / "agent_forward_passes.csv")
    sealed = pd.read_csv(DATA / "sealed_summary.csv").set_index("method")
    for k in present(["sonnet", "astra"], t["agent"]):
        c = t[(t["agent"] == k) & (t["label_kind"] == "candidate") & t["crps_change_pct"].notna()].sort_values("pass")
        if c.empty:   # no hand labels: every forecast pass that compared an edit with the original
            c = t[(t["agent"] == k) & t["crps_change_pct"].notna()].sort_values("pass")
        ax.plot(c["pass"], c["crps_change_pct"], "-o", color=COLOR[k], ms=3.2, lw=1.2, label=SHORT[k])
        if k in sealed.index:
            ax.axhline(sealed.loc[k, "crps_change_pct"], color=COLOR[k], lw=0.9, ls=(0, (4, 2)))
        for _, r in c.iterrows():
            if r["label"] in AGENT_SHORT:
                ax.annotate(AGENT_SHORT[r["label"]], (r["pass"], r["crps_change_pct"]), xytext=(2.5, 2.5),
                            textcoords="offset points", fontsize=5.8, color=MUTED)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlim(0, 52)
    ax.set_ylim(-22, 26)
    ax.set_xlabel("forward pass (budget 50)")
    ax.set_ylabel("CRPS change (%)")
    ax.set_title("(a) tested edits on practice windows")


def panel_origins(ax, w, fc):
    xs = [0] + PRACTICE_ORIGINS
    parts = ["sealed"] + [f"origin{o}" for o in PRACTICE_ORIGINS]
    ref = {p: series_metrics(w, fc["original"][p], p) for p in parts}
    for k in present(EDITORS, fc):
        ys = [crps_change(series_metrics(w, fc[k][p], p), ref[p]) for p in parts]
        ax.plot(xs, ys, "-o", color=COLOR[k], ms=3, label=SHORT[k])
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xticks(xs, ["test"] + [str(o) for o in PRACTICE_ORIGINS])
    ax.set_xlabel("window ends $k$ years before the series end")
    ax.set_ylabel("CRPS change (%)")
    ax.set_title("(b) submitted edits by forecast window")


def fig_practice(w, fc):
    have_raw = w is not None and "original" in fc
    fig, axes = plt.subplots(1, 2 if have_raw else 1, figsize=(TW, 2.05) if have_raw else (TW * 0.55, 2.05))
    axes = np.atleast_1d(axes)
    panel_trajectory(axes[0])
    keys = ["sonnet", "astra"]
    if have_raw:
        panel_origins(axes[1], w, fc)
        keys = present(EDITORS, fc)
    handles = [plt.Line2D([], [], color=COLOR[k], marker="o", ms=3, lw=1.2, label=SHORT[k]) for k in keys]
    handles.append(plt.Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="agent edit on the sealed test"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.06), fontsize=6.3)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.05, 1, 1))
    save(fig, "fig_practice")


def fig_causal():
    t = pd.read_csv(DATA / "agent_forward_passes.csv")
    s = t[t["agent"] == "sonnet"].set_index("pass")
    if s.empty:
        return
    base = 0.13850   # original model on these 18,000 windows (9,000 items, origins 6 and 7)
    ch = lambda p: 100 * (s.loc[p, "crps_edited"] / base - 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(TW, 1.75), gridspec_kw={"width_ratios": [1.25, 1]})
    bars = [("10 gate neurons", 43), ("30 gate neurons", 44), ("10 control neurons", 45)]
    vals = [ch(p) for _, p in bars]
    slopes = [s.loc[p, "slope_ratio_edited"] for _, p in bars]
    y = np.arange(len(bars))
    a.barh(y, vals, color=COLOR["sonnet"], height=0.55)
    for yi, v, sl in zip(y, vals, slopes):
        a.text(v + 0.5, yi, f"{v:+.1f} %  (trend {sl:+.2f})", va="center", fontsize=6.3, color=INK)
    a.set_yticks(y, [n for n, _ in bars])
    a.invert_yaxis()
    a.set_xlim(0, 36)
    a.set_xlabel("CRPS change of the original model (%)")
    a.set_title("(a) zeroing layer-19 MLP neurons")
    a.grid(axis="y", visible=False)
    dose = [(-0.85, 38), (0.5, 36), (0.7, 39), (0.85, 32), (1.2, 37)]
    xs = np.array([0.0] + [d for d, _ in dose])
    ys = np.array([0.0] + [ch(p) for _, p in dose])
    o = np.argsort(xs)
    b.plot(xs[o], ys[o], "-o", color=COLOR["sonnet"], ms=3.2)
    b.annotate("submitted", (0.7, ch(39)), xytext=(0, -9), textcoords="offset points", fontsize=6.3, ha="center")
    b.annotate("sign reversed", (-0.85, ch(38)), xytext=(5, -2), textcoords="offset points", fontsize=6.3)
    b.axhline(0, color=MUTED, lw=0.6)
    b.set_xlabel("edit strength (0 = original)")
    b.set_ylabel("CRPS change (%)")
    b.set_title("(b) scaling the Sonnet edit")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_causal")


def fig_side_effects():
    col = pd.read_csv(DATA / "collateral.csv")
    sealed = pd.read_csv(DATA / "sealed_summary.csv").set_index("method")
    keys = present(EDITORS, col["method"])
    pretty = {"m4_quarterly": "M4 Quarterly", "m4_monthly": "M4 Monthly", "m4_weekly": "M4 Weekly",
              "m4_hourly": "M4 Hourly", "hospital": "Hospital", "covid_deaths": "COVID deaths",
              "us_births/M": "US births (M)", "us_births/W": "US births (W)", "saugeenday/M": "Saugeen (M)",
              "saugeenday/W": "Saugeen (W)", "hierarchical_sales/W": "Hier. sales (W)"}
    order = col[col["method"] == keys[0]].sort_values("windows", ascending=False)["dataset"].tolist()
    n_by = col.drop_duplicates("dataset").set_index("dataset")["windows"]
    rows = ["__target__"] + order
    labels = ["M4 Yearly, target (22,974)"] + [f"{pretty.get(d, d)} ({n_by[d]:,})" for d in order]
    fig, ax = plt.subplots(figsize=(TW, 0.30 * len(rows) + 0.55))
    h = 0.8 / len(keys)
    xmax = 100
    for j, k in enumerate(keys):
        vals = [sealed.loc[k, "crps_change_pct"] if k in sealed.index else np.nan]
        vals += [col[(col["method"] == k) & (col["dataset"] == d)]["crps_change_pct"].iloc[0] for d in order]
        y = np.arange(len(rows)) + (j - (len(keys) - 1) / 2) * h
        ax.barh(y, np.clip(vals, -25, xmax), height=h * 0.9, color=COLOR[k], label=SHORT[k])
        for yi, val in zip(y, vals):
            if np.isfinite(val):
                ax.text(min(val, xmax) + (0.8 if val >= 0 else -0.8), yi, f"{val:+.1f}", va="center",
                        ha="left" if val >= 0 else "right", fontsize=4.9, color=INK)
    ax.axvline(0, color=MUTED, lw=0.7)
    ax.axhline(0.5, color=GRID, lw=1.0)
    ax.set_yticks(np.arange(len(rows)), labels, fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlim(-28, xmax + 10)
    ax.set_xlabel("CRPS change vs. original TimesFM 2.5 (%), negative = better; in brackets: forecast windows")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=len(keys))
    save(fig, "fig_side_effects")


def fig_behaviour(w, fc):
    """Top: forecast behaviour on the sealed test. Bottom: three sealed series with a clear recent trend."""
    if w is None or "original" not in fc:
        return
    y, last, rs = w["sealed_y"], w["sealed_last"], w["sealed_recent_slope"]
    has = np.abs(rs) > 1e-9 * np.maximum(1.0, np.abs(last))
    steps = np.arange(1, y.shape[1] + 1)
    actual = np.nanmedian(np.where(has, ((y - last[:, None]) / steps).mean(1) / rs, np.nan))
    keys = present(["original"] + EDITORS, fc)
    stats = {}
    for k in keys:
        q = fc[k]["sealed"].astype(np.float64)
        med = q[..., 4]
        f = ((med - last[:, None]) / steps).mean(1)
        stats[k] = (np.nanmedian(np.where(has, f / rs, np.nan)), ((y >= q[..., 0]) & (y <= q[..., 8])).mean(),
                    (med < y).mean())
    pd.DataFrame([{"method": k, "trend_carried": v[0], "coverage_10_90": v[1], "share_median_below_actual": v[2],
                   "actual_trend_carried": actual} for k, v in stats.items()]).to_csv(DATA / "behaviour_sealed.csv",
                                                                                     index=False)
    fig = plt.figure(figsize=(TW, 3.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.7, wspace=0.32)
    titles = [f"(a) trend carried forward\n(dashed: actual, {actual:.2f})", "(b) 10-90 % coverage\n(dashed: nominal, 0.80)",
              "(c) medians below actual\n(dashed: unbiased, 0.50)"]
    refs = [actual, 0.8, 0.5]
    for i in range(3):
        ax = fig.add_subplot(gs[0, i])
        vals = [stats[k][i] for k in keys]
        x = np.arange(len(keys))
        ax.bar(x, vals, color=[COLOR[k] for k in keys], width=0.7)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=5.8, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.2))
        ax.axhline(refs[i], color=INK, lw=0.8, ls=(0, (4, 2)), zorder=3)
        ax.set_xticks(x, [SHORT[k].replace(" edit", "") for k in keys], rotation=35, ha="right", fontsize=6.2)
        ax.set_title(titles[i])
        ax.set_ylim(0, max(1.12, max(vals) + 0.2))
        ax.grid(axis="x", visible=False)

    from neuraltrimmer.data import load_sealed
    hist = load_sealed().set_index("item_id")["history"]
    L, ids = w["sealed_ctxlen"], w["sealed_ids"]
    ref = series_metrics(w, fc["original"]["sealed"], "sealed")

    def r2_last10(h):   # how straight the last 10 values are
        h = np.asarray(h, dtype=np.float64)[-10:]
        c = np.corrcoef(np.arange(len(h)), h)[0, 1] if np.std(h) > 0 else 0.0
        return c * c

    cand = np.flatnonzero((L >= 18) & (L <= 45) & (ref["abs_y"] > 0))
    pool = [i for i in cand if r2_last10(hist[ids[i]]) >= 0.8]
    pick = np.random.default_rng(3).choice(pool, size=3, replace=False)
    for j, i in enumerate(pick):
        ax = fig.add_subplot(gs[1, j])
        hh = np.asarray(hist[ids[i]])[-16:]
        n = len(hh)
        ax.plot(np.arange(n), hh, color=INK, lw=1.0)
        ax.plot(np.arange(n - 1, n + 6), np.r_[hh[-1], w["sealed_y"][i]], color=INK, lw=1.0, ls=(0, (2, 1.5)))
        for k in keys:
            ax.plot(np.arange(n - 1, n + 6), np.r_[hh[-1], fc[k]["sealed"][i, :, 4]], color=COLOR[k], lw=1.2)
        ax.axvline(n - 0.5, color=GRID, lw=0.8)
        ax.set_xticks([])
        ax.tick_params(labelsize=5.8)
        ax.set_title(f"({'def'[j]}) series {ids[i]}", fontsize=7)
    handles = [plt.Line2D([], [], color=INK, lw=1.0, label="history"),
               plt.Line2D([], [], color=INK, lw=1.0, ls=(0, (2, 1.5)), label="actual")]
    handles += [plt.Line2D([], [], color=COLOR[k], lw=1.2, label=SHORT[k].replace(" edit", "")) for k in keys]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.035), fontsize=6.3)
    save(fig, "fig_behaviour")


# ----------------------------------------------------------------------------------------- extra figures
def fig_leaderboard():
    lb = pd.read_csv(DATA / "leaderboard_m4_yearly.csv")
    lb = lb[lb["model"] != "Seasonal_Naive"].copy()
    rename = {"Auto_ETS": "AutoETS", "Auto_Theta": "AutoTheta", "Auto_Arima": "AutoARIMA", "TimesFM-2.5": "TimesFM 2.5",
              "TimesFM-3": "TimesFM 3", "Toto_Open_Base_1.0": "Toto 1.0", "Moirai2": "Moirai 2"}
    lb["key"] = lb["model"].map({f"TimesFM 2.5 + {SHORT[k]}": k for k in EDITORS})
    lb["name"] = [f"TimesFM 2.5 + {SHORT[k]}" if isinstance(k, str) else rename.get(n, n)
                  for n, k in zip(lb["model"], lb["key"])]
    lb = lb.sort_values("crps", ascending=False)
    fig, ax = plt.subplots(figsize=(TW, 0.17 * len(lb) + 0.45))
    colors = [COLOR[k] if isinstance(k, str) else (ORIG if n == "TimesFM 2.5" else "#c9c8c3")
              for k, n in zip(lb["key"], lb["name"])]
    y = np.arange(len(lb))
    ax.barh(y, lb["crps"], color=colors, height=0.68)
    for yi, v in zip(y, lb["crps"]):
        ax.text(v + 0.0004, yi, f"{v:.4f}", va="center", fontsize=6, color=INK)
    ax.set_xlim(0.095, lb["crps"].max() * 1.04)
    ax.set_yticks(y, lb["name"], fontsize=6.6)
    ax.set_xlabel("sealed M4 Yearly CRPS (lower is better)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_leaderboard")


def fig_by_length(w, fc):
    if w is None or "original" not in fc:
        return
    L = w["sealed_ctxlen"]
    bins = [(0, 20, "13-20"), (21, 32, "21-32"), (33, 48, "33-48"), (49, 80, "49-80"), (81, 10**6, ">80")]
    ref = series_metrics(w, fc["original"]["sealed"], "sealed")
    keys = present(EDITORS, fc)
    fig, ax = plt.subplots(figsize=(TW * 0.6, 1.9))
    width = 0.8 / len(keys)
    for j, k in enumerate(keys):
        ps = series_metrics(w, fc[k]["sealed"], "sealed")
        vals = [crps_change(ps, ref, (L >= lo) & (L <= hi)) for lo, hi, _ in bins]
        ax.bar(np.arange(len(bins)) + (j - (len(keys) - 1) / 2) * width, vals, width=width * 0.92,
               color=COLOR[k], label=SHORT[k])
    ax.axhline(0, color=MUTED, lw=0.6)
    counts = [int(((L >= lo) & (L <= hi)).sum()) for lo, hi, _ in bins]
    ax.set_xticks(np.arange(len(bins)), [f"{lab}\nn={c:,}" for (_, _, lab), c in zip(bins, counts)], fontsize=6)
    ax.set_xlabel("length of the series history (sealed test)")
    ax.set_ylabel("CRPS change (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="best", fontsize=6, ncol=2)
    save(fig, "fig_by_length")


def fig_finetune():
    c = pd.read_csv(DATA / "finetune_curves.csv")
    fig, ax = plt.subplots(figsize=(TW * 0.6, 1.8))
    for k in present(["lora", "full"], c["method"]):
        d = c[c["method"] == k].sort_values("step")
        ax.plot(d["step"], d["crps"], "-o", ms=3, color=COLOR[k], label=SHORT[k])
    ax.set_xlabel("training step")
    ax.set_ylabel("dev CRPS (practice)")
    ax.legend()
    save(fig, "fig_finetune")


def tables_from_raw(w, fc):
    """Per-method numbers computed from the raw forecasts (for the text and the repository)."""
    if w is None or "original" not in fc:
        return
    rows = []
    parts = ["sealed"] + [f"origin{o}" for o in PRACTICE_ORIGINS]
    ref = {p: series_metrics(w, fc["original"][p], p) for p in parts}
    for k in present(["original"] + EDITORS, fc):
        for p in parts:
            ps = series_metrics(w, fc[k][p], p)
            s = metrics.summarize(ps)
            pr = metrics.paired(ps, ref[p])
            rows.append({"method": k, "windows": p, "n": s["n"], "crps": s["crps"], "mase": s["mase"],
                         "wape": s["wape"], "crps_change_pct": crps_change(ps, ref[p]),
                         "crps_se_pct": 100 * pr["crps_diff_se"] / pr["crps_ref"],
                         "mase_change_pct": pr["mase_rel_change_pct"], "wape_change_pct": pr["wape_rel_change_pct"],
                         "wape_se_pct": 100 * pr["wape_diff_se"] / pr["wape_ref"]})
    pd.DataFrame(rows).to_csv(DATA / "raw_metrics_by_origin.csv", index=False)


if __name__ == "__main__":
    w, fc = load_raw()
    fig_practice(w, fc)
    fig_causal()
    fig_side_effects()
    fig_behaviour(w, fc)
    fig_leaderboard()
    fig_by_length(w, fc)
    fig_finetune()
    tables_from_raw(w, fc)
