#!/usr/bin/env python3
"""Build publication-quality tables and figures from official results.jsonl.

Aggregation matches analyze.py (tag=main, eps=0.05, mean±std over seeds).
Do not point this at results/smoke.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Shared naming / formatting (keep in lockstep with analyze.py)
# ---------------------------------------------------------------------------
EPS_DEFAULT = 0.05
MAIN_ORDER = [
    "persistence", "hist_avg",
    "ridge[L12]", "ridge[L12_TS]", "ridge[L288_TS]",
    "lgbm[L12]", "lgbm[L12_TS]", "lgbm[L288_TS]",
    "lstm", "gcrnn",
]
HIST_NAMES = ["hist_avg", "ridge[L12_TS]", "lgbm[L12_TS]", "lstm", "gcrnn"]
FEAT_PRESETS = ["L12", "L12_T", "L12_S", "L12_TS"]
LOOK_PRESETS = ["L12_TS", "L36_TS", "L144_TS", "L288_TS"]
HORIZON_STEPS = (3, 6, 12)

# Display labels for figures (tables keep the analyze.py names)
DISPLAY = {
    "persistence": "Persistence",
    "hist_avg": "Historical average",
    "ridge[L12]": "Ridge (L12)",
    "ridge[L12_T]": "Ridge (L12+cal.)",
    "ridge[L12_S]": "Ridge (L12+nbr.)",
    "ridge[L12_TS]": "Ridge (L12+cal.+nbr.)",
    "ridge[L36_TS]": "Ridge (L36+cal.+nbr.)",
    "ridge[L144_TS]": "Ridge (L144+cal.+nbr.)",
    "ridge[L288_TS]": "Ridge (L288+cal.+nbr.)",
    "lgbm[L12]": "GBM (L12)",
    "lgbm[L12_T]": "GBM (L12+cal.)",
    "lgbm[L12_S]": "GBM (L12+nbr.)",
    "lgbm[L12_TS]": "GBM (L12+cal.+nbr.)",
    "lgbm[L36_TS]": "GBM (L36+cal.+nbr.)",
    "lgbm[L144_TS]": "GBM (L144+cal.+nbr.)",
    "lgbm[L288_TS]": "GBM (L288+cal.+nbr.)",
    "lstm": "LSTM",
    "gcrnn": "Graph RNN",
}

# Paul Tol bright / muted mix, colorblind-safer than default C0–C9
COLORS = {
    "persistence": "#BBBBBB",
    "hist_avg": "#44AA99",
    "ridge[L12]": "#88CCEE",
    "ridge[L12_T]": "#6699CC",
    "ridge[L12_S]": "#4477AA",
    "ridge[L12_TS]": "#332288",
    "ridge[L36_TS]": "#332288",
    "ridge[L144_TS]": "#332288",
    "ridge[L288_TS]": "#332288",
    "lgbm[L12]": "#EEDD88",
    "lgbm[L12_T]": "#EECC66",
    "lgbm[L12_S]": "#CCBB44",
    "lgbm[L12_TS]": "#CC6677",
    "lgbm[L36_TS]": "#CC6677",
    "lgbm[L144_TS]": "#CC6677",
    "lgbm[L288_TS]": "#AA3377",
    "lstm": "#DDCC77",
    "gcrnn": "#882255",
}
# Distinct colors for the families that appear together in efficiency curves
CURVE_COLORS = {
    "hist_avg": "#44AA99",
    "ridge[L12_TS]": "#332288",
    "lgbm[L12_TS]": "#CC6677",
    "lstm": "#DDCC77",
    "gcrnn": "#882255",
    "persistence": "#888888",
}
CURVE_MARKERS = {
    "hist_avg": "s",
    "ridge[L12_TS]": "o",
    "lgbm[L12_TS]": "D",
    "lstm": "^",
    "gcrnn": "v",
    "persistence": "None",
}


def name(method, preset):
    return method if not preset else f"{method}[{preset}]"


def ms(m, s, d=2):
    if s is None or (isinstance(s, float) and (np.isnan(s) or s == 0.0)):
        return f"{m:.{d}f}"
    return f"{m:.{d}f} ± {s:.{d}f}"


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def load_official(path, tag="main"):
    df = pd.read_json(path, lines=True)
    if "tag" not in df.columns:
        raise SystemExit(f"{path} has no 'tag' column")
    df = df[df["tag"] == tag].copy()
    if df.empty:
        raise SystemExit(f"no rows with tag={tag} in {path}")
    # Guard against accidentally including smoke/synthetic data
    bad = set(df.dataset.unique()) & {"SYN_A", "SYN", "smoke"}
    if bad:
        raise SystemExit(f"refusing to build paper materials from synthetic datasets: {bad}")
    df["preset"] = df["preset"].fillna("")
    df["name"] = [name(m, p) for m, p in zip(df.method, df.preset)]
    return df


def group_mean_std(r, col):
    # Fixed 2026-12-09: ternary was bound wrongly (single-run models got a tuple as std).
    return float(r[col].mean()), (float(r[col].std()) if len(r) > 1 else 0.0)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def dataset_stats_table():
    """Static verified facts about the official files (not from jsonl)."""
    return pd.DataFrame([
        {
            "dataset": "PEMS04",
            "domain": "Traffic flow (PeMS District 4)",
            "nodes": 307,
            "interval": "5 min",
            "timesteps": 16992,
            "days": 59.0,
            "period": "1 January 2018 – 28 February 2018",
            "train/val/test steps": "10195 / 3398 / 3399",
            "train/val/test days": "35.40 / 11.80 / 11.80",
            "test windows (stride 6)": 563,
            "flow min/max/mean": "0.0 / 919.0 / 211.7008",
            "flow zero fraction": "0.01590",
        },
        {
            "dataset": "PEMS08",
            "domain": "Traffic flow (PeMS District 8)",
            "nodes": 170,
            "interval": "5 min",
            "timesteps": 17856,
            "days": 62.0,
            "period": "1 July 2016 – 31 August 2016",
            "train/val/test steps": "10713 / 3571 / 3572",
            "train/val/test days": "37.20 / 12.40 / 12.40",
            "test windows (stride 6)": 592,
            "flow min/max/mean": "0.0 / 1147.0 / 230.6807",
            "flow zero fraction": "0.00348",
        },
    ])


def build_tables(df, eps):
    """Return list of (stem, dataframe, caption, section) and markdown text."""
    pieces = []
    md = []
    ds_stats = dataset_stats_table()
    present = set(df.dataset.unique())
    ds_stats_out = ds_stats[ds_stats.dataset.isin(present)].copy()
    pieces.append(("dataset_stats", ds_stats_out, "Dataset statistics used in Section 3.1.", "3.1"))
    md.append("## Dataset statistics (Section 3.1)\n\n" + md_table(ds_stats_out))

    for ds in sorted(df.dataset.unique()):
        d = df[df.dataset == ds]
        full = int(d.full_steps.iloc[0])
        f = d[d.hist_steps == full]
        deep = [m for m in ("lstm", "gcrnn") if m in set(df.method)]

        # 5.1 / 5.2 main + cost
        rows = []
        raw_rows = []
        for n in MAIN_ORDER:
            r = f[f.name == n]
            if r.empty:
                continue
            mae_m, mae_s = group_mean_std(r, "mae")
            rmse_m, rmse_s = group_mean_std(r, "rmse")
            mape_m, mape_s = group_mean_std(r, "mape")
            rows.append({
                "model": n,
                "MAE": ms(mae_m, mae_s),
                "RMSE": ms(rmse_m, rmse_s),
                "MAPE %": ms(mape_m, mape_s),
                "train s": f"{r.train_time.mean():.1f}",
                "infer s/1k series": f"{r.infer_s_per_1k.mean():.3f}",
                "params": int(round(r.n_params.mean())),
                "n seeds": len(r),
            })
            raw_rows.append({
                "dataset": ds, "model": n,
                "mae_mean": mae_m, "mae_std": mae_s,
                "rmse_mean": rmse_m, "rmse_std": rmse_s,
                "mape_mean": mape_m, "mape_std": mape_s,
                "train_s_mean": float(r.train_time.mean()),
                "infer_s_per_1k_mean": float(r.infer_s_per_1k.mean()),
                "params": int(round(r.n_params.mean())),
                "n_seeds": len(r),
            })
        t_main = pd.DataFrame(rows)
        t_main_raw = pd.DataFrame(raw_rows)
        pieces.append((f"{ds}_main_comparison", t_main,
                       f"{ds}: main comparison, full training history (test split). "
                       "Deterministic models have one run; GBM and deep models are mean ± std over seeds.",
                       "5.1"))
        pieces.append((f"{ds}_main_comparison_numeric", t_main_raw,
                       f"{ds}: numeric means and standard deviations for Section 5.1–5.2.",
                       "5.1-5.2"))
        md.append(f"## {ds}: main comparison, full training history (test split) — Section 5.1 / 5.2\n\n"
                  "Deterministic models (persistence, hist_avg, ridge) have one run. "
                  "`params` for lgbm = total leaves; for ridge = coefficients; for deep models = trainable parameters.\n\n"
                  + md_table(t_main))

        # 5.3 data efficiency
        h = d[d.name.isin(HIST_NAMES)]
        if h.hist_steps.nunique() > 1:
            piv = {}
            for n in [n for n in HIST_NAMES if n in set(h.name)]:
                r = h[h.name == n]
                piv[n] = {round(x, 2): ms(*group_mean_std(g, "mae"))
                          for x, g in r.groupby("hist_days")}
            t = pd.DataFrame(piv).T
            t.insert(0, "model", t.index)
            t = t.reset_index(drop=True)
            pieces.append((f"{ds}_data_efficiency_mae", t,
                           f"{ds}: test MAE by training history (days).", "5.3"))
            md.append(f"## {ds}: test MAE by training history (days) — Section 5.3\n\n" + md_table(t))

            sat_rows = []
            for n in [n for n in HIST_NAMES if n != "hist_avg" and n in set(h.name)]:
                c = h[h.name == n].pivot_table(index="hist_days", columns="seed", values="mae")
                sats = []
                for sd_ in c.columns:
                    col = c[sd_].dropna()
                    if len(col) >= 2:
                        sats.append(col[col <= col.iloc[-1] * (1 + eps)].index.min())
                row = {"model": n,
                       f"days to within {eps:.0%} of own full-data MAE (median [min,max])":
                           f"{np.median(sats):.3g} [{np.min(sats):.3g}, {np.max(sats):.3g}]" if sats else "-"}
                if deep and n not in deep:
                    ref = f[f.method.isin(deep)].groupby("method").mae.mean().min()
                    if np.isnan(ref) or f[f.method.isin(deep)].empty:
                        row["days to match best deep model's full-data MAE"] = "deep results not available"
                    else:
                        ok = []
                        for sd_ in c.columns:
                            col = c[sd_].dropna()
                            hit = col[col <= ref]
                            ok.append(hit.index.min() if len(hit) else np.nan)
                        reached = int(np.sum(~np.isnan(ok)))
                        row["days to match best deep model's full-data MAE"] = (
                            "not reached" if reached == 0 else f"{np.nanmedian(ok):.3g} ({reached}/{len(ok)} seeds)")
                sat_rows.append(row)
            t_sat = pd.DataFrame(sat_rows).fillna("-")
            pieces.append((f"{ds}_data_efficiency_summary", t_sat,
                           f"{ds}: data-efficiency summary (eps = {eps}).", "5.3"))
            md.append(f"## {ds}: data-efficiency summary (eps = {eps}) — Section 5.3\n\n" + md_table(t_sat))

        # 5.4 ablations
        for title, presets, stem in [
            ("feature groups (lookback 12)", FEAT_PRESETS, "feature_ablation"),
            ("lookback length (with calendar + neighbour features)", LOOK_PRESETS, "lookback_ablation"),
        ]:
            rows = []
            raw = []
            for p in presets:
                row = {"preset": p}
                raw_row = {"dataset": ds, "preset": p}
                for m in ("ridge", "lgbm"):
                    r = f[(f.method == m) & (f.preset == p)]
                    if len(r):
                        mm, ss = group_mean_std(r, "mae")
                        row[m] = ms(mm, ss)
                        raw_row[f"{m}_mae_mean"] = mm
                        raw_row[f"{m}_mae_std"] = ss
                    else:
                        row[m] = "-"
                rows.append(row)
                raw.append(raw_row)
            t = pd.DataFrame(rows)
            pieces.append((f"{ds}_{stem}", t, f"{ds}: ablation, {title} (test MAE).", "5.4"))
            pieces.append((f"{ds}_{stem}_numeric", pd.DataFrame(raw),
                           f"{ds}: numeric ablation, {title}.", "5.4"))
            md.append(f"## {ds}: ablation, {title} (test MAE) — Section 5.4\n\n" + md_table(t))

        # 5.5 per-horizon
        if "mae_h" not in f.columns or f.mae_h.isna().all():
            continue
        # mae_h may be list-like
        sample = f.dropna(subset=["mae_h"])
        if sample.empty:
            continue
        n_h = len(sample.mae_h.iloc[0])
        steps = [i for i in HORIZON_STEPS if i <= n_h]
        rows = []
        raw = []
        for n in MAIN_ORDER:
            r = f[f.name == n]
            if r.empty:
                continue
            mh = np.mean(np.stack(r.mae_h.values), axis=0)
            rows.append({"model": n, **{f"MAE h{i}": f"{mh[i - 1]:.2f}" for i in steps}})
            raw.append({"dataset": ds, "model": n, **{f"mae_h{i}": float(mh[i - 1]) for i in steps}})
        t = pd.DataFrame(rows)
        pieces.append((f"{ds}_per_horizon", t, f"{ds}: MAE at forecast steps {steps}.", "5.5"))
        pieces.append((f"{ds}_per_horizon_numeric", pd.DataFrame(raw),
                       f"{ds}: numeric per-horizon MAE.", "5.5"))
        md.append(f"## {ds}: MAE at forecast steps — Section 5.5\n\n" + md_table(t))

    return pieces, "\n\n".join(md) + "\n"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams
    rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.4,
        "legend.frameon": False,
    })
    return plt


def savefig(fig, outdir, stem):
    png = outdir / f"{stem}.png"
    pdf = outdir / f"{stem}.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt = fig.canvas.manager  # noqa: keep fig until close
    return png, pdf


def fig_main_comparison(plt, df, outdir):
    datasets = sorted(df.dataset.unique())
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(7.2 if n > 1 else 3.6, 3.6), sharey=False)
    if n == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        d = df[df.dataset == ds]
        full = int(d.full_steps.iloc[0])
        f = d[d.hist_steps == full]
        names = [n for n in MAIN_ORDER if n in set(f.name)]
        vals = [f[f.name == n].mae.mean() for n in names]
        errs = [f[f.name == n].mae.std() if len(f[f.name == n]) > 1 else 0.0 for n in names]
        colors = [COLORS.get(n, "#555555") for n in names]
        y = np.arange(len(names))
        ax.barh(y, vals, xerr=np.nan_to_num(errs), color=colors, edgecolor="black",
                linewidth=0.3, capsize=2, height=0.7, error_kw={"elinewidth": 0.7})
        ax.set_yticks(y)
        ax.set_yticklabels([DISPLAY.get(n, n) for n in names])
        ax.invert_yaxis()
        ax.set_xlabel("Test MAE")
        ax.set_title(ds)
    fig.tight_layout()
    paths = savefig(fig, outdir, "fig_main_comparison")
    plt.close(fig)
    return paths


def fig_cost(plt, df, outdir):
    datasets = sorted(df.dataset.unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8))
    # Use full-history only; plot both datasets as grouped bars if both present
    names_all = []
    for ds in datasets:
        d = df[df.dataset == ds]
        full = int(d.full_steps.iloc[0])
        f = d[d.hist_steps == full]
        names_all = [n for n in MAIN_ORDER if n in set(f.name)]
        break
    x = np.arange(len(names_all))
    width = 0.38 if len(datasets) == 2 else 0.6
    for i, ds in enumerate(datasets):
        d = df[df.dataset == ds]
        full = int(d.full_steps.iloc[0])
        f = d[d.hist_steps == full]
        train = [f[f.name == n].train_time.mean() if n in set(f.name) else np.nan for n in names_all]
        infer = [f[f.name == n].infer_s_per_1k.mean() if n in set(f.name) else np.nan for n in names_all]
        offset = (i - (len(datasets) - 1) / 2) * width
        axes[0].bar(x + offset, train, width=width, label=ds, edgecolor="black", linewidth=0.3)
        axes[1].bar(x + offset, infer, width=width, label=ds, edgecolor="black", linewidth=0.3)
    labels = [DISPLAY.get(n, n) for n in names_all]
    for ax, ylab, title in zip(
        axes,
        ["Training wall-clock (s)", "Inference (s / 1000 node-windows)"],
        ["Training time", "Inference time"],
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=40, ha="right")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        # Fixed 2026-12-09: symlog(linthresh=1) rendered the inference panel on a
        # shifted linear scale ("+3.9e-2" offset, labels 0 and 1e-12). Use log axes.
        ax.set_yscale("log")
        ax.legend()
    fig.tight_layout()
    paths = savefig(fig, outdir, "fig_cost")
    plt.close(fig)
    return paths


def fig_data_efficiency(plt, df, outdir):
    datasets = sorted(df.dataset.unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.2 if len(datasets) > 1 else 3.6, 3.5), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        d = df[df.dataset == ds]
        full = int(d.full_steps.iloc[0])
        plotted = False
        for n in HIST_NAMES:
            r = d[d.name == n]
            if r.empty or r.hist_steps.nunique() <= 1:
                continue
            c = r.pivot_table(index="hist_days", columns="seed", values="mae")
            ax.errorbar(
                c.index, c.mean(axis=1), yerr=c.std(axis=1).fillna(0),
                marker=CURVE_MARKERS.get(n, "o"), color=CURVE_COLORS.get(n, None),
                capsize=2, label=DISPLAY.get(n, n), markersize=4,
            )
            plotted = True
        pr = d[(d.name == "persistence") & (d.hist_steps == full)]
        if len(pr):
            ax.axhline(pr.mae.mean(), ls="--", color=CURVE_COLORS["persistence"],
                       label="Persistence")
        ax.set_xscale("log")
        ax.set_xlabel("Training history (days)")
        ax.set_ylabel("Test MAE")
        ax.set_title(ds)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    paths = savefig(fig, outdir, "fig_data_efficiency")
    plt.close(fig)
    return paths


def fig_feature_ablation(plt, df, outdir):
    datasets = sorted(df.dataset.unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.2 if len(datasets) > 1 else 3.6, 3.3), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    labels = {
        "L12": "Lags only",
        "L12_T": "+ calendar",
        "L12_S": "+ neighbour",
        "L12_TS": "+ both",
    }
    x = np.arange(len(FEAT_PRESETS))
    width = 0.38
    for ax, ds in zip(axes, datasets):
        d = df[df.dataset == ds]
        full = int(d.full_steps.iloc[0])
        f = d[d.hist_steps == full]
        for i, m, color in ((0, "ridge", COLORS["ridge[L12_TS]"]), (1, "lgbm", COLORS["lgbm[L12_TS]"])):
            means, stds = [], []
            for p in FEAT_PRESETS:
                r = f[(f.method == m) & (f.preset == p)]
                if r.empty:
                    means.append(np.nan); stds.append(0)
                else:
                    means.append(r.mae.mean()); stds.append(r.mae.std() if len(r) > 1 else 0)
            ax.bar(x + (i - 0.5) * width, means, width=width, yerr=np.nan_to_num(stds),
                   color=color, edgecolor="black", linewidth=0.3, capsize=2,
                   label="Ridge" if m == "ridge" else "GBM", error_kw={"elinewidth": 0.7})
        ax.set_xticks(x)
        ax.set_xticklabels([labels[p] for p in FEAT_PRESETS], rotation=15, ha="right")
        ax.set_ylabel("Test MAE")
        ax.set_title(ds)
        ax.legend()
    fig.tight_layout()
    paths = savefig(fig, outdir, "fig_feature_ablation")
    plt.close(fig)
    return paths


def fig_lookback(plt, df, outdir):
    datasets = sorted(df.dataset.unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.2 if len(datasets) > 1 else 3.6, 3.3), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    lags = [12, 36, 144, 288]
    for ax, ds in zip(axes, datasets):
        d = df[df.dataset == ds]
        full = int(d.full_steps.iloc[0])
        f = d[d.hist_steps == full]
        for m, color, marker, lab in (
            ("ridge", COLORS["ridge[L12_TS]"], "o", "Ridge"),
            ("lgbm", COLORS["lgbm[L12_TS]"], "D", "GBM"),
        ):
            means, stds = [], []
            for p in LOOK_PRESETS:
                r = f[(f.method == m) & (f.preset == p)]
                if r.empty:
                    means.append(np.nan); stds.append(0)
                else:
                    means.append(r.mae.mean()); stds.append(r.mae.std() if len(r) > 1 else 0)
            ax.errorbar(lags, means, yerr=np.nan_to_num(stds), marker=marker, color=color,
                        capsize=2, label=lab, markersize=5)
        ax.set_xscale("log", base=2)
        ax.set_xticks(lags)
        ax.set_xticklabels([str(v) for v in lags])
        ax.set_xlabel("Lookback L (steps)")
        ax.set_ylabel("Test MAE")
        ax.set_title(ds)
        ax.legend()
    fig.tight_layout()
    paths = savefig(fig, outdir, "fig_lookback")
    plt.close(fig)
    return paths


def fig_horizon(plt, df, outdir):
    datasets = sorted(df.dataset.unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.2 if len(datasets) > 1 else 3.6, 3.5), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    steps = list(HORIZON_STEPS)
    for ax, ds in zip(axes, datasets):
        d = df[df.dataset == ds]
        full = int(d.full_steps.iloc[0])
        f = d[d.hist_steps == full]
        for n in MAIN_ORDER:
            r = f[f.name == n]
            if r.empty or "mae_h" not in r.columns:
                continue
            mh = np.mean(np.stack(r.mae_h.values), axis=0)
            ys = [mh[i - 1] for i in steps]
            ax.plot(steps, ys, marker=CURVE_MARKERS.get(n, "o"),
                    color=COLORS.get(n, None), label=DISPLAY.get(n, n), markersize=5)
        ax.set_xticks(steps)
        ax.set_xticklabels([f"{s} ({s*5} min)" for s in steps])
        ax.set_xlabel("Forecast step")
        ax.set_ylabel("Test MAE")
        ax.set_title(ds)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    paths = savefig(fig, outdir, "fig_horizon")
    plt.close(fig)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="/workspace/classic_baselines/results/results.jsonl")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--eps", type=float, default=EPS_DEFAULT)
    ap.add_argument("--out", default="/workspace/classic_baselines-deliverables")
    a = ap.parse_args()

    out = Path(a.out)
    figdir = out / "figures"
    tabdir = out / "tables"
    figdir.mkdir(parents=True, exist_ok=True)
    tabdir.mkdir(parents=True, exist_ok=True)

    df = load_official(a.inp, a.tag)
    print(f"loaded {len(df)} official rows from {a.inp} "
          f"(datasets={sorted(df.dataset.unique())}, methods={sorted(df.method.unique())})")

    pieces, md = build_tables(df, a.eps)
    combined_path = tabdir / "all_tables.md"
    header = (
        "# Official result tables\n\n"
        f"Source: `{a.inp}` (tag={a.tag}, eps={a.eps}). "
        "Aggregation follows `analyze.py`. Synthetic/smoke numbers are excluded.\n\n"
    )
    combined_path.write_text(header + md)
    for stem, t, caption, section in pieces:
        csv_path = tabdir / f"{stem}.csv"
        md_path = tabdir / f"{stem}.md"
        t.to_csv(csv_path, index=False)
        md_path.write_text(f"# {stem}\n\n{caption} (section {section})\n\n{md_table(t)}\n")
        print(f"table {stem}: {csv_path}")

    plt = setup_mpl()
    made = []
    for fn in (fig_main_comparison, fig_cost, fig_data_efficiency,
               fig_feature_ablation, fig_lookback, fig_horizon):
        try:
            png, pdf = fn(plt, df, figdir)
            made.append((png, pdf))
            print(f"figure {png.name} / {pdf.name}")
        except Exception as e:
            print(f"figure {fn.__name__} failed: {e}", file=sys.stderr)
            raise
    print(f"wrote {len(pieces)} table files and {len(made)} figures to {out}")


if __name__ == "__main__":
    main()
