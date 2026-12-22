"""Tables and figures for the linear / gradient-boosting vs deep study.

    python analyze.py [--in results/results.jsonl] [--tag main] [--eps 0.05]

Choose --eps (data-efficiency threshold) BEFORE looking at results.
Outputs: results/analysis.md, results/analysis.csv, results/figs/*.png
"""
import argparse
import os

import numpy as np
import pandas as pd


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def ms(m, s, d=2):
    return f"{m:.{d}f} ± {0.0 if np.isnan(s) else s:.{d}f}"


def name(method, preset):
    return method if not preset else f"{method}[{preset}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/results.jsonl")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--out_prefix", default="results/analysis")
    ap.add_argument("--no_figs", action="store_true")
    a = ap.parse_args()

    df = pd.read_json(a.inp, lines=True)
    df = df[df["tag"] == a.tag].copy()
    if df.empty:
        raise SystemExit(f"no rows with tag={a.tag}")
    df["preset"] = df["preset"].fillna("")
    df["name"] = [name(m, p) for m, p in zip(df.method, df.preset)]
    out, csv_rows = [], []
    deep = [m for m in ("lstm", "gcrnn") if m in set(df.method)]

    for ds in sorted(df.dataset.unique()):
        d = df[df.dataset == ds]
        full = int(d.full_steps.iloc[0])
        f = d[d.hist_steps == full]

        # Table 1: main comparison + cost
        order = ["persistence", "hist_avg", "ridge[L12]", "ridge[L12_TS]", "ridge[L288_TS]",
                 "lgbm[L12]", "lgbm[L12_TS]", "lgbm[L288_TS]"] + deep
        rows = []
        for n in order:
            r = f[f.name == n]
            if r.empty:
                continue
            rows.append({"model": n,
                         "MAE": ms(r.mae.mean(), r.mae.std()),
                         "RMSE": ms(r.rmse.mean(), r.rmse.std()),
                         "MAPE %": ms(r.mape.mean(), r.mape.std()),
                         "train s": f"{r.train_time.mean():.1f}",
                         "infer s/1k series": f"{r.infer_s_per_1k.mean():.3f}",
                         "params": int(r.n_params.mean()),
                         "n seeds": len(r)})
            csv_rows.append(dict(dataset=ds, name=n, mae=r.mae.mean(), rmse=r.rmse.mean()))
        out.append(f"## {ds}: main comparison, full training history (test split)\n\n"
                   "Deterministic models (persistence, hist_avg, ridge) have one run (std 0). "
                   "`params` for lgbm = total leaves; for ridge = coefficients.\n\n"
                   + md_table(pd.DataFrame(rows)))

        # Table 2: data efficiency
        hist_names = ["hist_avg", "ridge[L12_TS]", "lgbm[L12_TS]"] + deep
        h = d[d.name.isin(hist_names)]
        if h.hist_steps.nunique() > 1:
            piv = {}
            for n in hist_names:
                r = h[h.name == n]
                if r.empty:
                    continue
                piv[n] = {round(x, 2): ms(g.mae.mean(), g.mae.std())
                          for x, g in r.groupby("hist_days")}
            t = pd.DataFrame(piv).T.fillna("-")
            t.insert(0, "model", t.index)
            out.append(f"## {ds}: test MAE by training history (days)\n\n" + md_table(t))

            sat_rows = []
            for n in hist_names:
                if n == "hist_avg":
                    continue
                c = h[h.name == n].pivot_table(index="hist_days", columns="seed", values="mae")
                sats = []
                for sd_ in c.columns:
                    col = c[sd_].dropna()
                    if len(col) >= 2:
                        sats.append(col[col <= col.iloc[-1] * (1 + a.eps)].index.min())
                row = {"model": n,
                       f"days to within {a.eps:.0%} of own full-data MAE (median [min,max])":
                           f"{np.median(sats):.3g} [{np.min(sats):.3g}, {np.max(sats):.3g}]" if sats else "-"}
                if deep and n not in deep:
                    ref = f[f.method.isin(deep)].groupby("method").mae.mean().min()
                    ok = []
                    for sd_ in c.columns:
                        col = c[sd_].dropna()
                        hit = col[col <= ref]
                        ok.append(hit.index.min() if len(hit) else np.nan)
                    reached = int(np.sum(~np.isnan(ok)))
                    row["days to match best deep model's full-data MAE"] = (
                        "not reached" if reached == 0 else f"{np.nanmedian(ok):.3g} ({reached}/{len(ok)} seeds)")
                sat_rows.append(row)
            out.append(f"## {ds}: data-efficiency summary (eps = {a.eps})\n\n" + md_table(pd.DataFrame(sat_rows).fillna("-")))

        # Table 3 / 4: feature and lookback ablations
        for title, presets in [("feature groups (lookback 12)", ["L12", "L12_T", "L12_S", "L12_TS"]),
                               ("lookback length (with calendar + neighbour features)",
                                ["L12_TS", "L36_TS", "L144_TS", "L288_TS"])]:
            rows = []
            for p in presets:
                row = {"preset": p}
                for m in ("ridge", "lgbm"):
                    r = f[(f.method == m) & (f.preset == p)]
                    row[m] = ms(r.mae.mean(), r.mae.std()) if len(r) else "-"
                rows.append(row)
            out.append(f"## {ds}: ablation, {title} (test MAE)\n\n" + md_table(pd.DataFrame(rows)))

        # Table 5: per-horizon
        steps = [i for i in (3, 6, 12) if i <= len(f.mae_h.iloc[0])]
        rows = []
        for n in order:
            r = f[f.name == n]
            if r.empty:
                continue
            mh = np.mean(np.stack(r.mae_h.values), axis=0)
            rows.append({"model": n, **{f"MAE h{i}": f"{mh[i - 1]:.2f}" for i in steps}})
        out.append(f"## {ds}: MAE at forecast steps\n\n" + md_table(pd.DataFrame(rows)))

    text = "\n\n".join(out) + "\n"
    os.makedirs(os.path.dirname(a.out_prefix) or ".", exist_ok=True)
    open(a.out_prefix + ".md", "w").write(text)
    pd.DataFrame(csv_rows).to_csv(a.out_prefix + ".csv", index=False)
    print(text)

    if a.no_figs:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping figures")
        return
    figdir = os.path.join(os.path.dirname(a.out_prefix) or ".", "figs")
    os.makedirs(figdir, exist_ok=True)
    for ds in sorted(df.dataset.unique()):
        d = df[df.dataset == ds]
        full = int(d.full_steps.iloc[0])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        ax = axes[0]
        for n in ["hist_avg", "ridge[L12_TS]", "lgbm[L12_TS]"] + deep:
            r = d[d.name == n]
            if r.hist_steps.nunique() > 1:
                c = r.pivot_table(index="hist_days", columns="seed", values="mae")
                ax.errorbar(c.index, c.mean(axis=1), yerr=c.std(axis=1).fillna(0), marker="o",
                            capsize=2, label=n)
        pr = d[(d.name == "persistence") & (d.hist_steps == full)]
        if len(pr):
            ax.axhline(pr.mae.mean(), ls="--", color="gray", label="persistence")
        ax.set_xscale("log")
        ax.set_xlabel("Training history (days)")
        ax.set_ylabel("Test MAE")
        ax.set_title(f"{ds}: data efficiency")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        ax = axes[1]
        f = d[d.hist_steps == full]
        names = [n for n in ["persistence", "hist_avg", "ridge[L12]", "ridge[L12_TS]", "ridge[L288_TS]",
                             "lgbm[L12]", "lgbm[L12_TS]", "lgbm[L288_TS]"] + deep if n in set(f.name)]
        vals = [f[f.name == n].mae.mean() for n in names]
        errs = [f[f.name == n].mae.std() if len(f[f.name == n]) > 1 else 0 for n in names]
        ax.barh(range(len(names)), vals, xerr=np.nan_to_num(errs))
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Test MAE (full history)")
        ax.set_title(f"{ds}: main comparison")
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, f"{ds}_summary.png"), dpi=150)
        plt.close(fig)
    print(f"figures written to {figdir}")


if __name__ == "__main__":
    main()
