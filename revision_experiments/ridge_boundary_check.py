"""Supplementary ridge-penalty sensitivity check (revision).

Reuses run_study.run_classic for ridge exactly (same splits, windows, features,
normal equations and validation selection) by widening run_study.LAMBDAS and
wrapping RidgeAcc.solve to record the validation MAE of every penalty and keep
the fitted weights. The test metric for each penalty is then computed with
run_study.score on the same test windows.

Writes ONLY to this directory. Does not touch results/results.jsonl.
"""
import json
import os
import sys
import time

import numpy as np

CB = "/workspace/classic_baselines"
sys.path.insert(0, CB)
os.chdir(CB)
import run_study as rs  # noqa: E402
from cl.data import knn_neighbors, load_series, node_scaler, split_series, window_starts  # noqa: E402
from cl.features import PRESETS, FeatureBuilder  # noqa: E402

OUT = "/workspace/classic_baselines-deliverables/revision_experiments"
OFFICIAL_LAMBDAS = [1e-8, 1e-6, 1e-4, 1e-2, 1e-1]
EXT_LAMBDAS = OFFICIAL_LAMBDAS + [1, 10, 100]
PRESET_LIST = ["L12", "L12_T", "L12_S", "L12_TS", "L36_TS", "L144_TS", "L288_TS"]
DATASETS = ["PEMS04", "PEMS08"]

# run_study defaults (argparse defaults in run_study.py)
CFG = dict(spd=288, eval_stride=6, val_stride=3, train_stride=1)

records = []  # (lam, Wm, b, val_mae)
_orig_solve = rs.RidgeAcc.solve


def logging_solve(self, lam):
    Wm, b = _orig_solve(self, lam)
    records.append([lam, Wm, b, None])
    return Wm, b


_orig_update = rs.NPAcc.update


def make_result_wrapper():
    # NPAcc.result is called once per lambda right after the validation loop over cache
    pass


rs.RidgeAcc.solve = logging_solve

# Wrap NPAcc.result to capture validation MAE: run_classic computes v = va_acc.result()["mae"].
# Test scoring also calls result(); we distinguish by call order: ridge solves all lambdas first,
# then for each lambda evaluates val. So after all solves, each result() until the next phase is val.
_orig_result = rs.NPAcc.result
state = {"phase": "val", "val_idx": 0}


def logging_result(self):
    r = _orig_result(self)
    if state["phase"] == "val" and state["val_idx"] < len(records):
        records[state["val_idx"]][3] = r["mae"]
        state["val_idx"] += 1
    return r


rs.NPAcc.result = logging_result

official = {}
for line in open(os.path.join(CB, "results/results.jsonl")):
    r = json.loads(line)
    if r["method"] == "ridge" and r["hist_steps"] == r["full_steps"]:
        official[(r["dataset"], r["preset"])] = r

rows = []
for ds in DATASETS:
    series = load_series(ds, "data")
    tr, va, te = split_series(series)
    n_tr, n_va = len(tr), len(va)
    for preset in PRESET_LIST:
        records.clear()
        state.update(phase="val", val_idx=0)
        rs.LAMBDAS = list(EXT_LAMBDAS)
        t0 = time.perf_counter()
        res = rs.run_classic(series, "ridge", preset, n_tr, 0, CFG)
        state["phase"] = "done"
        assert len(records) == len(EXT_LAMBDAS) and all(x[3] is not None for x in records)

        # rebuild test windows exactly as run_classic
        P = PRESETS[preset]
        mu, sd = node_scaler(tr)
        nbr = knn_neighbors(tr, 8)
        fb = FeatureBuilder(series, mu, sd, nbr, CFG["spd"], rs.H, P)
        test_e = n_tr + n_va + window_starts(len(te), rs.T, rs.H, CFG["eval_stride"]) + rs.T - 1

        per_lam = []
        for lam, Wm, b, v in records:
            tres, _, _ = rs.score(lambda X, Wm=Wm, b=b: X @ Wm + b, fb, test_e, mu, sd)
            per_lam.append(dict(lam=lam, val_mae=v, test_mae=tres["mae"], test_rmse=tres["rmse"]))

        off_set = [p for p in per_lam if p["lam"] in OFFICIAL_LAMBDAS]
        sel_off = min(off_set, key=lambda p: p["val_mae"])  # first min (same tie rule 'v < best')
        sel_ext = min(per_lam, key=lambda p: p["val_mae"])
        off = official.get((ds, preset), {})
        row = dict(
            dataset=ds, preset=preset, hist="full",
            per_lambda=per_lam,
            selected_official_grid=sel_off["lam"],
            selected_extended_grid=sel_ext["lam"],
            official_grid_boundary_selected=(sel_off["lam"] == OFFICIAL_LAMBDAS[-1]),
            extended_grid_boundary_selected=(sel_ext["lam"] == EXT_LAMBDAS[-1]),
            selection_changed=sel_off["lam"] != sel_ext["lam"],
            official_mae_val=off.get("mae_val"), official_test_mae=off.get("mae"),
            reproduced_mae_val=res["mae_val"], reproduced_test_mae=res["mae"],
            reproduced_matches_official=(abs(res["mae"] - off.get("mae", np.nan)) < 1e-9
                                         and abs(res["mae_val"] - off.get("mae_val", np.nan)) < 1e-9),
            n_test_windows=int(len(test_e)), seconds=time.perf_counter() - t0,
        )
        rows.append(row)
        print(ds, preset, "sel_off", sel_off["lam"], "sel_ext", sel_ext["lam"],
              "official test", off.get("mae"), "repro test", res["mae"],
              "match", row["reproduced_matches_official"], "%.1fs" % row["seconds"], flush=True)
        for p in per_lam:
            print("    lam=%-6g val=%.4f test=%.4f" % (p["lam"], p["val_mae"], p["test_mae"]))

with open(os.path.join(OUT, "ridge_penalty_boundary.json"), "w") as f:
    json.dump(rows, f, indent=1)
