import json
rows = json.load(open('ridge_penalty_boundary.json'))
L = ['1e-8', '1e-6', '1e-4', '1e-2', '1e-1', '1', '10', '100']
out = ["# Ridge penalty sensitivity (SUPPLEMENTARY check, not a replacement of the official protocol)", "",
       "Official grid: [1e-8, 1e-6, 1e-4, 1e-2, 1e-1]. Extended grid adds 1, 10, 100. Full training history.",
       "Cells: validation MAE / test MAE. Selection = lowest validation MAE (same rule as run_study.py).", "",
       "| dataset | preset | " + " | ".join(L) + " | selected (official grid) | selected (extended grid) | 0.1 = boundary optimum? | official test MAE | reproduced test MAE | match |",
       "|" + "---|" * (len(L) + 8)]
for r in rows:
    cells = []
    for p in r['per_lambda']:
        s = '%.4f / %.4f' % (p['val_mae'], p['test_mae'])
        if p['lam'] == r['selected_extended_grid']:
            s = '**' + s + '**'
        cells.append(s)
    out.append("| %s | %s | " % (r['dataset'], r['preset']) + " | ".join(cells) +
               " | %g | %g | %s | %.4f | %.4f | %s |" % (
                   r['selected_official_grid'], r['selected_extended_grid'],
                   'yes' if r['official_grid_boundary_selected'] else 'no',
                   r['official_test_mae'], r['reproduced_test_mae'], r['reproduced_matches_official']))
open('ridge_penalty_boundary.md', 'w').write("\n".join(out) + "\n")
