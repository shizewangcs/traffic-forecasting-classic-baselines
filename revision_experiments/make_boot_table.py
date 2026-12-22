import json
rows = json.load(open('block_bootstrap_results.json'))
out = ["# Moving-block bootstrap over test evaluation windows (paired)", "",
       "Difference = MAE(model A) - MAE(model B) on the official test windows (eval stride 6).",
       "Block lengths in evaluation windows: 6h=12, 12h=24, 1 day=48, 2 days=96. 10,000 resamples.",
       "95% CI = percentile interval. p = two-sided, re-centred bootstrap (minimum resolvable ~0.0002).",
       "Only models whose test predictions could be regenerated are included. Deep models (LSTM, GCRNN): no saved weights, not included.", "",
       "| dataset | model A | model B | block | diff A-B | 95% CI | p |", "|---|---|---|---|---|---|---|"]
for r in rows:
    p = '<0.0002' if r['p_two_sided'] < 0.0002 else '%.4f' % r['p_two_sided']
    out.append("| %s | %s | %s | %s | %+.3f | [%+.3f, %+.3f] | %s |" % (
        r['dataset'], r['model_a'], r['model_b'], r['block'], r['diff_mae_a_minus_b'], r['ci95_low'], r['ci95_high'], p))
open('block_bootstrap_results.md', 'w').write("\n".join(out) + "\n")
