"""Summarize benchmark rows: medians, percentile-bootstrap intervals over instances, status counts.

Usage:  python analyze.py [results_directory]        (default: ../results)
The bootstrap uses 2,000 resamples of the instances within each size (seed 44).
"""
import json, statistics, random, sys
from pathlib import Path
p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'results'
rows = json.loads((p / 'final_results.json').read_text())['rows']
rng = random.Random(44)
summary = {}
for m in sorted(set(z['actions'] for z in rows)):
    a = [z for z in rows if z['actions'] == m]; n = len(a)
    med = lambda k: statistics.median(x[k] for x in a)
    def ci(k):
        vals = [x[k] for x in a]
        boots = sorted(statistics.median(rng.choices(vals, k=n)) for _ in range(2000))
        return [round(boots[49], 3), round(boots[1949], 3)]
    statuses = {s: sum(z['exact_status'] == s for z in a) for s in ('OPTIMUM', 'INFIMUM_ONLY', 'INFEASIBLE_PROVED')}
    summary[str(m)] = {'n': n, 'agreements': sum(z['agree'] for z in a), 'feasible_n': sum(z['distance'] != 'None' for z in a),
                       'status_counts': statuses,
                       'median_exact_ms': round(med('exact_ms'), 3), 'exact_median_95pct_bootstrap_ci_ms': ci('exact_ms'),
                       'median_milp_end_to_end_ms': round(med('milp_total_ms'), 3), 'milp_median_95pct_bootstrap_ci_ms': ci('milp_total_ms'),
                       'median_build_ms': round(med('milp_build_ms'), 3), 'median_solve_ms': round(med('milp_solve_ms'), 3),
                       'median_pairwise_time_ratio_milp_over_exact': round(statistics.median(x['milp_total_ms'] / x['exact_ms'] for x in a), 3)}
result = {'design': '140 synthetic instances; single timing per instance; bootstrap intervals reflect between-instance variability, not machine-run uncertainty',
          'summary': summary, 'mismatches': [z for z in rows if not z['agree']]}
(p / 'statistical_summary.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
