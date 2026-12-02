"""Small repeated-timing check: 3 instances (cases 0-2) at each of 2, 8, 20, 40 actions, 3 repeats each.

Usage:  python repeated_timings.py [output_directory]     (default: ../rerun)
"""
import sys, time, json, statistics
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import instances, direct_milp
from rational_core import certificate
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'rerun'
out.mkdir(parents=True, exist_ok=True)
results = []
for m, i, args in instances():
    if m not in (2, 8, 20, 40) or i not in (0, 1, 2):
        continue
    for repeat in range(3):
        t = time.perf_counter_ns(); certificate(*args); exact = (time.perf_counter_ns() - t) / 1e6
        alt = direct_milp(*args)
        results.append({'actions': m, 'case': i, 'repeat': repeat, 'exact_ms': exact, 'milp_total_ms': alt['build_ms'] + alt['solve_ms']})
summary = {str(m): {'n_instances': 3, 'n_repeats_per_instance': 3,
                    'median_exact_ms': statistics.median(z['exact_ms'] for z in results if z['actions'] == m),
                    'median_milp_ms': statistics.median(z['milp_total_ms'] for z in results if z['actions'] == m)} for m in (2, 8, 20, 40)}
(out / 'repeated_timings.json').write_text(json.dumps({'rows': results, 'summary': summary}, indent=2))
print(summary)
