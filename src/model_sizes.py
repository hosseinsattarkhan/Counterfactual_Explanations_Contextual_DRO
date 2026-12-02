"""Model-size comparison: number of partition entries of the exact certificate versus
the number of binary variables of the MILP, by action count.

Usage:  python model_sizes.py [results_directory]       (default: ../results)
The MILP binary counts are read from final_results.json; the partition sizes are
recomputed. Writes model_sizes.json to the results directory.
"""
import sys, json, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import instances
from rational_core import certificate
res = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'results'
rows = json.loads((res / 'final_results.json').read_text())['rows']
parts = {}
for m, i, args in instances():
    parts.setdefault(m, []).append(len(certificate(*args)['partition']))
out = {}
for m, v in parts.items():
    bins = [r['milp_binary_vars'] for r in rows if r['actions'] == m]
    out[str(m)] = {'median_partition_entries': st.median(v), 'max_partition_entries': max(v),
                   'median_milp_binary_vars': st.median(bins), 'max_milp_binary_vars': max(bins)}
(res / 'model_sizes.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
