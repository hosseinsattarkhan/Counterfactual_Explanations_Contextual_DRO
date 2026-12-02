"""Run the independent rational checker on every exact certificate of the 140 benchmark
instances and compare status and distance with the archived benchmark rows.

Usage:  python verify_certificates.py [results_directory]      (default: ../results)
Progress is appended to audit_progress.jsonl (the run can be resumed); the final summary
is written to audit_report.json.
"""
import sys, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import instances
from rational_core import certificate
from independent_audit import audit

res = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'results'
archived = {(r['actions'], r['case']): r for r in json.loads((res / 'final_results.json').read_text())['rows']}
progress = res / 'audit_progress.jsonl'
done = {}
if progress.exists():
    for line in progress.read_text().splitlines():
        d = json.loads(line); done[(d['actions'], d['case'])] = d
with progress.open('a') as f:
    for m, i, args in instances():
        if (m, i) in done:
            continue
        t = time.time()
        cert = certificate(*args)
        ok, msg = audit(*args, cert)
        row = archived[(m, i)]
        d = {'actions': m, 'case': i, 'status': cert['status'], 'accepted': bool(ok), 'message': msg,
             'matches_archive': row['exact_status'] == cert['status'] and row['distance'] == str(cert['distance']),
             'seconds': round(time.time() - t, 2)}
        f.write(json.dumps(d) + '\n'); f.flush(); done[(m, i)] = d
        print(m, i, d['status'], ok, d['seconds'], flush=True)
counts = {}
for d in done.values():
    counts[d['status']] = counts.get(d['status'], 0) + 1
report = {'instances': len(done),
          'certificates_accepted_by_independent_checker': sum(d['accepted'] for d in done.values()),
          'rejected': [d for d in done.values() if not d['accepted']],
          'status_counts': counts,
          'status_or_distance_differs_from_archive': [d for d in done.values() if not d['matches_archive']]}
(res / 'audit_report.json').write_text(json.dumps(report, indent=2))
print(json.dumps({k: v for k, v in report.items() if k not in ('rejected',)}, indent=2))
sys.exit(0 if not report['rejected'] and not report['status_or_distance_differs_from_archive'] else 1)
