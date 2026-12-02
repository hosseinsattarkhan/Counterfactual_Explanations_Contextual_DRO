"""Benchmark: exact rational certificates versus a direct score-inequality MILP.

Instances: scalar context on [-2, 2], two scenarios, rational data, m in {2,4,8,12,20,40}
actions (25 instances each, 15 for m = 40; 140 in total), generated from seed 2026111708.
The MILP (SciPy/HiGHS) enforces target-versus-competitor score inequalities at the two
shift endpoints and at internal robust-score kinks, with binary variables selecting
primitive linearity cells (predictor clipping and score kinks). It does not use the
feasible-interval partition of the exact method. It computes the infimum over cell
closures and cannot decide strict-tie attainment, which is established by the exact method.

Usage:  python benchmark.py [output_directory]       (default: ../rerun)
"""
import sys, time, json, random, statistics, platform, resource
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rational_core import certificate
from independent_audit import score, stable

PLAN = [(2, 25), (4, 25), (8, 25), (12, 25), (20, 25), (40, 15)]
SEED = 2026111708

def clipped(x,b,w):return max(F(0),min(F(1),b+w*x))
def constraints_for_cell(costs,target,l,h,b,w,r,s):
    # Enumerate primitive score kinks, NOT pairwise crossing roots and NOT feasible intervals.
    def values(x):
        p=clipped(x,b,w);qa=max(F(0),p-s/2);qb=min(F(1),p+s/2)
        return qa,qb
    qa,qb=values((l+h)/2)
    ks=[k for k in (r/2,1-r/2) if 0<=k<=1 and qa<k<qb]
    conditions=[]
    for j in range(len(costs)):
        if j==target:continue
        for typ,k in [('left',None),('right',None)]+[('kink',k) for k in ks]:
            def margin(x):
                aa,bb=values(x);q=aa if typ=='left' else bb if typ=='right' else k
                return score(costs[j],q,r)-score(costs[target],q,r)
            ml,mh=margin(l),margin(h)
            # strict ties for j<target: an identically zero margin makes entire cell infeasible
            if j<target and ml==mh==0:return None
            slope=(mh-ml)/(h-l) if h>l else F(0)
            intercept=ml-slope*l
            conditions.append((slope,intercept))
    return conditions

def direct_milp(costs,target,x0,lo,hi,b,w,r,s,time_limit=12):
    start=time.perf_counter_ns()
    # Primitive breakpoints only: predictor clipping and movement of shift endpoints across robust-score kinks.
    thresholds={F(0),F(1),s/2,1-s/2}
    for k in (r/2,1-r/2):
        for v in (k-s/2,k+s/2):
            if 0<=v<=1:thresholds.add(v)
    points={lo,hi}
    if w:
        for p in thresholds:
            x=(p-b)/w
            if lo<x<hi:points.add(x)
    points=sorted(points)
    # Cells are primitive linearization domains, independent of action-pair crossing roots.
    cells=[]
    for l,h in zip(points,points[1:]):
        cs=constraints_for_cell(costs,target,l,h,b,w,r,s)
        if cs is not None:cells.append((l,h,cs))
    # Degenerate domain
    if lo==hi:
        return {'distance':float(abs(x0-lo)) if stable(costs,target,clipped(lo,b,w),r,s) else None,'status':'degenerate','build_ms':(time.perf_counter_ns()-start)/1e6,'solve_ms':0,'binary_vars':0}
    if not cells:return {'distance':None,'status':'infeasible','build_ms':(time.perf_counter_ns()-start)/1e6,'solve_ms':0,'binary_vars':0}
    k=len(cells);n=k+2
    c=np.zeros(n);c[1]=1
    integrality=np.zeros(n);integrality[2:]=1
    varlo=np.r_[float(lo),0.,np.zeros(k)];varhi=np.r_[float(hi),np.inf,np.ones(k)]
    M=float(hi-lo)+2
    rows=[];lbs=[];ubs=[]
    def add(items,lb=-np.inf,ub=np.inf):rows.append(items);lbs.append(lb);ubs.append(ub)
    add({0:1,1:-1},ub=float(x0));add({0:-1,1:-1},ub=-float(x0))
    add({2+i:1 for i in range(k)},lb=1,ub=1)
    for i,(l,h,conds) in enumerate(cells):
        add({0:1,2+i:-M},lb=float(l)-M)
        add({0:1,2+i:M},ub=float(h)+M)
        for slope,intercept in conds:
            # slope*x + intercept >=0 when selected; safe global big-M from endpoints
            minval=min(slope*lo+intercept,slope*hi+intercept)
            big=float(max(F(0),-minval))+1.
            add({0:float(slope),2+i:-big},lb=-float(intercept)-big)
    A=lil_matrix((len(rows),n),dtype=float)
    for ri,items in enumerate(rows):
        for col,v in items.items():A[ri,col]=v
    build=(time.perf_counter_ns()-start)/1e6
    t=time.perf_counter_ns()
    res=milp(c,integrality=integrality,bounds=Bounds(varlo,varhi),constraints=LinearConstraint(A.tocsr(),lbs,ubs),options={'time_limit':time_limit,'mip_rel_gap':0})
    solve=(time.perf_counter_ns()-t)/1e6
    return {'distance':float(res.fun) if res.fun is not None else None,'status':str(res.message),'build_ms':build,'solve_ms':solve,'binary_vars':k,'solver_success':bool(res.success),'gap':float(res.mip_gap) if getattr(res,'mip_gap',None) is not None else None}


def instance(rng, m, i):
    """Random instance; even-numbered cases use the nominal robust prescription as target."""
    costs = [[F(rng.randint(-12, 15), rng.choice((1, 2, 3))), F(rng.randint(-12, 15), rng.choice((1, 2, 3)))] for _ in range(m)]
    x0 = F(rng.randint(-4, 4), 3); lo = F(-2); hi = F(2)
    b = F(rng.randint(-2, 4), 4); w = F(rng.randint(-4, 4), 4); r = F(rng.randint(0, 4), 4); s = F(rng.randint(0, 4), 4)
    target = rng.randrange(m)
    if i % 2 == 0:
        p = clipped(x0, b, w)
        target = min(range(m), key=lambda a: (score(costs[a], p, r), a))
    return (costs, target, x0, lo, hi, b, w, r, s)


def instances():
    rng = random.Random(SEED)
    for m, n in PLAN:
        for i in range(n):
            yield m, i, instance(rng, m, i)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    for m, i, args in instances():
        t = time.perf_counter_ns(); cert = certificate(*args); exact = (time.perf_counter_ns() - t) / 1e6
        alt = direct_milp(*args)
        good = (cert['distance'] is None and alt['distance'] is None) or (
            cert['distance'] is not None and alt['distance'] is not None and abs(float(cert['distance']) - alt['distance']) < 1e-6)
        row = {'actions': m, 'case': i, 'exact_status': cert['status'], 'distance': str(cert['distance']), 'exact_ms': exact,
               'milp_build_ms': alt['build_ms'], 'milp_solve_ms': alt['solve_ms'], 'milp_total_ms': alt['build_ms'] + alt['solve_ms'],
               'milp_status': alt['status'], 'milp_binary_vars': alt['binary_vars'], 'agree': good}
        rows.append(row)
        if not good:
            failures.append(row)
        if i % 5 == 0:
            print('size', m, 'case', i + 1, 'agree', good, flush=True)
    environment = {'python': platform.python_version(), 'scipy': __import__('scipy').__version__,
                   'numpy': np.__version__, 'platform': platform.platform(), 'maxrss_kb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out / 'final_results.json').write_text(json.dumps({'plan': PLAN, 'seed': SEED, 'environment': environment, 'rows': rows, 'failures': failures}, indent=2))
    print('instances', len(rows), 'disagreements', len(failures))


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'rerun')
