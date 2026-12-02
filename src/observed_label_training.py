"""Exploratory observed-label training check (Section 6.5 of the paper).

Three actions with scenario costs (0, 2), (2, 0), (6/5, 6/5); robust-score radius r = 1/5;
shift radius s = 3/10 for the shift-aware objectives. Contexts x are drawn from
{-1.00, -0.99, ..., 1.00}; binary labels follow the true conditional probability
p(x) = clip(1/2 + 3x/10 + x^2/10 [+ 0.15 for the shifted test set], 0, 1), which the linear
clipped predictor p_theta(x) = clip(b + w x) cannot represent exactly. Training uses only
(x, y); the true probability is used for evaluation only. The parameter pair (b, w) is chosen
by exhaustive search over a rational grid with lexicographic tie-breaking.

Methods
  mse               squared error between prediction and observed label
  observed_dfl      realized regret of the prescribed action against the best action for the
                    observed scenario
  shift_robust_dfl  worst per-scenario expected regret over an L1 shift interval around a
                    three-bin Laplace-smoothed probability estimate
  aligned_nominal   robust-decision regret (max over q of S_a(q) - min_j S_j(q)) at the
                    three-bin estimate, shift radius 0
  aligned_shift     the same with shift radius s

Evaluation: robust-decision regret at the true probability and agreement of the prescribed
action with the robust action at the true probability.

Usage:  python observed_label_training.py [results_directory]    (default: ../results)
Only the Python standard library and rational_core.py are used.
"""
import sys, json, csv, random, statistics
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rational_core import prescribe, worst_case_two

COSTS = [[F(0), F(2)], [F(2), F(0)], [F(6, 5), F(6, 5)]]
R = F(1, 5)
SHIFT = F(3, 10)
GRID = [F(i, 10) for i in range(-10, 11)]
SEEDS = (11, 23, 37)
N_TRAIN, N_TEST, N_SHIFT = 35, 60, 60
METHODS = ('mse', 'observed_dfl', 'shift_robust_dfl', 'aligned_nominal', 'aligned_shift')


def clip(x):
    return max(F(0), min(F(1), x))


def pred(par, x):
    return clip(par[0] + par[1] * x)


def dataset(seed, n, shifted=False):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        x = F(rng.randint(-100, 100), 100)
        p = clip(F(1, 2) + F(3, 10) * x + F(1, 10) * x * x + (F(3, 20) if shifted else 0))
        y = int(rng.random() < float(p))
        rows.append((x, y, p))
    return rows


def bin_id(v):
    return -1 if v < F(-1, 3) else (1 if v > F(1, 3) else 0)


def local_probability(rows, x):
    """Three-bin, Laplace-smoothed frequency of label 1 (observed labels only)."""
    ys = [y for xx, y, _ in rows if bin_id(xx) == bin_id(x)]
    return F(sum(ys) + 1, len(ys) + 2)


@lru_cache(maxsize=None)
def robust_regret(action, center, shift):
    """max over q in the shift interval of S_action(q) - min_j S_j(q); exact for two scenarios
    (extrema occur at interval endpoints, score kinks, and score intersections)."""
    low, high = max(F(0), center - shift / 2), min(F(1), center + shift / 2)
    pts = {low, high}
    for k in (R / 2, 1 - R / 2):
        if low <= k <= high:
            pts.add(k)
    cuts = sorted(pts)
    for l, h in zip(cuts, cuts[1:]):
        for a in range(len(COSTS)):
            for b in range(a):
                dl = worst_case_two(COSTS[a], l, R)[0] - worst_case_two(COSTS[b], l, R)[0]
                dh = worst_case_two(COSTS[a], h, R)[0] - worst_case_two(COSTS[b], h, R)[0]
                if dl != dh:
                    root = l - dl * (h - l) / (dh - dl)
                    if l < root < h:
                        pts.add(root)
    return max(worst_case_two(COSTS[action], q, R)[0] - min(worst_case_two(c, q, R)[0] for c in COSTS) for q in pts)


def observed_cost(a, y):
    return COSTS[a][0 if y == 1 else 1]


def objective(par, rows, mode):
    total = F(0)
    for x, y, _ in rows:
        pp = pred(par, x)
        if mode == 'mse':
            total += (pp - y) ** 2
            continue
        a, _ = prescribe(COSTS, pp, R)
        if mode == 'observed_dfl':
            total += observed_cost(a, y) - min(observed_cost(j, y) for j in range(len(COSTS)))
        elif mode == 'shift_robust_dfl':
            center = local_probability(rows, x)
            low, high = clip(center - SHIFT / 2), clip(center + SHIFT / 2)
            d0 = COSTS[a][0] - min(row[0] for row in COSTS)
            d1 = COSTS[a][1] - min(row[1] for row in COSTS)
            total += max(low * d0 + (1 - low) * d1, high * d0 + (1 - high) * d1)
        elif mode == 'aligned_nominal':
            total += robust_regret(a, local_probability(rows, x), F(0))
        elif mode == 'aligned_shift':
            total += robust_regret(a, local_probability(rows, x), SHIFT)
        else:
            raise ValueError(mode)
    return total / len(rows)


def fit(rows, mode):
    candidates = ((b, w) for b in GRID if 0 <= b <= 1 for w in GRID)
    return min(candidates, key=lambda par: (objective(par, rows, mode), par))


def regret_at_true(p_pred, p_true):
    a, _ = prescribe(COSTS, p_pred, R)
    _, scores = prescribe(COSTS, p_true, R)
    return scores[a] - min(scores)


def evaluate(par, rows):
    return {'mean_regret': statistics.mean(float(regret_at_true(pred(par, x), p)) for x, y, p in rows),
            'probability_mse': statistics.mean(float((pred(par, x) - p) ** 2) for x, y, p in rows),
            'decision_accuracy': statistics.mean(int(prescribe(COSTS, pred(par, x), R)[0] == prescribe(COSTS, p, R)[0]) for x, y, p in rows)}


def run():
    records = []
    for seed in SEEDS:
        train, test, shifted = dataset(seed, N_TRAIN), dataset(seed + 1000, N_TEST), dataset(seed + 2000, N_SHIFT, True)
        for mode in METHODS:
            par = fit(train, mode)
            records.append({'seed': seed, 'method': mode, 'parameters': [str(v) for v in par],
                            'test': evaluate(par, test), 'shift': evaluate(par, shifted)})
    summary = {}
    for mode in METHODS:
        rr = [r for r in records if r['method'] == mode]
        summary[mode] = {kind: {k: statistics.mean(r[kind][k] for r in rr) for k in ('mean_regret', 'probability_mse', 'decision_accuracy')}
                         for kind in ('test', 'shift')}
    return {'seeds': list(SEEDS), 'training_sample_size': N_TRAIN, 'test_sample_size': N_TEST,
            'shift_test_sample_size': N_SHIFT, 'shift_probability_change': '+0.15 (clipped)',
            'training_uses_true_probabilities': False, 'records': records, 'summary': summary}


if __name__ == '__main__':
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'results'
    out.mkdir(parents=True, exist_ok=True)
    result = run()
    (out / 'observed_label_training.json').write_text(json.dumps(result, indent=2) + '\n')
    with (out / 'observed_label_training_per_seed.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'method', 'b', 'w', 'split', 'mean_regret', 'probability_mse', 'decision_accuracy'])
        for r in result['records']:
            for split in ('test', 'shift'):
                w.writerow([r['seed'], r['method'], r['parameters'][0], r['parameters'][1], split] +
                           [r[split][k] for k in ('mean_regret', 'probability_mse', 'decision_accuracy')])
    print(json.dumps(result['summary'], indent=2))
