"""Exact rational model and certificate construction for the scalar-context,
two-scenario distributionally robust counterfactual problem.

Model (all data rational)
    p(x)     = clip(b + w x, 0, 1)                        predicted probability of scenario 1
    U_r(p)   = {q in [0,1] : 2|q - p| <= r}               ambiguity set used for action scores
    R_a(p)   = max_{q in U_r(p)} q c_a1 + (1 - q) c_a2    robust score of action a
    D(p)     = lowest-index argmin_a R_a(p)               prescription with fixed tie rule
    V_s(p)   = [max(0, p - s/2), min(1, p + s/2)]         probability shifts the target must survive
    F_t      = {x in [lo, hi] : D(q) = t for all q in V_s(p(x))}
    d*       = inf_{x in F_t} |x - x0|                    (+infinity if F_t is empty)

``certificate`` returns a complete finite partition of [lo, hi] into singletons and open
cells with a feasibility label for each, together with the exact distance and one of the
statuses OPTIMUM, INFIMUM_ONLY, INFEASIBLE_PROVED.
"""
from fractions import Fraction as F


def Q(v):
    """Exact rational from int, str or Fraction (floats go through their decimal string)."""
    return F(str(v))


def worst_case_two(costs, p, radius):
    """max over q in U_radius(p) of q*c0 + (1-q)*c1; returns (value, maximizing q)."""
    c0, c1 = map(Q, costs)
    p, radius = Q(p), Q(radius)
    if not (0 <= p <= 1 and 0 <= radius <= 2):
        raise ValueError("invalid ambiguity")
    low, high = max(F(0), p - radius / 2), min(F(1), p + radius / 2)
    q = high if c0 >= c1 else low
    return q * c0 + (1 - q) * c1, q


def prescribe(cost_matrix, p, radius):
    """Lowest-index minimizer of the robust scores, and the list of scores."""
    if not cost_matrix:
        raise ValueError("empty action set")
    scores = [worst_case_two(row, p, radius)[0] for row in cost_matrix]
    return min(range(len(scores)), key=lambda a: (scores[a], a)), scores


def robust_shift_target(cost_matrix, target, p, radius, shift_radius):
    """True iff the target is prescribed at every q in V_s(p). Because every margin is
    piecewise affine in q with kinks at radius/2 and 1 - radius/2, it suffices to test
    the two interval endpoints and the kinks that lie inside the interval."""
    p, radius, shift_radius = Q(p), Q(radius), Q(shift_radius)
    if not 0 <= shift_radius <= 2:
        raise ValueError("invalid shift")
    left, right = max(F(0), p - shift_radius / 2), min(F(1), p + shift_radius / 2)
    points = {left, right}
    for k in (radius / 2, 1 - radius / 2):
        if left <= k <= right:
            points.add(k)
    for q in sorted(points):
        a, _ = prescribe(cost_matrix, q, radius)
        if a != target:
            return False, q, a
    return True, None, None


def pred(x, b, w):
    return max(F(0), min(F(1), b + w * x))


def target_ok(costs, t, p, r, s):
    return robust_shift_target(costs, t, p, r, s)[0]


def score(costs, a, p, r):
    return worst_case_two(costs[a], p, r)[0]


def critical_probabilities(costs, r, s):
    """Probability thresholds at which universal target validity can change."""
    r, s = Q(r), Q(s)
    base = {F(0), F(1), s / 2, 1 - s / 2}
    for k in (r / 2, 1 - r / 2):
        for sign in (-1, 1):
            base.add(k + sign * s / 2)
    base = {v for v in base if 0 <= v <= 1}
    xs = sorted(base)
    roots = set()

    def margin(p, a, j, side):
        z = max(F(0), p - s / 2) if side == "lo" else min(F(1), p + s / 2)
        return score(costs, j, z, r) - score(costs, a, z, r)

    for l, h in zip(xs, xs[1:]):
        for a in range(len(costs)):
            for j in range(len(costs)):
                if a == j:
                    continue
                for side in ("lo", "hi"):
                    vl, vh = margin(l, a, j, side), margin(h, a, j, side)
                    if vl != vh:
                        root = l - vl * (h - l) / (vh - vl)
                        if l < root < h:
                            roots.add(root)
    return sorted(base | roots)


def certificate(costs, target, x0, lo, hi, b, w, r, s):
    """Complete rational partition certificate (see module docstring)."""
    x0, lo, hi, b, w, r, s = map(Q, (x0, lo, hi, b, w, r, s))
    if not lo <= hi or not 0 <= r <= 2 or not 0 <= s <= 2:
        raise ValueError("invalid domain/radii")
    if not 0 <= target < len(costs):
        raise ValueError("invalid target")
    cps = {lo, hi}
    if w:
        for q in critical_probabilities(costs, r, s):
            x = (q - b) / w
            if lo < x < hi:
                cps.add(x)
    points = sorted(cps)
    entries = []
    for i, x in enumerate(points):
        entries.append(("point", x, x, target_ok(costs, target, pred(x, b, w), r, s)))
        if i + 1 < len(points):
            y = points[i + 1]
            mid = (x + y) / 2
            entries.append(("open", x, y, target_ok(costs, target, pred(mid, b, w), r, s)))
    feasible = [e for e in entries if e[3]]
    if not feasible:
        return {"status": "INFEASIBLE_PROVED", "partition": entries, "distance": None, "attained": False}

    def proj(e):
        _, a, z, _ = e
        return min(max(x0, a), z)

    dist = min(abs(proj(e) - x0) for e in feasible)
    attained = any(
        (e[0] == "point" and e[3] and abs(e[1] - x0) == dist)
        or (e[0] == "open" and e[3] and e[1] < x0 < e[2] and dist == 0)
        for e in feasible
    )
    return {"status": "OPTIMUM" if attained else "INFIMUM_ONLY", "partition": entries,
            "distance": dist, "attained": attained}


def encode(o):
    """JSON-friendly encoding of certificates (fractions become strings)."""
    if isinstance(o, F):
        return str(o)
    if isinstance(o, (tuple, list)):
        return [encode(v) for v in o]
    if isinstance(o, dict):
        return {k: encode(v) for k, v in o.items()}
    return o
