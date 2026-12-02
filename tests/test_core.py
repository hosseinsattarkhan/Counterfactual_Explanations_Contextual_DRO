import sys, random
from pathlib import Path
from fractions import Fraction as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rational_core import worst_case_two, prescribe, robust_shift_target, certificate, pred
from independent_audit import audit
from benchmark import instances


def rand_instance(rng, m):
    costs = [[F(rng.randint(-8, 9), rng.choice((1, 2))), F(rng.randint(-8, 9), rng.choice((1, 2)))] for _ in range(m)]
    return (costs, rng.randrange(m), F(rng.randint(-3, 3), 2), F(-2), F(2),
            F(rng.randint(-2, 3), 4), F(rng.randint(-3, 3), 4), F(rng.randint(0, 3), 4), F(rng.randint(0, 3), 4))


def test_closed_form_matches_endpoint_search():
    rng = random.Random(1)
    for _ in range(200):
        c = [F(rng.randint(-9, 9), 2), F(rng.randint(-9, 9), 2)]
        p, r = F(rng.randint(0, 8), 8), F(rng.randint(0, 8), 4)
        value, _ = worst_case_two(c, p, r)
        lo, hi = max(F(0), p - r / 2), min(F(1), p + r / 2)
        grid = [lo + (hi - lo) * F(k, 20) for k in range(21)]
        assert value == max(q * c[0] + (1 - q) * c[1] for q in grid)


def test_prescribe_uses_lowest_index_on_ties():
    costs = [[F(1), F(1)], [F(1), F(1)], [F(0), F(2)]]
    a, scores = prescribe(costs, F(1, 2), F(0))
    assert scores[0] == scores[1] == scores[2] and a == 0


def test_certificate_consistent_with_grid_search():
    rng = random.Random(7)
    for _ in range(40):
        args = rand_instance(rng, rng.choice((2, 3, 4)))
        costs, t, x0, lo, hi, b, w, r, s = args
        cert = certificate(*args)
        step = F(1, 24)
        grid = [lo + step * k for k in range(int((hi - lo) / step) + 1)]
        feas = [x for x in grid if robust_shift_target(costs, t, pred(x, b, w), r, s)[0]]
        if cert["status"] == "INFEASIBLE_PROVED":
            assert not feas
        elif feas:
            assert cert["distance"] <= min(abs(x - x0) for x in feas)


def test_independent_checker_accepts_and_rejects():
    n_checked = 0
    for m, i, args in instances():
        if m != 2:
            break
        cert = certificate(*args)
        ok, _ = audit(*args, cert)
        assert ok
        entries = cert["partition"]
        if any(e[3] for e in entries):
            tampered = dict(cert)
            k = next(j for j, e in enumerate(entries) if e[3])
            tampered["partition"] = entries[:k] + [(entries[k][0], entries[k][1], entries[k][2], False)] + entries[k + 1:]
            ok2, _ = audit(*args, tampered)
            n_checked += 1
            assert not ok2
        if n_checked >= 5:
            break
    assert n_checked > 0


def test_unattained_infimum_is_reported():
    statuses = set()
    for m, i, args in instances():
        if m != 2:
            break
        statuses.add(certificate(*args)["status"])
    assert statuses == {"OPTIMUM", "INFIMUM_ONLY", "INFEASIBLE_PROVED"}


def test_invalid_inputs_are_rejected():
    costs = [[F(1), F(2)]]
    for bad in (dict(r=F(3)), dict(s=F(-1))):
        try:
            certificate(costs, 0, F(0), F(-1), F(1), F(0), F(1), bad.get("r", F(0)), bad.get("s", F(0)))
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
