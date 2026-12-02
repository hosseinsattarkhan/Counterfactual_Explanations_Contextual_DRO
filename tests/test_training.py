import sys
from pathlib import Path
from fractions import Fraction as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from observed_label_training import (COSTS, R, dataset, fit, robust_regret, prescribe, regret_at_true,
                                     local_probability, run, METHODS)


def test_zero_robust_regret_without_shift():
    for q in [F(i, 10) for i in range(11)]:
        a, _ = prescribe(COSTS, q, R)
        assert robust_regret(a, q, F(0)) == 0


def test_robust_regret_nonnegative_and_monotone_in_shift():
    for q in [F(i, 10) for i in range(11)]:
        for a in range(3):
            assert robust_regret(a, q, F(0)) >= 0
            assert robust_regret(a, q, F(1, 2)) >= robust_regret(a, q, F(0))


def test_training_uses_observed_labels_only():
    rows = dataset(11, 35)
    altered = [(x, y, F(0)) for x, y, _ in rows]
    for mode in METHODS:
        assert fit(rows, mode) == fit(altered, mode)


def test_local_probability_is_laplace_smoothed():
    assert local_probability([(F(0), 1, F(0)), (F(0), 0, F(0))], F(0)) == F(1, 2)


def test_reported_means_reproduce():
    s = run()["summary"]
    assert abs(s["mse"]["shift"]["mean_regret"] - 0.03612511111111111) < 1e-15
    assert abs(s["aligned_shift"]["shift"]["mean_regret"] - 0.22472177777777777) < 1e-15
    assert abs(s["observed_dfl"]["shift"]["decision_accuracy"] - 0.6333333333333333) < 1e-15
