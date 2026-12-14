"""Hand-computed reference values (see each comment)."""
import pytest

from trials.stats import (binom_cdf, holm, mcnemar_exact, pareto_front, sign_test, wilcoxon_signed_rank_exact,
                          wilson_interval)


def test_wilson_edges():
    # 0/10: upper = z^2 / (n + z^2) = 3.8415 / 13.8415 = 0.27753
    lo, hi = wilson_interval(0, 10)
    assert lo == pytest.approx(0, abs=1e-12) and hi == pytest.approx(0.27753, abs=1e-5)
    lo, hi = wilson_interval(10, 10)
    assert lo == pytest.approx(1 - 0.27753, abs=1e-5) and hi == pytest.approx(1)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    # 8/10: centre (0.8 + 0.19207) / 1.38415 = 0.71681, half 1.95996 * sqrt(0.016 + 0.0096037) / 1.38415 = 0.22658
    lo, hi = wilson_interval(8, 10)
    assert (lo, hi) == (pytest.approx(0.49016, abs=1e-4), pytest.approx(0.94332, abs=1e-4))
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_binom_and_mcnemar():
    assert binom_cdf(1, 7) == pytest.approx(8 / 128)
    assert binom_cdf(-1, 7) == 0.0
    assert mcnemar_exact(1, 6) == pytest.approx(16 / 128)  # 2 * (1 + 7) / 2^7
    assert mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(0, 0) == 1.0


def test_holm_input_order():
    # sorted .01 .03 .04 -> 3x.01=.03, 2x.03=.06, max(.06, 1x.04)=.06
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_sign_test():
    assert sign_test([1, 1, 1, 1, 1, -1, 0]) == pytest.approx(2 * 7 / 64)
    assert sign_test([0, 0]) == 1.0


def test_wilcoxon_exact():
    assert wilcoxon_signed_rank_exact([1, 2, 3, 4, 5]) == pytest.approx(2 / 32)
    # ties: |d| = 1,1,1,2 -> ranks 2,2,2,4; W+ = 8; P(W+ >= 8) = 4/16 -> p = 0.5
    assert wilcoxon_signed_rank_exact([1, 1, -1, 2]) == pytest.approx(0.5)
    # unsorted: ranks 5,1,2,3,4; W+ = 5+2+3+4 = 14; P(W+ >= 14) = 2/32 -> p = 0.125
    assert wilcoxon_signed_rank_exact([5, -1, 2, 3, 4]) == pytest.approx(0.125)
    assert wilcoxon_signed_rank_exact([]) == 1.0
    assert 0 < wilcoxon_signed_rank_exact([float(i) for i in range(1, 61)]) < 1e-10


def test_pareto_front():
    assert pareto_front({"a": (1, 1), "b": (2, 0), "c": (0.5, 0.5), "d": (2, 1)}) == ["d"]
    assert pareto_front({"a": (1, 0), "b": (0, 1), "c": (0, 0), "e": (1, 0)}) == ["a", "b", "e"]
