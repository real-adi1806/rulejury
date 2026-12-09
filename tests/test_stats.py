import math

from rulejury.stats import paired_bootstrap, rate, wilson


def test_wilson_matches_textbook_values():
    lo, hi = wilson(5, 10)
    assert math.isclose(lo, 0.2366, abs_tol=1e-4) and math.isclose(hi, 0.7634, abs_tol=1e-4)
    lo, hi = wilson(0, 30)
    assert lo == 0.0 and math.isclose(hi, 0.1135, abs_tol=1e-4)


def test_bootstrap_of_identical_arms_is_zero():
    b = paired_bootstrap([1, 0, 1, 1], [1, 0, 1, 1])
    assert b["diff"] == 0 and b["lo"] == 0 and b["hi"] == 0


def test_bootstrap_sign_and_interval():
    b = paired_bootstrap([1] * 40, [0] * 20 + [1] * 20)
    assert b["diff"] == 0.5 and b["lo"] > 0.3 and b["hi"] < 0.7


def test_rate_counts():
    r = rate([1, 0, 1, 1])
    assert (r["k"], r["n"], r["rate"]) == (3, 4, 0.75)
