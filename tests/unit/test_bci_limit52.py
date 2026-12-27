from math import exp, lgamma, log

import numpy as np
import pytest

from scripts.bci_duplex import limit52 as m


@pytest.mark.parametrize("a,b", [(1, 2), (10, 15), (100, 120), (10000, 10200), (10000, 10001)])
def test_exact_poisson(a, b):
    def pmf(x, k):
        return exp(k * log(x) - x - lgamma(k + 1))

    # A partial sum of the likelihood envelope is a lower bound on optimal success.
    exact = sum(max(pmf(a, i), pmf(b, i)) for i in range(int(b + 15 * b**0.5) + 20)) / 2
    bound = m.ceiling([a], [b])
    assert exact <= bound + 1e-10 <= 1.000000001
    assert bound == pytest.approx(m.ceiling([b], [a]))


def test_ten_indistinguishable():
    means = [np.ones((2, 10))] * 10
    upper, adjacent = m.chain(means, np.arange(10), 1, 1, 0, 2)
    assert upper == pytest.approx(0.1)
    assert adjacent == [0.5] * 9


def test_no_future_information():
    a = np.ones((2, 10))
    b = a.copy()
    b[:, 5:] = 1000
    assert m.prefix(a, b, np.arange(10), 3, 2, 1, 3) == 0.5
    assert m.prefix(a, b, np.arange(10), 3, 2, 0, 3) > 0.99
    with pytest.raises(ValueError, match="disjoint"):
        m.prefix(a, b, np.arange(10), 3, 2, 0, 2)
    with pytest.raises(ValueError, match="positive"):
        m.ceiling(a, b * 0)


def test_frozen():
    data = m.s.c.r.audit(m.r.root / "limit52.json")
    assert not data["physical_validation"] and not data["physical_test_ready"]
    assert len(data["rows"]) == 16
    for row in data["rows"]:
        assert len(row["adjacent"]) == 9
        assert row["upper"] == pytest.approx(1 - sum(1 - u for u in row["adjacent"]) / 5)
        assert 0.1 <= row["upper"] <= row["zero_processing_upper"] <= 1
    assert np.mean([r["upper"] for r in data["rows"]]) == pytest.approx(data["mean_upper"])
