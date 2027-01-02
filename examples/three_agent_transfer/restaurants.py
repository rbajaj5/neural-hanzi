"""Exact hypothetical comparison with no company data or estimated parameters."""
from itertools import product
from math import isclose
from statistics import correlation, mean, pvariance


def outcomes(shared):
    for kitchen_a, kitchen_b in product((5, 10), repeat=2):
        for delays in product((0, 10), repeat=1 if shared else 2):
            yield kitchen_a + delays[0], kitchen_b + delays[-1]


if __name__ == "__main__":
    for shared, expected in ((False, 0.0), (True, 0.8)):
        x, y = zip(*outcomes(shared))
        assert all(mean(z) == 12.5 and pvariance(z) == 31.25 for z in (x, y))
        assert isclose(correlation(x, y), expected, abs_tol=1e-12)
        print("shared" if shared else "separate", len(x), "states", correlation(x, y))
