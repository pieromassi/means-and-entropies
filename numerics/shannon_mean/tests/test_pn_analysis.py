"""Regression checks for the one-dimensional solver and the paper's formulas."""

import math
import unittest
from unittest.mock import patch

import mpmath as mp
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from pn_analysis import (
    MAX_N, asymptotic_curves, bisect_pn, bounds, estimate_pn, explicit_upper_bound, gap,
    parse_dimension, profile, tail_cutoff,
)


TABLE = {
    3: (0.732925905, 0.980599756, 0.996342483, 0.085606022),
    4: (0.685546048, 0.953418210, 0.956170200, 0.235616814),
    10: (0.569953023, 0.846443878, 0.854708931, 0.362215689),
    100: (0.405941609, 0.611472331, 0.648664604, 0.331622842),
    1000: (0.319984463, 0.463352192, 0.497249455, 0.279778981),
    10**6: (0.203466849, 0.265181289, 0.279434696, 0.190061157),
    10**12: (0.124358478, 0.147441714, 0.151972402, 0.120116411),
    10**50: (0.041577546, 0.044154856, 0.044553653, 0.041223714),
    10**100: (0.023723986, 0.024570148, 0.024691884, 0.023622157),
    MAX_N: (0.009478113, 0.009615830, 0.009633972, 0.009464456),
}


def direct_gap_minimum(n):
    """Finite cross-check on the table dimensions, using only the two means."""
    if n == 2:
        return 2.0

    def objective(t):
        t = mp.mpf(t)
        x = mp.exp(t)
        total = n - 1 + x
        sh = t * x / total

        def residual(p):
            gap = sh - mp.log1p(mp.expm1(p * t) / n) / p
            return float(gap * total / (t * t))

        if residual(2) >= 0:
            return 2.0
        return brentq(residual, 1, 2, xtol=5e-15)

    with mp.workdps(55):
        stop = tail_cutoff(n)
        grid = np.unique(np.r_[np.geomspace(.001, stop, 128),
                               np.linspace(.001, stop, 256)])
        values = [objective(t) for t in grid]
        i = int(np.argmin(values))
        if not 0 < i < len(grid) - 1:
            raise ArithmeticError("direct gap minimum outside sampled bracket")
        result = minimize_scalar(objective, method="bounded",
                                 bounds=(grid[i - 1], grid[i + 1]),
                                 options={"xatol": 1e-11})
        if not result.success:
            raise ArithmeticError(result.message)
        return min(values[i], result.fun)


class SharpExponentTests(unittest.TestCase):
    def test_inputs(self):
        for n in (True, 1, 3.5, "3", MAX_N + 1):
            with self.subTest(n=n), self.assertRaises(ValueError):
                estimate_pn(n)
        for size in (True, 8, 64.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                estimate_pn(3, size)
        for t, p in ((-1, 2), (float("nan"), 2), (1, 0), (1, float("inf"))):
            with self.subTest(t=t, p=p), self.assertRaises(ValueError):
                gap(3, t, p)
        for u in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                profile(3, u)
        self.assertEqual(parse_dimension("10^100"), 10**100)

    def test_binary_and_ternary(self):
        self.assertEqual(estimate_pn(2).p, 2)
        for t in (1e-6, 0.1, 1, 10):
            self.assertGreater(gap(2, t, 2), 0)
        self.assertEqual(gap(3, 0, 1.8), 0)
        self.assertLess(gap(3, math.log(4 / 3), 2), 0)
        self.assertLess(gap(2, 0.01, 2.01), 0)

    def test_gap_against_direct_high_precision_formula(self):
        for n, t, p in ((3, 1e-5, 1.999), (5, 0.08, 1.9), (100, 2, 1.8),
                         (10**60, 133, 1.03), (MAX_N, 680, 1.0095)):
            with self.subTest(n=n, t=t), mp.workdps(350):
                t_mp, p_mp = mp.mpf(t), mp.mpf(p)
                x = mp.exp(t_mp)
                direct = x * t_mp / (n - 1 + x) - mp.log(
                    (n - 1 + x**p_mp) / n
                ) / p_mp
                self.assertTrue(math.isclose(gap(n, t, p), float(direct), rel_tol=5e-10))

    def test_paper_tables(self):
        for n, expected in TABLE.items():
            with self.subTest(n=n):
                result = bisect_pn(n)
                length, offset, lower, upper, leading, ratio = asymptotic_curves(n, result)
                actual = lower, offset, explicit_upper_bound(n) - 1, leading
                self.assertEqual(tuple(round(x, 9) for x in actual), expected)
                self.assertEqual(upper, min(1, actual[2]))
                self.assertEqual(ratio, offset / leading)
                self.assertAlmostEqual(bounds(n)[1], profile(n, math.log1p(n / length)),
                                       delta=2e-13)

    def test_unpolished_grid(self):
        for n in sorted(set(TABLE) | set(range(2, 31))):
            expected = bisect_pn(n).p
            with patch("pn_analysis._refine", side_effect=AssertionError), \
                    patch("pn_analysis._stationarity", side_effect=AssertionError), \
                    patch("pn_analysis.bisect_pn", side_effect=AssertionError):
                for size in (320, 1280):
                    with self.subTest(n=n, size=size):
                        result = estimate_pn(n, size, polish=False)
                        self.assertFalse(result.refined)
                        self.assertAlmostEqual(result.p, expected, delta=5e-12)
                        self.assertEqual(f"{result.p - 1:.9f}", f"{expected - 1:.9f}")

    def test_direct_gap_minima(self):
        for n in TABLE:
            with self.subTest(n=n):
                value = direct_gap_minimum(n)
                self.assertAlmostEqual(value, bisect_pn(n).p, delta=5e-12)
                self.assertEqual(round(value - 1, 9), TABLE[n][1])

    def test_gap_tail(self):
        self.assertAlmostEqual(gap(3, 1e20, 2), math.log(3) / 2)
        for n in (2, 3, 10**50, MAX_N):
            switch = math.log(n - 1) + 5
            for t in (switch - 1e-8, switch, switch + 1e-8, 1e20):
                with self.subTest(n=n, t=t), mp.workdps(80):
                    x = mp.exp(t)
                    for p in (1, 1.25, 2):
                        expected = t * x / (n - 1 + x) - mp.log(
                            (n - 1 + x**p) / n) / p
                        self.assertAlmostEqual(gap(n, t, p), float(expected), delta=1e-12)

    def test_profile_against_independent_equality_equation(self):
        for n in (3, 10**6, MAX_N):
            self.assertEqual(profile(n, 0), 2)
            for u in (1e-8, .049, .051, math.log(n), math.log(n) + .01, 2 * tail_cutoff(n)):
                with self.subTest(n=n, u=u), mp.workdps(380):
                    # Recover the unpowered coordinate, then compare the two means.
                    p = mp.mpf(profile(n, u))
                    t = mp.mpf(u) / p
                    x = mp.exp(t)
                    lhs = mp.log1p(mp.expm1(p*t) / n) / p
                    rhs = t*x / (n - 1 + x)
                    self.assertLess(abs(lhs/rhs - 1), mp.mpf("1e-12"))

    def test_bounds_tail_and_stationarity(self):
        previous = 2.0
        for n in (3, 4, 10, 1000, 10**12, 10**100, MAX_N):
            with self.subTest(n=n):
                result = estimate_pn(n)
                self.assertTrue(1 < result.lower < result.p < result.upper <= 2)
                self.assertLess(result.p, previous)
                previous = result.p
                self.assertTrue(result.refined)
                t, p = result.t, result.p
                self.assertAlmostEqual(gap(n, t, p), 0.0, delta=1e-12)
                self.assertAlmostEqual(result.u, p * t, delta=3e-13)
                self.assertLess(result.u, 2 * result.tail)
                # The old t-gap supplies an independent stationarity check.
                step = 1e-5
                slope = (gap(n, t + step, p) - gap(n, t - step, p)) / (2 * step)
                self.assertAlmostEqual(slope, 0.0, delta=2e-8)
                tail = tail_cutoff(n)
                self.assertGreaterEqual(tail, 1)
                self.assertLess(math.log(n - 1) + math.log1p(tail) - tail,
                                math.log(math.log(n) / 2))
                for exponent in (1, p, 2):
                    self.assertGreater(gap(n, tail, exponent), 0)

    def test_grid_refinement(self):
        for n in (*range(3, 31), 10**2, 10**3, 10**6, 10**12, 10**50, 10**100, MAX_N):
            with self.subTest(n=n):
                coarse = estimate_pn(n, 320)
                fine = estimate_pn(n, 1280)
                # Require the high-precision polish on both grid sizes.
                self.assertTrue(coarse.refined and fine.refined)
                self.assertAlmostEqual(coarse.p, fine.p, delta=5e-13)
                self.assertAlmostEqual(coarse.u, fine.u, delta=5e-12)

    def test_bisection_against_grid(self):
        self.assertEqual(bisect_pn(2).p, 2)
        for n in (*range(3, 31), 10**2, 10**3, 10**6, 10**12, 10**50, 10**100, MAX_N):
            with self.subTest(n=n):
                bracketed = bisect_pn(n)
                grid = estimate_pn(n, 1280)
                self.assertLess(bracketed.u, 2 * bracketed.tail)
                self.assertAlmostEqual(bracketed.u, grid.u, delta=5e-12)
                self.assertAlmostEqual(bracketed.p, grid.p, delta=5e-13)
                self.assertAlmostEqual(gap(n, bracketed.t, bracketed.p), 0.0, delta=1e-12)

    def test_lower_bound_on_random_general_vectors(self):
        rng = np.random.default_rng(2811)
        for n in (2, 3, 10, 100):
            p = bounds(n)[0]
            for sigma in (.01, 1, 10):
                logs = rng.normal(0, sigma, (30, n))
                y = np.exp(logs)
                sh = (y * logs).sum(axis=1) / y.sum(axis=1)
                hp = np.log((y**p).mean(axis=1)) / p
                self.assertTrue(np.all(sh >= hp - 1e-12))


if __name__ == "__main__":
    unittest.main()
