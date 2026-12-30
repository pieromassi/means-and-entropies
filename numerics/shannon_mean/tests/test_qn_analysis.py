"""Regression tests for the sharp tail exponent."""

import unittest
from math import e, log

import mpmath as mp
import numpy as np
from scipy.special import lambertw

from pn_analysis import estimate_pn
from qn_analysis import q_from_log_n, q_offset_from_log_n

DIMENSIONS = (2, 3, 10, 1000, 10**6, 10**12, 10**100, 10**300)


class TailExponentTests(unittest.TestCase):
    def test_scalar_and_array_inputs(self):
        boundary = log(2)
        self.assertTrue(np.isscalar(q_offset_from_log_n(boundary)))
        values = [[boundary, log(3)], [log(10), log(1000)]]
        offsets = q_offset_from_log_n(values)
        self.assertEqual(offsets.shape, (2, 2))
        self.assertTrue(np.all(np.isfinite(offsets) & (offsets > 0)))
        np.testing.assert_array_equal(q_from_log_n(values), 1.0 + offsets)
        self.assertAlmostEqual(q_from_log_n(boundary), 2.4891757266, places=9)

    def test_invalid_inputs(self):
        for value in (0, -1, np.nan, np.inf, -np.inf, [log(2), np.nan],
                      np.nextafter(log(2), 0), 2 + 1j):
            with self.subTest(value=value), self.assertRaises(ValueError):
                q_offset_from_log_n(value)

    def test_lambert_w_and_residual(self):
        for n in DIMENSIONS:
            with self.subTest(n=n):
                length = log(n)
                offset = q_offset_from_log_n(length)
                w = length / (1.0 + offset)
                direct = lambertw(float(n - 1) / e).real
                np.testing.assert_allclose(w, direct, rtol=2e-14)
                rhs = length - 1.0 + np.log1p(-np.exp(-length))
                self.assertLess(abs(w + log(w) - rhs) / max(1.0, length), 2e-14)

    def test_high_precision_offsets(self):
        with mp.workdps(90):
            for n in (2, 10, 10**12, 10**300):
                with self.subTest(n=n):
                    w = mp.lambertw((n - 1) / mp.e)
                    expected = mp.log(n) / w - 1
                    np.testing.assert_allclose(
                        q_offset_from_log_n(log(n)), float(expected), rtol=2e-14,
                    )

            for length in (1000.0, 1e4, 1e6, 1e20):
                with self.subTest(length=length):
                    high_length = mp.mpf(length)
                    correction = mp.log1p(-mp.exp(-high_length))
                    rhs = high_length - 1 + correction
                    w = mp.findroot(lambda x: x + mp.log(x) - rhs, high_length)
                    expected = (1 + mp.log(w) - correction) / w
                    offset = q_offset_from_log_n(length)
                    self.assertTrue(np.isfinite(offset) and offset > 0)
                    np.testing.assert_allclose(offset, float(expected), rtol=2e-14)
                    w_float = length / (1.0 + offset)
                    float_rhs = length - 1.0 + np.log1p(-np.exp(-length))
                    self.assertLess(abs(w_float + log(w_float) - float_rhs)
                                    / length, 2e-14)

    def test_gap_against_power_mean_estimates(self):
        gaps = {}
        for n in DIMENSIONS:
            with self.subTest(n=n):
                length = log(n)
                estimate = estimate_pn(n)
                if n == 2:
                    self.assertEqual(estimate.p, 2.0)
                offset_gap = q_offset_from_log_n(length) - (estimate.p - 1.0)
                self.assertGreater(offset_gap, 5e-12)
                gaps[n] = length * offset_gap
        self.assertAlmostEqual(gaps[10**300], 1.0, delta=0.05)
        self.assertLess(abs(gaps[10**300] - 1.0), abs(gaps[10**6] - 1.0))


if __name__ == "__main__":
    unittest.main()
