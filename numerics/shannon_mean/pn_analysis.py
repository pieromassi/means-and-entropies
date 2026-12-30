"""Estimate the sharp power-mean exponent and reproduce comparison plots.

Dependencies: numpy, scipy, mpmath, matplotlib (plots only).
From numerics/shannon_mean:
    uv run --locked python pn_analysis.py 3 10 1000
    uv run --locked python pn_analysis.py --table --grid-points 1280 --no-polish
    uv run --locked python pn_analysis.py --plot ../../papers/shannon-mean/figures/pn_comparison.pdf
    uv run --locked python -m unittest discover -s tests -v

The reduction to one scalar variable is exact. Bisection is the default.
The optional grid search refines sampled valleys by bounded minimization.
"""

import argparse
import csv
import sys
from dataclasses import dataclass
from math import exp, expm1, log, log10, log1p
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit

MAX_N = 10**300


@dataclass(frozen=True)
class Estimate:
    p: float
    t: float | None
    lower: float
    upper: float
    tail: float
    refined: bool
    u: float | None = None  # log(A) of the numerical minimizer


def check_dimension(n):
    if isinstance(n, bool) or not isinstance(n, int) or not 2 <= n <= MAX_N:
        raise ValueError("n must be an integer in [2, 10**300]")


def log_expm1(x):
    """Return log(exp(x) - 1) for x > 0, including x > 709."""
    if x < 1:
        return log(expm1(x))
    return x + log1p(-exp(-x))


def _mp_gap(n, t, p):
    w = 1 / (1 + (n - 1) * mp.exp(-t))
    return t * w - mp.log1p(mp.expm1(p * t) / n) / p


def _gap(n, a, length, t, p):
    # Both terms are O(t) near zero and their difference is O(t^2).
    if t < 0.08:
        with mp.workdps(55):
            return float(_mp_gap(n, mp.mpf(t), mp.mpf(p)))
    if t >= max(1.0, a + 5.0):
        # Cancel the two linear terms analytically before rounding.
        return length / p - t * expit(a - t) - np.logaddexp(0.0, a - p * t) / p
    w = expit(t - a)
    # log((n-1+exp(pt))/n) = log1p(expm1(pt)/n).
    # Evaluate its inverse-exponential argument in log space.
    log_argument = log_expm1(p * t) - length
    log_power_sum = np.logaddexp(0.0, log_argument)
    return t * w - log_power_sum / p


def gap(n, t, p):
    """Log(Sh/H_p) for the vector (exp(t), 1, ..., 1), without forming it.

    Tiny gaps can underflow to zero. The floating-point sign is not certified.
    """
    check_dimension(n)
    if not (np.isfinite(t) and t >= 0 and np.isfinite(p) and p >= 1):
        raise ValueError("t must be finite and nonnegative, p finite and at least 1")
    t, p = float(t), float(p)
    if not np.isfinite(p * t):
        raise ValueError("p * t must be finite")
    if t == 0:
        return 0.0
    return _gap(n, log(n - 1), log(n), t, p)


def _mp_log_x(n, u):
    # f = log(H_p^p) on the equality vector with exceptional power exp(u).
    f = mp.log1p(mp.expm1(u) / n)
    return mp.log((n - 1) * f / (u - f))


def explicit_upper_bound(n):
    """Return c_n from the trial value A = 1 + n/log(n)."""
    check_dimension(n)
    with mp.workdps(55):
        u = mp.log1p(n / mp.log(n))
        return float(u / _mp_log_x(n, u))


def bounds(n):
    """Evaluate the analytic bounds at ordinary rounding precision."""
    check_dimension(n)
    length = log(n)
    # Solve the monotone defining equation for b_n in logarithmic form.
    lower = brentq(lambda p: (p - 1) * length - log(p * length + 1 / n),
                   1, 2, xtol=5e-15)
    return lower, 2.0 if n == 2 else min(2.0, explicit_upper_bound(n))


def profile(n, u):
    """Evaluate P_n(exp(u)), extended continuously to u = 0."""
    check_dimension(n)
    if not np.isfinite(u) or u < 0:
        raise ValueError("u must be finite and nonnegative")
    if u == 0:
        return 2.0
    if u < 0.05:
        # x approaches 1, so log(x) needs extra significant digits.
        with mp.workdps(max(45, 28 - int(log10(u)))):
            return float(mp.mpf(u) / _mp_log_x(n, mp.mpf(u)))
    length = log(n)
    if u <= length:
        f = log1p(expm1(u) / n)
        share = f / u
        # Multiply before taking logs to avoid subtracting logs of size log(n).
        t = log((n - 1) * share) - log1p(-share)
    else:
        f = float(np.logaddexp(0.0, log_expm1(u) - length))
        # This expression for u-f avoids subtracting two large nearby values.
        complement = length - log1p(exp(log(n - 1) - u))
        t = log(n - 1) + log(f) - log(complement)
    return u / t


def tail_cutoff(n):
    """Find T with (n-1)(T+1)exp(-T) < log(n)/2, using logs."""
    check_dimension(n)
    a = log(n - 1)
    target = log(log(n) / 2)
    t = max(1.0, a)
    while a + log1p(t) - t >= target:
        t += max(1.0, 0.1 * t)
    return t


def _stationarity(n, u):
    """Return t(u) - u t'(u) in the current mpmath precision."""
    f = mp.log1p(mp.expm1(u) / n)
    v = 1 / (1 + (n - 1) * mp.exp(-u))
    t = mp.log((n - 1) * f / (u - f))
    return t - u * (u * v - f) / (f * (u - f))


def _refine(n, u, left, right):
    """Polish the stationarity equation for u/log(x) inside its grid bracket."""
    with mp.workdps(80):
        z = mp.mpf(u)
        polished = False
        try:
            root = mp.findroot(lambda value: _stationarity(n, value), (mp.mpf(max(left, u / 2)), mp.mpf(right)),
                               tol=mp.mpf("1e-65"))
            if (left < root < right and abs(_stationarity(n, root)) < mp.mpf("1e-60")
                    and root / _mp_log_x(n, root) <= z / _mp_log_x(n, z)):
                z, polished = root, True
        except (ValueError, ZeroDivisionError, OverflowError):
            pass  # Keep the bounded minimizer if the stationarity solve fails.
        t = _mp_log_x(n, z)
        return float(z), float(t), float(z / t), polished


def estimate_pn(n, grid_points=320, *, polish=True):
    """Estimate p_n by minimizing the explicit profile in u = log(A)."""
    check_dimension(n)
    if (isinstance(grid_points, bool) or not isinstance(grid_points, int)
            or grid_points < 32):
        raise ValueError("grid_points must be an integer >= 32")
    if n == 2:
        return Estimate(2.0, None, 2.0, 2.0, 0.0, False)

    lower, upper = bounds(n)
    tail = tail_cutoff(n)  # t >= tail forces the equality exponent above 2.
    stop = 2 * tail        # u = p*t at equality, and the minimum has p < 2.
    trial = log1p(n / log(n))
    grid = np.unique(np.r_[0, trial, np.geomspace(1e-4, stop, grid_points),
                           np.linspace(0, stop, grid_points + 1)])
    values = np.array([profile(n, u) for u in grid])

    # Refine every sampled valley below 2. Keep the sample if it is better.
    minima = np.flatnonzero((values[1:-1] <= values[:-2])
                            & (values[1:-1] <= values[2:])
                            & (values[1:-1] < 2)) + 1
    if not len(minima):
        raise ArithmeticError("grid did not find a minimum below 2")
    best_p = float("inf")
    for i in minima:
        left, right = grid[i - 1], grid[i + 1]
        optimum = minimize_scalar(lambda u: profile(n, u), bounds=(left, right),
                                  method="bounded", options={"xatol": 1e-11})
        p, u = values[i], grid[i]
        if optimum.success and optimum.fun < p:
            p, u = optimum.fun, optimum.x
        if p < best_p:
            best_p, best_u, bracket = p, u, (left, right)

    if polish:
        u, t, p, refined = _refine(n, best_u, *bracket)
    else:
        u, p = float(best_u), float(best_p)
        t, refined = u / p, False
    if not lower - 5e-12 <= p <= upper + 5e-12:
        raise ArithmeticError("estimate falls outside the analytic bounds")
    return Estimate(p, t, lower, upper, tail, refined, u)


def _bisect_profile(n, digits):
    with mp.workdps(digits):
        length = mp.log(n)
        tail = length + 1
        limit = mp.log(length / 2)
        while mp.log(n - 1) + mp.log1p(tail) - tail >= limit:
            tail += 1

        # A tiny computed residual does not determine the sign reliably.
        sign_floor = mp.power(10, 15 - digits)

        def sign(u):
            value = _stationarity(n, u)
            if abs(value) <= sign_floor:
                raise ArithmeticError("stationarity sign unresolved")
            return mp.sign(value)

        lo, hi = mp.mpf("0.01"), 2 * tail
        while sign(lo) > 0:
            lo /= 2
        if sign(hi) <= 0:
            raise ArithmeticError("right endpoint does not bracket the minimum")
        tolerance = mp.mpf("1e-35")
        while hi - lo >= tolerance:
            mid = (lo + hi) / 2
            if sign(mid) < 0:
                lo = mid
            else:
                hi = mid

        u = (lo + hi) / 2
        t = _mp_log_x(n, u)
        p = u / t
        w = 1 / (1 + (n - 1) * mp.exp(-t))
        v = 1 / (1 + (n - 1) * mp.exp(-p * t))
        gap_derivative = w + t * w * (1 - w) - v
        if max(abs(_mp_gap(n, t, p)), abs(gap_derivative)) > mp.mpf("1e-32"):
            raise ArithmeticError("candidate failed the gap or derivative check")
        return float(u), float(t), float(p), float(tail)


def bisect_pn(n):
    """Estimate the unique minimizing profile and check rounding at higher precision."""
    check_dimension(n)
    if n == 2:
        return Estimate(2.0, None, 2.0, 2.0, 0.0, False)

    previous = None
    for digits in (80, 110, 150, 200):
        try:
            result = _bisect_profile(n, digits)
        except ArithmeticError:
            continue
        if result == previous:
            u, t, p, tail = result
            lower, upper = bounds(n)
            if not lower - 5e-12 <= p <= upper + 5e-12:
                raise ArithmeticError("estimate falls outside the analytic bounds")
            return Estimate(p, t, lower, upper, tail, True, u)
        previous = result
    raise ArithmeticError("bisection did not reproduce the estimates at higher precision")


def asymptotic_curves(n, result):
    """Return the plotted ordinates against L = log(n)."""
    length = log(n)
    leading = log(length) / length
    return (length, result.p - 1, result.lower - 1, result.upper - 1,
            leading, (result.p - 1) / leading)


def plot_dimensions():
    """Return the integer dimensions used in the asymptotic comparison."""
    small = [3, 4, 5, 6, 8, 10, 15, 25, 50, 100, 300, 1000]
    large = [int(10**power) for power in np.geomspace(3, 299, 55)] + [MAX_N]
    return sorted(set(small + large))


def make_plots(path, grid_points=None, data_path=None, *, polish=True):
    """Write the comparison plots and optionally their underlying CSV data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dimensions = plot_dimensions()
    estimator = bisect_pn if grid_points is None else lambda n: estimate_pn(n, grid_points, polish=polish)
    rows = [asymptotic_curves(n, estimator(n)) for n in dimensions]
    x, estimated, lower, upper, leading, scaled = np.asarray(rows).T
    fig, (main, ratio) = plt.subplots(2, 1, figsize=(8.4, 7.1), sharex=True,
                                     gridspec_kw={"height_ratios": [2.1, 1]},
                                     layout="constrained")
    main.loglog(x, estimated, color="#172b4d", lw=2, label=r"Numerical $\widehat p_n-1$")
    main.loglog(x, lower, color="#14796a", ls="--", label=r"Lower bound $b_n-1$")
    main.loglog(x, upper, color="#ad4929", ls="-.", label=r"Upper bound $\min(2,c_n)-1$")
    main.loglog(x, leading, color="#525966", ls=":", lw=2, label=r"Leading $\log L/L$")
    main.set_ylabel(r"Exponent offset")
    main.set_title(r"Sharp power-mean exponent versus asymptotic bounds", loc="left")
    main.legend(frameon=False, fontsize=11, ncols=2)
    ratio.semilogx(x, scaled, color="#172b4d", lw=2)
    ratio.set_yscale("log")
    ratio.set_yticks([1, 1.2, 1.5, 2, 4, 8], ["1", "1.2", "1.5", "2", "4", "8"])
    ratio.minorticks_off()
    ratio.axhline(1, color="#525966", linestyle=":", lw=1.4)
    ratio.set(xlabel=r"$L=\log n$ (log scale)", ylabel=r"$(\widehat p_n-1)L/\log L$")
    for ax in (main, ratio):
        ax.grid(which="major", color="#dce0e7", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path)
    plt.close(fig)
    if data_path:
        with Path(data_path).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("n", "L", "estimate", "lower", "upper", "leading", "ratio"))
            writer.writerows((n, *row) for n, row in zip(dimensions, rows))


def parse_dimension(value):
    """Parse decimal dimensions or exact powers written as 10^k."""
    if value.startswith("10^"):
        exponent = int(value[3:])
        if not 1 <= exponent <= 300:
            raise ValueError("power notation requires 1 <= k <= 300")
        return 10**exponent
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("n", nargs="*", type=parse_dimension, help="integers or 10^k")
    parser.add_argument("--table", action="store_true", help="print the manuscript table as CSV")
    parser.add_argument("--grid-points", type=int, help="use the grid search")
    parser.add_argument("--no-polish", action="store_true",
                        help="skip stationarity polishing in grid mode")
    parser.add_argument("--plot", type=Path, help="output plot path, e.g. pn_comparison.pdf")
    parser.add_argument("--csv", type=Path, help="save the plotted numerical data")
    args = parser.parse_args()
    if not args.n and args.plot is None and not args.table:
        parser.error("provide at least one n or request --plot or --table")
    if args.csv and not args.plot:
        parser.error("--csv requires --plot")
    if args.no_polish:
        if args.grid_points is None:
            parser.error("--no-polish requires --grid-points")
        print("Grid search with unpolished bounded minimization", file=sys.stderr)

    def estimator(n):
        if args.grid_points is None:
            return bisect_pn(n)
        return estimate_pn(n, args.grid_points, polish=not args.no_polish)

    try:
        for n in args.n:
            result = estimator(n)
            t = f"{result.t:.10g}" if result.t is not None else "limit at t=0"
            u = f"{result.u:.10g}" if result.u is not None else "0 (limit)"
            if n == 2:
                status = "exact binary"
            elif args.grid_points is None:
                status = "bisection"
            else:
                status = "polished" if result.refined else "unpolished bounded search"
            print(f"n={n}  p_n~{result.p:.13g}  log(A)={u}  t={t}  ({status})"
                  f"  bounds=[{result.lower:.13g}, {result.upper:.13g}]")
        if args.table:
            # Print the four offsets in the order used in the paper.
            print("n,b_n_minus_1,estimated_p_n_minus_1,c_n_minus_1,leading")
            for n in (3, 4, 10, *(10**k for k in (2, 3, 6, 12, 50, 100, 300))):
                result = estimator(n)
                length = log(n)
                row = (result.lower - 1, result.p - 1, explicit_upper_bound(n) - 1,
                       log(length) / length)
                print(str(n) + "," + ",".join(f"{value:.9f}" for value in row))
        if args.plot:
            make_plots(args.plot, args.grid_points, args.csv, polish=not args.no_polish)
    except (ValueError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
