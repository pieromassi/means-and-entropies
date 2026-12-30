# Reproducing the Shannon mean calculations

These scripts accompany [Sharp power-mean and tail exponents for the Shannon mean](../../papers/shannon-mean.pdf). Run the following commands in PowerShell or a Linux shell with [uv](https://docs.astral.sh/uv/) installed. Start at the repository root.

```sh
cd numerics/shannon_mean
uv sync --locked --python 3.14
uv run --locked python -m unittest discover -s tests -v
```

The lockfile fixes the dependencies for the local virtual environment. The reference run used Python 3.14 and uv 0.11.26. Keep this working directory for the commands below.

## Table 1 and individual dimensions

```sh
uv run --locked python pn_analysis.py --table
uv run --locked python pn_analysis.py --table --grid-points 1280 --no-polish
uv run --locked python pn_analysis.py 3 10 1000 '10^300'
```

The table commands print CSV to standard output. The four columns after the dimension are the lower bound, estimate and trial upper bound (each minus one), then the leading term. All are rounded to nine decimal places. Individual dimensions can be integers from 2 through 10^300 or powers written as `10^k` for integer k from 1 through 300. The binary value is exact.

For larger dimensions the default method minimizes the scalar profile in the log of the exceptional power. It bisects the derivative sign change at 80 decimal digits to a bracket narrower than 10^-35 and checks the gap and its derivative against 10^-32. It repeats at 110 digits and, if necessary, 150 and 200, requiring agreement after conversion to double precision.

The optional `--grid-points N` method (N at least 32) combines geometric and linear grids and refines sampled minima by bounded minimization. Omit `--no-polish` to enable stationarity polishing in grid mode. These options also apply to individual dimensions and Figure 1. The tests independently minimize roots of the original equality equation, sampling the logarithm of the exceptional coordinate from 0.001 to the analytic tail cutoff for each table dimension. The lower endpoint is a sampling choice. Agreement at the reported precision gives numerical evidence without certifying floating-point bounds.

## Tail exponent

[qn_analysis.py](qn_analysis.py) is an importable module. Its functions accept a scalar or an array of finite natural logarithms of dimensions starting at log(2). For example, evaluate the binary exponent with

```sh
uv run --locked python -c "from math import log; from qn_analysis import q_from_log_n; print(q_from_log_n(log(2)))"
```

The exact formula is $q_n=\log n/W((n-1)/e)$. The numerical implementation uses Wright omega to evaluate the Lambert W term from log(n), avoiding construction of very large dimensions. Use `q_offset_from_log_n` for the offset from one.

## Figures 1 and 2

The following commands replace the corresponding vector PDFs in [the manuscript figures directory](../../papers/shannon-mean/figures/).

```sh
uv run --locked python pn_analysis.py --plot ../../papers/shannon-mean/figures/pn_comparison.pdf
uv run --locked python plot_pn_qn.py
```

Figure 1 samples dimensions from 3 to 10^300. Figure 2 adds all integers from 2 through 30 and selected powers of ten, and writes `pn_qn_comparison.pdf`. It plots both offsets and their difference scaled by log(n).

For separate copies after [building the paper](../../papers/shannon-mean/README.md), use the existing build directory. The optional `--csv` argument saves Figure 1's dimensions, log dimensions, offsets, leading term and ratio.

```sh
uv run --locked python pn_analysis.py --plot ../../papers/shannon-mean/build/check1.pdf --csv ../../papers/shannon-mean/build/check1.csv
uv run --locked python plot_pn_qn.py --output ../../papers/shannon-mean/build/check2.pdf
```
