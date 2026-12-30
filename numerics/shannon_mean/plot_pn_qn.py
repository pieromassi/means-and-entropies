"""Generate the theoretical manuscript's second figure.

From numerics/shannon_mean: uv run --locked python plot_pn_qn.py
Use --output PATH to write the same vector figure elsewhere.
"""

import argparse
from math import log
from pathlib import Path

import numpy as np

from pn_analysis import bisect_pn, plot_dimensions
from qn_analysis import q_offset_from_log_n

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2]
    / "papers" / "shannon-mean" / "figures" / "pn_qn_comparison.pdf"
)


def make_plot(output):
    """Compare the two offsets and their normalized gap at integer dimensions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dimensions = sorted(set(plot_dimensions()) | set(range(2, 31))
                        | {10**power for power in (6, 12, 100, 300)})
    length = np.array([log(n) for n in dimensions])
    p_offset = np.array([bisect_pn(n).p - 1.0 for n in dimensions])
    q_offset = q_offset_from_log_n(length)
    scaled_gap = length * (q_offset - p_offset)

    fig, (offsets, gap) = plt.subplots(
        2, 1, figsize=(8.4, 6.0), sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1]}, layout="constrained",
    )
    offsets.loglog(length, p_offset, color="#172b4d", lw=2,
                   label=r"$\widehat p_n-1$")
    offsets.loglog(length, q_offset, color="#ad4929", lw=2, ls="--",
                   label=r"$q_n-1$")
    offsets.set_ylabel("Exponent offset")
    offsets.legend(frameon=False, fontsize=9)

    gap.semilogx(length, scaled_gap, color="#172b4d", lw=2)
    gap.axhline(1, color="#525966", ls="--", lw=1.4)
    gap.set(xlabel=r"$L=\log n$ (log scale)",
            ylabel=r"$L(q_n-\widehat p_n)$")

    for axis in (offsets, gap):
        axis.grid(which="major", color="#dce0e7", lw=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    make_plot(args.output)


if __name__ == "__main__":
    main()
