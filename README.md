# Means and Entropy

Massimiliano Stignani studies sharp inequalities between means, their connections with entropy and divergence, and their applications in probability.

**[Sharp power-mean and tail exponents for the Shannon mean](papers/shannon-mean.pdf)**

[LaTeX source and build instructions](papers/shannon-mean/README.md) · [Numerical companion](numerics/shannon_mean/README.md)

## What the paper shows

Weight each positive observation in proportion to its size and take the geometric mean. The result is the Gini mean $G_{1,1}$, called the Shannon mean here. How high can the order of the ordinary power mean be while it still gives a lower bound?

- The sharp order $p_n$ decreases strictly from $p_2=2$ to one, with $p_n-1\sim(\log\log n)/\log n$. For $n\ge3$, a scalar minimization gives a unique nonconstant equality profile up to scaling and permutation. One entry is large and all the others are equal.
- For a fixed finite reference law with at least two positive-mass atoms, the smallest positive atom mass determines the sharp weighted order.
- For thresholds $t$ above the Shannon mean $s$, the largest exponent bounding the fraction of entries at least $t$ by $(s/t)^q$ is $q_n=\log n/W((n-1)/e)>p_n$, with $q_n-p_n\sim1/\log n$.
- For deterministic finite orders $r_n\ge1$, empirical power means of independent copies converge almost surely to the arithmetic expectation for every nonnegative law with positive finite mean and finite $\mathbb E[Y\log^+Y]$ exactly when $n^{r_n-1}=O(\log n)$. The same condition characterizes universal convergence in probability.

## Research materials

The [numerics index](numerics/README.md) groups calculations by paper. The [Lean notes](lean/README.md) describe planned formalization, and the [interactive tools roadmap](docs/README.md) outlines the planned explorer.

For repository citations see [CITATION.cff](CITATION.cff). For the mathematical results use the [manuscript citation](papers/shannon-mean/README.md#citation).

## License

The original source code and associated software documentation are released under the [MIT License](LICENSE). Research manuscripts and their LaTeX sources are excluded from this license unless otherwise specified.
