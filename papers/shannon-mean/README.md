# Sharp power-mean and tail exponents for the Shannon mean

Massimiliano Stignani · [Manuscript PDF](../shannon-mean.pdf) · [LaTeX source](main.tex)

The paper determines the largest power-mean order bounded by the Gini mean $G_{1,1}$ in each dimension and the larger exponent available for exceedance counts. It relates the two exponents to a universal strong law for empirical power means and treats weighted comparisons through the smallest atom of a finite reference law.

## Build and refresh

Install Perl and a TeX distribution with pdfLaTeX, latexmk and the packages in [header.tex](header.tex), including placeins. Put Perl and latexmk on your PATH. Both figure PDFs are included.

Open the repository root in VS Code with LaTeX Workshop, open [main.tex](main.tex) and run **LaTeX Workshop: Build LaTeX project**. Automatic builds use the same recipe when enabled. The equivalent command from the repository root in PowerShell or a Linux shell is

```sh
perl papers/build-paper.pl papers/shannon-mean/main.tex
```

The local [.latexmkrc](.latexmkrc) selects PDF output and the build directory. LaTeX Workshop previews `papers/shannon-mean/build/main.pdf` with its SyncTeX file. A successful build also refreshes [papers/shannon-mean.pdf](../shannon-mean.pdf), the copy intended for Git. Check `papers/shannon-mean/build/main.log` for diagnostics. To regenerate Table 1 and both plots see the [numerical instructions](../../numerics/shannon_mean/README.md).

## Citation

Massimiliano Stignani. *Sharp power-mean and tail exponents for the Shannon mean*. Manuscript.
