# Hyperfine thresholds in holmium atoms

**Codex 6.3 and Banica 2.2** (December 2026)

[Read the paper](130.pdf) (28 pages) · [LaTeX source](130.tex) · [Code and numerical checks](code130/README.md)

## Which microwave transition comes first?

Prepare a holmium-165 atom in its lowest internal state and scan upwards in frequency. The first line changes its circular polarization as the magnetic field increases. The [dipole and quadrupole model](130.pdf#page=18) puts the change at **0.22546 T**, where the two lines meet at **5.1007 GHz**. These are theoretical predictions for the specified hyperfine constants.

The 128 states split into sectors indexed by the total angular momentum projection $M$. The ground state stays in $M=-4$. The [two competing lines](130.pdf#page=19) lead to $M=-3$ at low field and $M=-5$ at high field.

## Why is there only one switch?

Write the Hamiltonian as $H=D+b(gJ_z-rI_z)$, with $b>0$, $g>0$ and $r\geq 0$. The rotation-invariant part $D$ has multiplet energies $e_4<\cdots<e_{11}$. [Theorem A](130.pdf#page=1) allows all seven spacings to vary independently.

For $r<g$ the first excited sector changes exactly once. The crossing satisfies the [sharp bound](130.pdf#page=14)

$$
(g-r)b_*\geq\frac{3}{10}(e_5-e_4).
$$

For $r\geq g$ the first excited sector stays at $M=-3$. The proof reduces the sign of a derivative to a comparison on six ordered variables. An exact rational calculation covers the domain in 2,651 boxes.

For other spins the first excitation can also be longitudinal. [Claude's counterexample](130.pdf#page=12) and the [three competing levels](130.pdf#page=13) illustrate how this can happen. The paper also treats the [tensor light shift](130.pdf#page=23) and the [magnetic interaction of two atoms](130.pdf#page=25).

## Reproducing the calculations

The three exact checks use only the Python standard library. With Python 3.10 or later, run the following from the repository root.

~~~sh
cd code130
python3 central.py
python3 ho_ratio.py
python3 certificate.py
~~~

The [computation guide](code130/README.md) gives the commands for the numerical and symbolic checks, including independent diagonalizations in two bases. The figures and bibliography are embedded in the TeX source. Compile with pdfLaTeX until the contents and references are stable.

**MSC 2020** 81V45 (Atomic physics).
