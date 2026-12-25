# Hyperfine thresholds in holmium atoms

These files accompany paper 130. Run the commands from this directory with Python 3.10 or later and assertions enabled. All numerical inputs are included. The TeX source contains the figures and compiles independently of these scripts.

## Exact checks with the Python standard library

- `python3 central.py` verifies Claude's counterexample in Theorem 5.2. It certifies the three sector comparisons by rational pivots at three fields. These comparisons prove at least two changes in the first excited sector.
- `python3 ho_ratio.py` verifies the finite part of the proof of Theorem 5.5 for arbitrary increasing holmium multiplet energies. It checks the matrix comparison, free weight 3/10, trial bounds and the ordered six-variable domain by rational arithmetic. The subdivision has 2,651 terminal boxes and maximum depth 39.
- `python3 certificate.py` certifies the crossing field, transition frequency, slope, magnetic moment, tensor coupling, response fractions and derivatives with respect to the seven hyperfine intervals. Its enclosures refer to the decimal inputs of the two-term reference model, not to experimental uncertainty.

## Supplementary calculations

Install NumPy, SciPy and SymPy for the following commands.

- `python3 central.py --plot-data` also prints the numerical crossing estimates and data for Figure 1.
- `python3 holmium.py` compares all 128 energy levels in two bases at 161 fields, checks the tilted light shift by full diagonalization and reproduces numerical examples in Sections 6 to 8. Its final grid gives the two curves of Figure 2. Figure 3 uses the analytic formulas with the printed tensor coefficients.
- `python3 physics.py` imports holmium.py. It compares the effective four-multipole fit with the reference model, varies the Zeeman factors, gives the dysprosium illustration, checks the tail ratios of Section 6 and evaluates the single and double contributions to the second-order magnetic pair energy.
- `python3 bilinear.py` checks the three differential expressions in Section 4 with SymPy on examples including holmium, leaving the field and the Zeeman ratio symbolic. For equal spins only the central and left expressions are needed.

Unless indicated otherwise, fields are in tesla and frequencies in GHz. The models are confined to one electronic level. The trap depth and interatomic separation are illustrative.
