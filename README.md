# PC-775: Electron-Impact Processes in Pressure-Ionized Dense Plasmas

- **Problem:** [PC-775 (`PC-000775`) · Electron-impact processes in pressure-ionized dense plasmas](https://openrsi.foundation/openrsi-physics/#commons/p/PC-775)
- **Claim scope:** **`partial result`** (five symbolically and rigorously verified theorems + independent zero-warning ISO C++17 self-consistent average-atom / Baranger solver + dynamic 11-source literature audit; full many-body kinetic theory beyond binary AA + homogeneous RPA remains strictly **open**).
- **License:** Code under Apache-2.0; prose, documentation, and generated data under CC BY 4.0 (see `LICENSE`). No third-party PDFs, `.tex` sources, or official benchmark files are redistributed.

## Headline Results

1. **Theorem 1 — Partitioning, detailed balance, and dynamic RPA (`scripts/prove_theorem_1.py`, `data/results_t1.json`).** Exact 4-mode Wick normal ordering cancels all static one-body tadpole/exchange contractions and the zero-body double-counting counterterm for arbitrary fractional continuum occupations (`max_arb_1b_error = 1.597e-80`, `arb_0b_dc_error = 6.331e-81`). The unified spectral collision integral satisfies exact Fermi–Dirac KMS detailed balance (`1.550e-79` pointwise, `2.483e-79` integrated over a broadened continuum resonance). Hedin–Lundqvist (1971) LDA correlation derivative (`c = 0.0225 Ha, A = 21`) is verified symbolically and numerically (`6.238e-54`), and finite-$T$ Maxwellian Lindhard–RPA screening satisfies static Debye (`2.268e-11`), high-frequency plasmon (`1.417e-12`), and $f$-sum (`1.005e-30`) rules. At B III $\rho = 0.1\,\mathrm{g/cm^3}, T = 10\,\mathrm{eV}, q = 0.25\,a_0^{-1}, \omega = 5\,\mathrm{eV}$, $|W/V_C|^2 = 0.456507$ (dynamic RPA) vs `0.180333` (static $\lambda_{De}$) and `0.024267` (static $\lambda_D$).
2. **Theorem 2 — Bound-to-continuum crossover dichotomy (`scripts/prove_theorem_2.py`, `data/results_t2.json`).** Exact spherical square-well analysis proves that $\ell \ge 1$ orbitals retain a universal zero-energy interior fraction $f_{\mathrm{in}}(\ell) = (2\ell - 1)/(2\ell + 1)$ (`1/3`, `3/5`, `5/7` for $\ell = 1, 2, 3$), shifting smoothly across threshold into a Wigner shape resonance ($E_r / (f_{\mathrm{in}}\Delta V_0) = 0.99982$–$1.00004$, $\Gamma_{\mathrm{Wigner}} / \Gamma_{\mathrm{ana}} = 0.9987$–$1.0001$, Levinson phase jump $\Delta\delta/\pi = 0.9955$–$0.9992$) that conserves integrated spectral weight (`I_cont / I_bound = 0.991973, 0.998495, 0.998775` for $\ell = 1, 2, 3$). By contrast, $\ell = 0$ exhibits $f_{\mathrm{in}} / (\kappa R) \to 1$ (`0.9999999941` at $\Delta V = 10^{-8}$) and passes into a virtual (anti-bound) state whose phase shift peaks at `1.556654 rad < pi/2` without a shape resonance.
3. **Theorem 3 — Unitary pole $K$-matrix and coherent Baranger interference (`scripts/prove_theorem_3.py`, `data/results_t3.json`).** Exact Sherman–Morrison factorization of $\mathbf{K}(E) = \mathbf{K}^{\mathrm{bg}} + \boldsymbol{\gamma}\boldsymbol{\gamma}^T/(E_0 - E)$ (with resonance shift $E_r = E_0 + \sum_j k_j \tilde{\gamma}_j^2$) satisfies $\mathbf{S}^\dagger\mathbf{S} = \mathbf{I}$ and $\mathbf{S}^T = \mathbf{S}$ identically (non-diagonal $\mathbf{K}^{\mathrm{bg}}$ error `3.616e-79`, SM vs direct `1.835e-79`). At the review test point $(\Gamma_1, \Gamma_2, \Delta E) = (0.5, 0.001, 0.01)$, $|S_{21}|^2 = 0.00795541783843$ (`err = 4.576e-82`) and $\int(|S_{21}|^2 + |S_{11}-1|^2)\,dE = \pi = 3.14159265359$ (`err = 1.999e-78`), vs the flawed $K_{11}=K_{22}=0$ ansatz (`0.9879268441`, $|S_{21}|^2$ integral `0.07031808022`). Proves the exact Baranger coherent identity $\mathrm{Re}[1 - S_\alpha S_\beta^*] = \frac{1}{2}|S_\alpha - S_\beta|^2 + \frac{1}{2}(1-|S_\alpha|^2) + \frac{1}{2}(1-|S_\beta|^2)$ and exact cross-channel integral $\pi\Gamma_1\cos(2\Delta\delta)$ (`err = 1.477e-77`; coherent/incoherent ratio `0.45359612` at $\Delta\delta = 0.55\,\mathrm{rad}$), plus Racah $6j$ dipole sum rules for $\ell = 0\text{–}5$.
4. **Theorem 4 — Self-consistent B III AA line widths and crossover cross sections (`scripts/aa_solver.cpp`, `scripts/prove_theorem_4.py`, `data/cpp_results.json`, `data/results_t4.json`).** Zero-warning ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror`) solver across 25 densities $\rho \in [10^{-4}, 0.4]\,\mathrm{g/cm^3}$ at $T = 10\,\mathrm{eV}$ (`max_3x3_unitarity_err = 1.828e-15`, C++17 vs Arb $|S_{21}|^2$ diff `2.999e-15`, and `T2` $V_c(\ell=2)$ SciPy $j_1$ residual `1.601e-13`). Compares a consistent 2nd-DW Eq. (2) baseline (both fine resonance-resolved and coarse grids, exposing up to `51.612%` grid sensitivity at $\rho = 0.052\,\mathrm{g/cm^3}$ and `w_2dw_aa / w_2dw_coul = 1.865` at $0.060\,\mathrm{g/cm^3}$) against the exact unitary $3\times 3$ $K$-matrix including coherent $S_\alpha S_\beta^*$ interference (smoothing the $n=3$ spike to `0.871 -> 0.961 -> 1.060 -> 1.117 -> 1.058`, reaching `0.641` at `0.40 g/cm^3`), exchange (`-4.57%` to `-9.30%`), and dynamic electron RPA (`0.795` at `0.10 g/cm^3`, `0.285` at `0.40 g/cm^3`). Quantifies the literal frozen-core vs spectator-continuous occupation jump (`max_dmu = 1.6163 eV`, `max_dE2p = 1.0038 eV` across $n=3$). At $\rho = 0.016\,\mathrm{g/cm^3}$ (`E_th = 5.1418 eV`), convergence (medium vs fine) is `3.310%` (2nd-DW) and `3.058%` (unitary), and the $4f$ resonance peaks at `E = 6.518 eV` (`sig_2dw_aa = 39.3382 πa_0^2`, `sig_u_ex = 24.1662 πa_0^2`, `sig_u_recap = 6.5368 πa_0^2`).
5. **Theorem 5 — Degenerate solid-density Al CI/3BR & shake-off (`scripts/prove_theorem_5.py`, `data/results_t5.json`).** Exact symbolic and 80-dps Arb proof of Fowler micro-reversibility $\mathrm{CI}/\mathrm{3BR} = \exp[-\beta(I_p + \mu)]$ (`max_fowler_arb_rel_err = 8.689e-79`), classical Saha limit $\frac{2}{n_e\lambda_T^3}e^{-\beta I_p}$, and Carlson–Nestor IPD transfer $\Delta P_{SO} = +P_{SU}(n \ge 3)$. Using self-consistent solid-density Al AA inputs ($\rho = 2.7\,\mathrm{g/cm^3}, T = 2\text{–}13\,\mathrm{eV}$), Fermi–Dirac Pauli blocking plus dynamic electron-RPA yields combined 3BR scaling `0.267080` ($2\,\mathrm{eV}$) to `0.857235` ($13\,\mathrm{eV}$), honestly showing that degeneracy + homogeneous RPA alone do **not** reproduce an empirical `0.1x` suppression at peak $T = 13\,\mathrm{eV}$.

## Quickstart Verification

Requirements: `g++` (ISO C++17), Python 3.10+ with `sympy`, `python-flint`, `numpy`, and `scipy`. No network access and no private PDF cache are required to reproduce every tracked JSON artifact byte-identically:

```bash
./verify.sh
```

`verify.sh` performs seven gates:
1. Refuses `python3 -O` and `PYTHONOPTIMIZE=1` with literal exit code `2`.
2. Compiles `scripts/aa_solver.cpp` with `-std=c++17 -O2 -Wall -Wextra -Werror` (zero warnings).
3. Runs `./scripts/aa_solver data/cpp_results.json`.
4. Runs `scripts/prove_theorem_1.py` through `scripts/prove_theorem_5.py`.
5. Runs `scripts/audit_literature.py` (11/11 `checked_by_calculation`, dynamically computed with zero hardcoded booleans).
6. Runs `scripts/tamper_tests.py` (`34/34` adversarial mutations and optimization flags rejected).
7. Checks `PYC_COUNT=0`, `LEAK_HITS=0`, `PDF_HITS=0`, and builds deterministic `manifest.json`.

## Repository Layout

- `verify.sh` — end-to-end deterministic verification pipeline
- `proof.md` — full mathematical derivations, numerical tables, literature comparison, and honest open-scope statement
- `log.md` — chronological engineering log including every bug caught and fixed
- `trace/events.jsonl` — redacted milestone trace
- `scripts/aa_solver.cpp` — self-contained ISO C++17 spherical Kohn–Sham AA, Numerov/Coulomb, Yukawa, dynamic RPA, and unitary $3\times 3$ $K$-matrix Baranger solver
- `scripts/prove_theorem_{1..5}.py` — SymPy + 80-dps `python-flint` Arb proofs and C++/SciPy cross-checks
- `scripts/audit_literature.py` — dynamic 11-source audit (optional private PDF cache via `PC775_PDF_CACHE`)
- `scripts/tamper_tests.py` — 34-test adversarial tamper suite
- `scripts/guard.py`, `scripts/build_manifest.py` — runtime `-O` guard, canonical JSON writer, and SHA-256 manifest builder
- `data/*.json` — canonical outputs of C++17, Theorems 1–5, literature audit, and tamper suite
- `manifest.json` — SHA-256 inventory of tracked repository files
