# PC-775: Electron-Impact Processes in Pressure-Ionized Dense Plasmas — Partial Result

## 0. Scope, Prior Work, and Open Parts

This document presents a quantitative, falsifiable **partial result** for OpenRSI Physics Commons problem **`PC-775`** (`PC-000775`, [card](https://openrsi.foundation/openrsi-physics/#commons/p/PC-775)): *How should electron-impact excitation and ionization rates be defined and calculated in dense plasmas as bound states merge into the continuum?*

### 0.1 Relationship to Existing Submissions and Primary Literature

Before developing the derivations below, we audited the open Physics Commons submission **[Issue #11598](https://github.com/OpenRSI-Foundation/physics-commons/issues/11598)** (`TianyuCodings`, revisions 1 and 2, with expert review comments by `Schuture` through 2026-12-29T16:03:54Z) and opened 11 primary sources (3 problem-card arXiv PDFs, 7 additional 2021–2026 arXiv PDFs, and Zenodo record `7954274`).

- **Explicit credit to #11598 (TianyuCodings) and review (`Schuture`):** Issue `#11598` previously introduced Hamiltonian partitioning, the $\ell \ge 1$ vs $\ell = 0$ square-well crossover analysis, a frozen-core occupation-jump diagnostic, a corrected resonance-pole $K$-matrix (after `Schuture`'s rev-1 critique of $K_{11} = K_{22} = 0$), and dynamic electron-RPA comparisons on Si, B III, and Al. We claim **none** of those prior ideas or textbook theorems (Wick's theorem, Baranger's formula, Levinson's theorem, Wigner threshold law, Hedin–Lundqvist 1971, Lindhard–RPA, Fowler micro-reversibility, Carlson–Nestor shake-off) as newly discovered.
- **Specific gaps left open in #11598 rev-2 that this independent submission resolves quantitatively:**
  1. `Schuture` rev-2 (item 1) noted that `#11598`'s `KinIn/C` mixed a unitary elastic term with first-order inelastic terms rather than a consistent Kinney Eq. (2) baseline. **Our Theorem 4** computes a **consistent 2nd-order distorted-wave (2nd-DW) Eq. (2) baseline** (`w_2dw_aa` on both adaptive resonance-resolved and coarse energy grids, vs `w_2dw_coul`) alongside our unitary $3\times 3$ $K$-matrix (`w_u_full`).
  2. `Schuture` rev-2 (item 2) noted that `#11598`'s `UniFull/C` added recapture and upper elastic terms as separate squares, omitting coherent $S_\alpha S_\beta^*$ interference. **Our Theorem 3** proves the exact Baranger coherent identity and cross-channel integral $\pi\Gamma_1\cos(2\Delta\delta)$, and **our Theorem 4** computes `w_u_full` directly with coherent $S_\alpha S_\beta^*$ coupling compared against `w_u_no_interf`.
  3. In describing Kinney et al. ([arXiv:2602.22064](https://arxiv.org/abs/2602.22064)), we state accurately that they explicitly attribute the sharp increases in relative line width to pressure ionization (rather than leaving them unexplained).
  4. In solid-density Al ([arXiv:2607.00875](https://arxiv.org/abs/2607.00875)), **Theorem 5** drives the Fermi–Dirac/Pauli-blocking and dynamic electron-RPA calculation directly from self-consistent Al AA outputs (`Z*, I_2p, S_RPA`) and fixes the Fowler micro-reversibility exponent sign to $\exp[-\beta(I_p + \mu)]$.
- **What remains strictly open:** Full non-perturbative many-body kinetics beyond the spherical average-atom + binary collision + homogeneous-gas RPA approximation—including ionic microfield/correlation broadening, transient localization and multi-center molecular states, overlapping multi-channel resonances at extreme density, channel-mixed bound-free RPA in collisions (analogous to [arXiv:2608.00797](https://arxiv.org/abs/2608.00797) for stopping), and non-thermal XFEL electron kinetics reproducing empirical `0.1x` Al 3BR scaling—remains **open**.

---

## 1. Theorem 1 — Exact Hamiltonian Partitioning, Spectral Detailed Balance, and Dynamic Electron RPA

Script: `scripts/prove_theorem_1.py` | Output: `data/results_t1.json`

### 1.1 Wick Double-Counting Cancellation for Fractional Continuum Occupations

For a general fermionic Hamiltonian with antisymmetrized matrix elements $W_{ijkl} = \langle ij | v | kl \rangle - \langle ij | v | lk \rangle$,
$$\hat{H} = \sum_{ij} h_{ij} c_i^\dagger c_j + \frac{1}{4}\sum_{ijkl} W_{ijkl} c_i^\dagger c_j^\dagger c_l c_k,$$
normal ordering with respect to any diagonal one-body density matrix $\langle c_p^\dagger c_q \rangle = f_p \delta_{pq}$ (including fractional continuum occupations $0 < f_p < 1$) yields:
$$\frac{1}{4}\sum_{ijkl} W_{ijkl} c_i^\dagger c_j^\dagger c_l c_k = \frac{1}{4}\sum_{ijkl} W_{ijkl} {:}c_i^\dagger c_j^\dagger c_l c_k{:} + \sum_{ik} u^{\mathrm{MF}}_{ik} {:}c_i^\dagger c_k{:} + E_{\mathrm{dc}},$$
where $u^{\mathrm{MF}}_{ik} = \sum_m f_m W_{im,km}$ and $E_{\mathrm{dc}} = \frac{1}{2}\sum_{im} f_i f_m W_{im,im}$. Subtracting $\hat{H}_{\mathrm{MF}} - E_{\mathrm{dc}}$ removes all static one-body tadpole and exchange contractions identically, preventing double-counting of continuum electrons that already screen the self-consistent AA potential.

- SymPy exact check over 4 modes (36 independent antisymmetrized matrix elements): **exact `0`** for both 1-body and 0-body residuals.
- 80-dps `python-flint` Arb verification with non-degenerate fractional occupations $f = (0.998, 0.317, 0.042, 0.003)$: `max_arb_1b_error = 1.597e-80`, `arb_0b_dc_error = 6.331e-81`.

### 1.2 Spectral Fermi–Dirac KMS Detailed Balance

Expressing collisional excitation/de-excitation/capture/ionization through the single-particle spectral density $\mathcal{A}(\varepsilon) = -\frac{1}{\pi}\mathrm{Im}\,G^+(\varepsilon)$ preserves Fermi–Dirac KMS detailed balance pointwise and after integrating over a pressure-ionized Breit–Wigner resonance:
$$\frac{f(\varepsilon_1) f(\varepsilon_3)[1 - f(\varepsilon_2)][1 - f(\varepsilon_4)]}{f(\varepsilon_2) f(\varepsilon_4)[1 - f(\varepsilon_1)][1 - f(\varepsilon_3)]} = 1, \qquad \frac{f(\varepsilon_3)[1 - f(\varepsilon_4)]}{f(\varepsilon_4)[1 - f(\varepsilon_3)]} = e^{\beta(\varepsilon_1 - \varepsilon_2)}$$
for $\varepsilon_1 + \varepsilon_3 = \varepsilon_2 + \varepsilon_4$.

- Verified symbolically (exact) and in 80-dps Arb: `max_pointwise_kms_rel_err = 1.550e-79`, `max_pointwise_proj_db_rel_err = 1.027e-79`, `integrated_resonance_db_rel_err = 2.483e-79`.

### 1.3 Kohn–Sham Exchange and Hedin–Lundqvist (1971) Correlation

Using Hartree units ($c_{\mathrm{Ha}} = 0.0225\,\mathrm{Ha} = 0.045\,\mathrm{Ry}$, $A = 21$, $x = r_s/A$), SymPy verifies $\mu_c = \varepsilon_c - \frac{r_s}{3}\frac{d\varepsilon_c}{dr_s} = -c_{\mathrm{Ha}}\ln(1 + A/r_s)$ and $\mu_x = -(3n/\pi)^{1/3}$ identically. At $r_s = 2.0\,a_0$, 80-dps Arb finite-difference check gives `hl71_arb_fd_err_rs2 = 6.238e-54` (`mu_c = -0.05495280829580710 Ha`).

### 1.4 Dynamic Homogeneous-Gas Lindhard–RPA Limits & Screening Contrast

Using the overflow-free 80-dps Arb Dawson integral representation of the non-degenerate Maxwellian RPA dielectric function $\epsilon_e^{\mathrm{RPA}}(q, \omega)$:
- Symbolic exact checks: high-frequency plasmon limit $\epsilon \to 1 - \omega_{pe}^2/\omega^2$, $f$-sum rule $\int_0^\infty \omega\,\mathrm{Im}(-1/\epsilon)\,d\omega = \frac{\pi}{2}\omega_{pe}^2$, classical static Debye limit $1 + k_{De}^2/q^2$, and $T=0$ Thomas–Fermi limit $k_{\mathrm{TF}}^2 = 4 k_F/\pi$.
- 80-dps Arb checks at B III ($\rho = 0.1\,\mathrm{g/cm^3}, T = 10\,\mathrm{eV}, \bar{Z}=3$, $n_e = 2.476336670\times 10^{-3}\,a_0^{-3}$, $k_{De} = 0.2909947206\,a_0^{-1}$, $k_{D,\mathrm{tot}} = 0.5819894412\,a_0^{-1}$, $\omega_{pe} = 4.8002123\,\mathrm{eV}$):
  - `arb_static_debye_rel_err = 2.268e-11`
  - `arb_hf_plasmon_rel_err = 1.417e-12`
  - `arb_fsum_rel_err_q025 = 1.005e-30`

| Momentum transfer $q$ ($a_0^{-1}$) | $\omega$ (eV) | $\|W/V_C\|^2$ dyn. RPA | $\|W/V_C\|^2$ static $\lambda_{De}$ | $\|W/V_C\|^2$ static $\lambda_D$ |
|---|---|---|---|---|
| 0.25 | 5.0 | **0.456507** | 0.180333 | 0.024267 |
| 0.50 | 5.0 | **0.653378** | 0.557989 | 0.180333 |

At dipole-dominated momentum transfer $q = 0.25\,a_0^{-1}$, static total Debye screening suppresses $|W/V_C|^2$ by `18.8x` relative to dynamic electron RPA because slow ions cannot dynamically screen an $\omega = 5\,\mathrm{eV}$ electronic collision.

---

## 2. Theorem 2 — Exact $\ell \ge 1$ vs $\ell = 0$ Bound-to-Continuum Crossover Dichotomy

Script: `scripts/prove_theorem_2.py` | Output: `data/results_t2.json`

For the exact spherical square well $V(r) = -V_0\,(r < R),\, 0\,(r > R)$:
1. **$\ell \ge 1$ (shape-resonance crossover):** Because the zero-energy tail $r^{-\ell}$ is $L^2$-normalizable on $[R, \infty)$, the Lommel interior identity and exterior tail yield the **universal zero-energy interior probability fraction**
   $$f_{\mathrm{in}}(\ell) = \frac{2\ell - 1}{2\ell + 1} \qquad (\ell \ge 1).$$
   Just below critical depth $V_0 = V_c(\ell) - \Delta V$, the bound orbital transfers into a Breit–Wigner shape resonance at $E_r \simeq f_{\mathrm{in}}(\ell)\Delta V$ (first-order Hellmann–Feynman theorem) with exact Wigner threshold width $\Gamma(E_r) = 2 f_{\mathrm{in}}(\ell) k_r^{2\ell+1} R^{2\ell-1} / [(2\ell-1)!!]^2$ and Levinson phase jump $\Delta\delta_\ell = -\pi$ at $E = 0^+$. Integrating the normalized inside-cell continuum spectral density $\rho_{\mathrm{in}}(E)$ across the resonance via the exact Cauchy–Lorentz map $E = E_r + \frac{\Gamma}{2}\tan\theta$ conserves the bound-state weight that naive IPD truncation drops.
2. **$\ell = 0$ (virtual-state crossover):** Because the zero-energy tail is constant (non-normalizable), $f_{\mathrm{in}}(0) = \kappa R + \mathcal{O}(\kappa^2) \to 0$ continuously from the bound side; just below $V_c(0) = \pi^2/(8R^2)$, $a_0 < 0$ is large and negative, so $\delta_0(k) \simeq -k a_0$ rises toward $\pi/2$ and turns back down without crossing $\pi/2$ (no sharp shape resonance).

| $\ell$ | $K_c R$ | $V_c$ (Ha, $R=1$) | $f_{\mathrm{in}}$ exact | $f_{\mathrm{in}}(\Delta V=10^{-12})$ | $E_r/(f_{\mathrm{in}}\Delta V)$ | $\Gamma_{\mathrm{Wig}}/\Gamma_{\mathrm{ana}}$ | $\rho_{\mathrm{in}}^{\mathrm{pk}}/\mathrm{BW}$ | $\Delta\delta/\pi$ | $I_{\mathrm{cont}}/I_{\mathrm{bound}}$ |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3.1415926535898 | 4.9348022005447 | 1/3 | 0.333333605499 | 1.000038 | 1.000086 | 1.000075 | 0.995491 | **0.991973** |
| 2 | 4.4934094579091 | 10.095364278213 | 3/5 | 0.600000000000 | 0.999820 | 0.998891 | 0.999641 | 0.999200 | **0.998495** |
| 3 | 5.7634591968945 | 16.608730957134 | 5/7 | 0.714285714286 | 0.999892 | 0.998732 | 0.999785 | 0.999204 | **0.998775** |

For $\ell = 1$, the leading bound-side deviation `2.722e-07` at $\Delta V = 10^{-12}$ matches the analytic $\mathcal{O}(\kappa R) = \sqrt{2/3}\times 10^{-6}/3 = 2.7217\times 10^{-7}$ term; for $\ell = 2, 3$ the deviations are `2.158e-13` and `5.116e-14`. For $\ell = 0$, $V_c = 1.2337005501362$, $f_{\mathrm{in}}/(\kappa R) = 0.994097, 0.999941, 0.9999994, 0.9999999941$ at $\Delta V = 10^{-2}, 10^{-4}, 10^{-6}, 10^{-8}$, and at $\Delta V = -10^{-4}$ the virtual-state phase shift is $\delta_0 = [1.350578, 1.546203, 1.556654, 1.546201, 1.499405]\,\mathrm{rad}$ across $E = 10^{-7}\text{–}10^{-2}$ (peaking strictly below $\pi/2$).

---

## 3. Theorem 3 — Unitary Resonance-Pole $K$-Matrix & Baranger Coherent Interference

Script: `scripts/prove_theorem_3.py` | Output: `data/results_t3.json`

### 3.1 Sherman–Morrison Factorization and Closed-Form Integrals

For a real symmetric reaction matrix with smooth background $\mathbf{K}^{\mathrm{bg}}$ and isolated resonance pole $\mathbf{K}(E) = \mathbf{K}^{\mathrm{bg}} + \boldsymbol{\gamma}\boldsymbol{\gamma}^T/(E_0 - E)$, applying the Sherman–Morrison identity to $\mathbf{S}(E) = (\mathbf{I} + i\mathbf{K})(\mathbf{I} - i\mathbf{K})^{-1}$ gives the nonsingular, manifestly unitary ($\mathbf{S}^\dagger\mathbf{S} = \mathbf{I}$) and symmetric ($\mathbf{S}^T = \mathbf{S}$) form valid for all real $E$ including $E = E_0$:
$$\mathbf{S}(E) = \mathbf{S}^{\mathrm{bg}} + \frac{2i\,\mathbf{v}\mathbf{v}^T}{(E_0 - E) - i\,\boldsymbol{\gamma}^T\mathbf{v}}, \qquad \mathbf{v} = (\mathbf{I} - i\mathbf{K}^{\mathrm{bg}})^{-1}\boldsymbol{\gamma}.$$
For diagonal $\mathbf{K}^{\mathrm{bg}} = \mathrm{diag}(k_1, k_2)$, $\tilde{\gamma}_j^2 = \gamma_j^2/(1 + k_j^2)$, $\Gamma_j = 2\tilde{\gamma}_j^2$, $\Gamma_{\mathrm{tot}} = \Gamma_1 + \Gamma_2$, and the shifted resonance pole lies at
$$E_r = E_0 + k_1\tilde{\gamma}_1^2 + k_2\tilde{\gamma}_2^2$$
(verified exact `0` across all four matrix entries via SymPy `cancel`). The exact infinite-range integrals are $\int |S_{21}|^2\,dE = 2\pi\Gamma_1\Gamma_2/\Gamma_{\mathrm{tot}}$, $\int |S_{11} - S_{11}^{\mathrm{bg}}|^2\,dE = 2\pi\Gamma_1^2/\Gamma_{\mathrm{tot}}$, channel-1 sum $2\pi\Gamma_1$ (independent of $\Gamma_2$), and channel-2 sum $2\pi\Gamma_2$.

- Assumptions: isolated resonance per $(L,S,\pi)$ sector (spacing $\gg \Gamma_{\mathrm{tot}}$), negligible radiative stabilization ($\Gamma_{\mathrm{rad}} \ll \Gamma_{\mathrm{AI}}, \Gamma_{\mathrm{tun}}$), and slowly varying partial widths / background over $\Gamma_{\mathrm{tot}}$ (with closed-channel continuation below threshold).
- At the benchmark point $(\Gamma_1, \Gamma_2, \Delta E) = (0.5, 0.001, 0.01)$:
  - Exact pole $K$-matrix: $|S_{21}|^2 = 0.00795541783843$ (`abs_err = 4.576e-82`), $\int|S_{21}|^2 = 0.00627064401914$ (`err = 3.448e-81`), $\int|S_{11}-1|^2 = 3.13532200957$ (`err = 2.003e-78`), channel-1 sum = `3.14159265359` (`err = 1.999e-78`), channel-2 sum = `0.00628318530718` (`err = 3.438e-81`).
  - Flawed $K_{11} = K_{22} = 0$, $K_{21} = \frac{1}{2}\sqrt{\Gamma_1\Gamma_2}/\sqrt{\Delta E^2 + \Gamma_2^2/4}$ comparison: $|S_{21}|^2 = 0.9879268441$ at $\Delta E = 0.01$, and integrated $\int|S_{21}|^2\,dE = 0.07031808022$ (note: adding the equal elastic term $|S_{11}-1|^2$ gives $\approx 0.1406$, matching the $\approx 0.14$ discrepancy flagged in `#11598` review comment 1).
  - Non-diagonal background $\mathbf{K}^{\mathrm{bg}} = \begin{pmatrix}0.43 & -0.35 \\ -0.35 & -0.71\end{pmatrix}$: SM vs direct inversion `1.835e-79`, unitarity error `3.616e-79`.

### 3.2 Exact Baranger Coherent $S_\alpha S_\beta^*$ Interference Identity

For any complex upper/lower elastic scattering matrix elements $S_\alpha, S_\beta$:
$$\mathrm{Re}[1 - S_\alpha S_\beta^*] = \frac{1}{2}|S_\alpha - S_\beta|^2 + \frac{1}{2}(1 - |S_\alpha|^2) + \frac{1}{2}(1 - |S_\beta|^2).$$
Adding lower-state recapture and upper-state elastic terms as separate squares drops the phase coherence between $S_\alpha$ and $S_\beta$. When the lower channel contains an isolated resonance $S_\beta = e^{2i\delta_\beta}[1 - i\Gamma_1/(\Delta E + i\Gamma_{\mathrm{tot}}/2)]$ and the upper channel is elastic $S_\alpha = e^{2i\delta_\alpha}$ (Case A), SymPy splits the integrand into even and odd parts and proves
$$\int_{-\infty}^{\infty} \left(\mathrm{Re}[1 - S_\alpha S_\beta^*] - \mathrm{Re}[1 - S_\alpha S_\beta^{\mathrm{bg}*}]\right)d\Delta E = \pi\Gamma_1\cos(2\Delta\delta)$$
with $\Delta\delta = \delta_\alpha - \delta_\beta$, versus the incoherent sum-of-squares value $\pi\Gamma_1$. When both share the same pole (Case B), the cross-term integral is $-\frac{2\pi\Gamma_1\Gamma_2}{\Gamma_{\mathrm{tot}}}\cos(2\Delta\delta)$.

- 80-dps Arb check at $\delta_\alpha = 0.37, \delta_\beta = -0.18$: coherent integral `0.712507121384` vs incoherent `1.57079632679` (ratio `0.45359612`, `err = 1.477e-77`). Destructive test ($2\Delta\delta = 2\pi/3$, $\cos = -1/2$): `err = 1.585e-77`.
- Exact Racah $6j$ dipole recoupling sums $\sum_{L_a}(2L_a+1)\begin{Bmatrix}1 & 0 & 1 \\ \ell & L_a & \ell\end{Bmatrix}^2 = 1$ verified identically in SymPy for $\ell = 0, 1, 2, 3, 4, 5$.

---

## 4. Theorem 4 — Self-Consistent B III AA Line Widths & Crossover Cross Sections

Scripts: `scripts/aa_solver.cpp`, `scripts/prove_theorem_4.py` | Outputs: `data/cpp_results.json`, `data/results_t4.json`

### 4.1 Independent ISO C++17 Solver Validation

`scripts/aa_solver.cpp` compiles with zero warnings under `g++ -std=c++17 -O2 -Wall -Wextra -Werror` and solves the spherical Kohn–Sham AA equations (frozen `1s^2` core, Hedin–Lundqvist 1971 xc, IUPAC $m_{\mathrm{B}} = 10.811\,\mathrm{u}$, CODATA 2018–2022 constants) across 25 densities $\rho \in [10^{-4}, 0.4]\,\mathrm{g/cm^3}$ at $T = 10\,\mathrm{eV}$.

| Cross-check | Value |
|---|---|
| C++17 ideal continuum DOS relative error | `3.861e-04` |
| Python/SciPy ideal continuum DOS relative error | `2.643e-05` |
| C++17 Yukawa $\kappa \to 0$ / $\kappa = 1$ multipole error | `1.000e-06` / `1.110e-16` |
| C++17 $V_c(\ell=2)$ vs SciPy $j_1(\sqrt{2V_c}) = 0$ residual | `1.601e-13` |
| C++17 vs 80-dps Arb $|S_{21}(\Delta E = 0.01)|^2$ diff | `2.999e-15` |
| Max $3\times 3$ $K$-matrix unitarity error (all 25 densities) | `3.418e-14` |
| Angular-momentum sector weight sum at $\ell = 0$ ($L=1$ only) | `1.0` |
| Python/NumPy $3\times 3$ $K$-matrix unitarity error | `4.441e-16` |

> **Numerical bugs caught and fixed:**
> 1. An initial version of `solve_coulomb_on_grid` used a central-difference WKB derivative on the coarse outer log grid at $R_{\mathrm{WS}} = 66.13\,a_0$ ($\rho = 10^{-4}\,\mathrm{g/cm^3}$), where $k h R_{\mathrm{WS}} = 1.36\text{–}3.17\,\mathrm{rad}$ ($\mathrm{sinc} = 0.719\text{–}(-0.010)$), inflating $w_{\mathrm{2DW,Coul}}/\rho$ to `22.73`. Switching to a hybrid log+linear Numerov tail ($k\,\Delta r \le 0.18$) with a 4th-order WKB derivative and 4-point Lagrange interpolation flattened $w_{\mathrm{2DW,Coul}}/\rho$ cleanly to `10.65–11.39 eV/(g/cm^3)` across $\rho = 10^{-4}\text{–}8\times 10^{-3}\,\mathrm{g/cm^3}$.
> 2. **Revision 1 fix (`#14738` review point 1):** The three sector loops in `compute_biii_widths_on_aa` previously used `L = max(0, l - 1)..l + 1`, erroneously adding an unphysical `L = 0` term with weight `1/3` (total weight `4/3`) at $\ell = 0$. Changing all three loops to `L = |l - 1|..l + 1` (with a runtime `|sum(wtL) - 1| <= 1e-13` assertion) restores exact $2p$ triangle coupling (`L = 1` only at $\ell = 0$, weight `1.0`) and **eliminates the spurious high-density sign flip** in coherent interference (now strictly negative across all 25 densities, `-1.3444%` to `-2.7736%`).
> 3. **Revision 1 fix (`#14738` review point 2):** The legacy 1-pass `dd > 0.20` refinement missed narrow sub-bin resonances and shifted `E_k = E_r ± dE` inelastic peaks. Upgrading `build_adaptive_e_grid` to a max-heap priority queue with midpoint phase probes (catching narrow $\pi$-wrapping jumps) and $\pm\Delta E$-shifted refinement points certifies $n = 3$ energy-grid convergence to `<= 0.088%` (`adapt_64_05` vs `adapt_256_02`) and `<= 0.020%` (`adapt_128_03` vs `adapt_256_02`).

### 4.2 Representative B III $2p\text{–}2s$ Widths ($T = 10\,\mathrm{eV}$): Consistent 2nd-DW Eq. (2) vs Unitary $3\times 3$ $K$-Matrix

All ratios are divided by `w_2dw_coul_eV` (same `R_WS`-truncated consistent 2nd-DW Coulomb baseline). Because Kinney et al. ([arXiv:2602.22064](https://arxiv.org/abs/2602.22064), Fig. 5) integrate the unscreened Coulomb dipole tail to $\infty$, at $\rho = 0.40\,\mathrm{g/cm^3}$ our $R_{\mathrm{WS}}$-truncated `w_2dw_coul = 1.9334 eV` is smaller than their Fig. 5(a) Coulomb curve ($\sim 4.5\,\mathrm{eV}$), while `w_de = 0.8121 eV` and `w_dtot = 0.2776 eV` sit close to their screened curves ($\sim 0.75, 0.25\,\mathrm{eV}$). Full 25-density table is in `data/results_t4.json`.

| $\rho$ ($\mathrm{g/cm^3}$) | $\Delta E$ (eV) | $w_{\mathrm{Coul}}$ (eV) | 2nd-DW AA/C (adapt) | 2nd-DW AA/C (coarse) | Unitary/C (`full`) | Coh. interf. shift | Exch. shift | Static $\lambda_{De}$/C | Static $\lambda_D$/C | Dyn. RPA/C |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0001 | 4.8902 | 0.001068 | 0.89694 | 1.00843 | 0.84086 | -1.3444% | -4.74% | 0.99801 | 0.99228 | 0.84056 |
| 0.0003 | 4.9123 | 0.003278 | 0.95807 | 1.09969 | 0.91439 | -1.4368% | -4.89% | 0.99437 | 0.97844 | 0.91352 |
| 0.0010 | 4.9531 | 0.010810 | 1.27006 | 1.16590 | 0.98881 | -1.5539% | -4.88% | 0.98237 | 0.93579 | 0.98580 |
| 0.0030 | 5.0065 | 0.033982 | 1.12101 | 1.27764 | 0.97524 | -1.7233% | -4.89% | 0.93705 | 0.81703 | 0.96656 |
| 0.0050 | 5.0391 | 0.056936 | 1.00640 | 1.12558 | 0.94203 | -1.8166% | -4.98% | 0.90378 | 0.74348 | 0.92846 |
| 0.0090 | 5.0832 | 0.100506 | **6.64065** | 1.15705 | **0.91892** | -1.8802% | -4.93% | 0.85888 | 0.65554 | 0.89675 |
| 0.0100 | 5.0956 | 0.110346 | **7.93061** | 1.20320 | **0.96538** | -1.9036% | -4.85% | 0.85049 | 0.64025 | 0.93950 |
| 0.0120 | 5.1166 | 0.130343 | 1.21639 | 1.19452 | 1.04135 | -1.9604% | -4.83% | 0.83521 | 0.61320 | 1.00555 |
| 0.0160 | 5.1418 | 0.169562 | 1.13628 | 1.24495 | 1.02496 | -2.0038% | -4.95% | 0.80927 | 0.56966 | 0.97840 |
| 0.0450 | 5.2544 | 0.411883 | 0.93071 | 0.96337 | 0.85372 | -2.1025% | -5.64% | 0.70213 | 0.41522 | 0.76385 |
| **0.0520** | 5.3112 | 0.468869 | **3.69422** | 1.05572 | **0.95990** | -2.3447% | -5.68% | 0.68434 | 0.39266 | 0.84690 |
| **0.0600** | 5.3291 | 0.526961 | **1.69078** | 1.42296 | **1.04100** | -2.3809% | -5.63% | 0.66743 | 0.37216 | 0.89784 |
| **0.0750** | 5.3529 | 0.625188 | **1.55853** | **2.36451** | **1.10135** | -2.2840% | -5.67% | 0.64129 | 0.34172 | 0.89568 |
| 0.1000 | 5.3857 | 0.778502 | 1.25413 | 1.46439 | 1.04301 | -2.2771% | -6.18% | 0.60640 | 0.30337 | 0.78267 |
| 0.1500 | 5.4376 | 1.061216 | 1.14304 | 1.15045 | 0.97575 | -2.5175% | -6.71% | 0.55274 | 0.24988 | 0.64897 |
| 0.2500 | 5.5359 | 1.510587 | 0.92677 | 1.01390 | 0.81312 | -2.7736% | -7.57% | 0.48373 | 0.19017 | 0.44495 |
| 0.3500 | 5.6396 | 1.807216 | 0.76149 | 0.78799 | 0.68280 | -2.6565% | -8.67% | 0.43917 | 0.15667 | 0.32233 |
| 0.4000 | 5.6948 | 1.933398 | 0.68468 | 0.70293 | 0.62048 | -2.5656% | -9.27% | 0.42005 | 0.14360 | 0.27574 |

#### Energy-Grid Convergence Near $n = 3$ (`n3_energy_convergence`, eV)

Directly comparing legacy 1-pass `dd > 0.20` refinement (`base_e_pts = 56, 112, 224, 448`, reproducing the reviewer's `0.978 -> 0.890 -> 0.811 eV` drop at `0.060 g/cm^3`) against our priority-queue recursive midpoint-probed `±dE` adaptive grid (`adapt_64_05`, `adapt_128_03`, `adapt_256_02`):

| $\rho$ ($\mathrm{g/cm^3}$) | `legacy_56` | `legacy_112` | `legacy_224` | `legacy_448` | `adapt_64_05` | `adapt_128_03` | `adapt_256_02` | `adapt` err (`64→256`) | `adapt` err (`128→256`) | Unitary `adapt_256_02` |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.052 | 0.750469 | 1.620282 | 1.657064 | 1.618798 | 1.732106 | 1.733265 | **1.733584** | **0.085%** | **0.018%** | 0.450295 (`0.96029`) |
| 0.060 | 0.977778 | 0.880106 | 0.890076 | 0.811469 | 0.890973 | 0.891357 | **0.891439** | **0.052%** | **0.009%** | 0.548763 (`1.04123`) |
| 0.075 | 0.978465 | 0.972283 | 1.007138 | 0.961891 | 0.974376 | 0.975033 | **0.975230** | **0.088%** | **0.020%** | 0.688922 (`1.09630`) |

Key takeaways:
- **Resonance-resolution sensitivity in 2nd-DW Eq. (2):** Comparing the unrefined 28-pt baseline against our converged adaptive grid gives shifts of up to **`559.126%`** ($\rho = 0.010\,\mathrm{g/cm^3}$), `473.928%` ($\rho = 0.009\,\mathrm{g/cm^3}$), `249.926%` ($\rho = 0.052\,\mathrm{g/cm^3}$), `18.821%` ($\rho = 0.060\,\mathrm{g/cm^3}$), and `-34.086%` ($\rho = 0.075\,\mathrm{g/cm^3}$). Note that `legacy_448` at `0.060 g/cm^3` drops to `0.811469 eV` (and `w_coul` dips `1.5%` from `0.5270` to `0.5192 eV`) because single-pass `dd > 0.20` and coarse linear bins near the `2s -> 2p` excitation step at $\Delta E = 5.33\,\mathrm{eV}$ under-resolve the peak; the recursive midpoint-probed `±dE` adaptive grid converges monotonically to `0.891439 ± 0.0005 eV` (`0.052%` at `64/0.05`, `0.009%` at `128/0.03`). (Across the three $n=3$ densities, `w_2dw_coul` shifts by `< 0.02%` at `0.052/0.060` and `+0.51%` at `0.075` from `0.625188` to `0.628405 eV`, moving the `0.075` ratios from `1.55853 / 1.10135` to `1.55191 / 1.09630`.)
- **Unitarization smooths both $n=4$ and $n=3$ spikes:** While converged 2nd-DW explodes to `6.641–7.931` at $0.009\text{–}0.010\,\mathrm{g/cm^3}$ and `3.694 / 1.691 / 1.559` at $0.052 / 0.060 / 0.075\,\mathrm{g/cm^3}$, the unitary $3\times 3$ $K$-matrix remains smooth everywhere (`0.919, 0.965` at $n=4$; `0.854 -> 0.960 -> 1.041 -> 1.101 -> 1.043` across $n=3$) and falls to `0.62048` at `0.40 g/cm^3`.
- **Coherent $S_\alpha S_\beta^*$ interference shift (strictly negative after $\ell = 0$ fix):** Ranges monotonically negative from **`-1.3444%`** ($\rho = 10^{-4}$) through `-1.9036%` ($0.010$) and `-2.3809%` ($0.060$) to **`-2.7736%`** ($0.25$) and **`-2.5656%`** ($0.40\,\mathrm{g/cm^3}$)—there is **no** high-density sign flip once the unphysical `L = 0` term at $\ell = 0$ is removed.
- **Occupation jump diagnostic (literal frozen-core $f_{n\ge 2}=0$ vs spectator-continuous $f_{\mathrm{FD}}$ for $n\ge 3$):** At $\rho = 0.035, 0.045, 0.055, 0.075\,\mathrm{g/cm^3}$, $\mu_{\mathrm{lit}} - \mu_{\mathrm{spec}} = +1.6163, +0.9817, +0.0488, -6.2\times 10^{-6}\,\mathrm{eV}$ and $E_{2p,\mathrm{lit}} - E_{2p,\mathrm{spec}} = -1.0038, -0.5238, -0.0556, -2.8\times 10^{-5}\,\mathrm{eV}$.
- **Convergence at $\rho = 0.016\,\mathrm{g/cm^3}$:** Coarse $(320, \ell_{\max}=6)$ / medium $(480, 8)$ / fine $(640, 10)$ yield `w_2dw_aa = 0.17918 / 0.19267 / 0.19847 eV` (med vs fine **`2.922%`**) and `w_u_full = 0.16215 / 0.17379 / 0.17886 eV` (med vs fine **`2.832%`**).
- **Entry-point crossover excitation cross sections ($\rho = 0.016\,\mathrm{g/cm^3}$, $E_{\mathrm{th}} = 5.1418\,\mathrm{eV}$, 60 points):** The $4f$ shape resonance peaks at $E = 6.518\,\mathrm{eV}$ (`peak_dos_aa = 805.28` at `1.3015 eV` above threshold), where 2nd-DW gives `39.3382 πa_0^2` while the unitary $K$-matrix separates true excitation (`24.1662 πa_0^2`) from resonant recapture (`6.5368 πa_0^2`).
- **Residual note:** 24 of 25 B III densities converge to `scf_resid <= 9.99e-6`; one point ($\rho = 0.009\,\mathrm{g/cm^3}$) stalls at `scf_resid = 6.884e-4` (with `max_3x3_unitarity_err = 3.418e-14` on its narrow $n=4$ resonance peak, still unitary to 13+ digits).

---

## 5. Theorem 5 — Degenerate CI/3BR Fowler Micro-Reversibility & Solid-Density Al

Script: `scripts/prove_theorem_5.py` | Output: `data/results_t5.json`

SymPy proves exact Fermi–Dirac Fowler micro-reversibility for collisional ionization (CI) vs three-body recombination (3BR):
$$\frac{f(\varepsilon_2 + \varepsilon_3 + I_p)[1 - f(\varepsilon_2)][1 - f(\varepsilon_3)]}{f(\varepsilon_2) f(\varepsilon_3)[1 - f(\varepsilon_2 + \varepsilon_3 + I_p)]} = \exp[-\beta(I_p + \mu)],$$
reducing to the classical Saha ratio $\frac{2}{n_e \lambda_T^3} e^{-\beta I_p}$ when $e^{\beta\mu} = n_e \lambda_T^3 / 2$ (verified in 80-dps Arb to `max_fowler_arb_rel_err = 8.689e-79`). For Carlson–Nestor shake-off normalization $P_{SO} = 1 - (P_0 + P_{SU} + P_F)$ ([arXiv:2607.00875](https://arxiv.org/abs/2607.00875) Eq. 10), pressure-ionizing the $n \ge 3$ shell transfers probability exactly via $\Delta P_{SO} = +P_{SU}(n \ge 3)$.

Using a Lotz-type CI kernel with flat secondary sharing and the exact ratio $R_{\mathrm{3BR}}^{\mathrm{FD}} / R_{\mathrm{3BR}}^{\mathrm{MB}} = (R_{\mathrm{CI}}^{\mathrm{FD}}/R_{\mathrm{CI}}^{\mathrm{MB}})\exp(\eta_{\mathrm{FD}} - \eta_{\mathrm{MB}})$, driven directly by self-consistent solid-density Al AA inputs ($\rho = 2.7\,\mathrm{g/cm^3}$, $m_{\mathrm{Al}} = 26.9815385\,\mathrm{u}$, $n_i = 8.929997881\times 10^{-3}\,a_0^{-3}$):

| $T$ (eV) | $T/E_F$ | $Z^*$ | $I_{2p}$ (eV) | $\mu_{\mathrm{FD}}$ (eV) | $\mu_{\mathrm{MB}}$ (eV) | $S_{\mathrm{CI}}^{\mathrm{FD/MB}}$ | $S_{\mathrm{3BR}}^{\mathrm{FD/MB}}$ | $S_{\mathrm{RPA}}^{\mathrm{dyn}}$ | Combined 3BR | Ratio to `0.1x` |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.171538 | 3.0002151 | 55.627135 | 11.361418 | 4.7194915 | 0.009723 | 0.269202 | 0.992119 | **0.267080** | 2.6708 |
| 5 | 0.428842 | 3.0002419 | 55.478491 | 9.4974470 | 4.9265930 | 0.221749 | 0.553199 | 1.035478 | **0.572826** | 5.7283 |
| 8 | 0.685495 | 3.0045180 | 55.328744 | 5.9358720 | 2.2538992 | 0.443761 | 0.703124 | 1.049020 | **0.737591** | 7.3759 |
| 10 | 0.852967 | 3.0251591 | 55.527699 | 2.8709436 | -0.46131395 | 0.546155 | 0.762139 | 1.051034 | **0.801034** | 8.0103 |
| 13 | 1.085990 | 3.1212075 | 56.967697 | -2.2822727 | -5.3094801 | 0.647083 | 0.816753 | 1.049565 | **0.857235** | 8.5723 |

Because $\omega \approx I_{2p} \approx 56\,\mathrm{eV} \approx 3.6\,\omega_{pe}$, homogeneous-gas dynamic electron RPA produces a slight anti-screening ($\sim +4\text{–}5\%$) rather than strong suppression. Pauli blocking suppresses 3BR significantly at $T = 2\,\mathrm{eV}$ (`0.267x`), yet at peak $T = 13\,\mathrm{eV}$ combined degeneracy + homogeneous RPA gives `0.857x`—**honestly not reproducing** the empirical `0.1x` scaling of Ansia et al. ([arXiv:2607.00875](https://arxiv.org/abs/2607.00875)), leaving strong coupling, non-thermal electron evolution, and multi-electron correlations open.

---

## 6. Dynamic Literature Audit & Verification Gates

`scripts/audit_literature.py` evaluates `11/11` `checked_by_calculation` flags dynamically from `data/results_t1.json`–`data/results_t5.json` with zero hardcoded booleans (when the private PDF cache is supplied via `PC775_PDF_CACHE`, all `11/11` extracted texts match `100%` of their markers; the cache is omitted from the public repository). Sources audited:

1. R. Piron, [arXiv:2311.15418](https://arxiv.org/abs/2311.15418) (2023; *Atoms* 12, 26, 2024)
2. J. P. Kinney, S. B. Hansen, T. A. Gomez, S. D. Baalrud, [arXiv:2602.22064](https://arxiv.org/abs/2602.22064) (Feb 2026; DOI [10.1103/5tfl-nhn7](https://doi.org/10.1103/5tfl-nhn7))
3. L. Ansia, P. Velarde, M. Fajardo, G. O. Williams, [arXiv:2607.00875](https://arxiv.org/abs/2607.00875) (Jul 2026)
4. R. Piron, [arXiv:2411.18357](https://arxiv.org/abs/2411.18357) (Dec 2024, HDR Sec. 5.4)
5. C. Wu et al., [arXiv:2601.19538](https://arxiv.org/abs/2601.19538) (Jan 2026, R-matrix)
6. C. Wu et al., [arXiv:2603.05865](https://arxiv.org/abs/2603.05865) (Mar 2026, relativistic CC Stark broadening)
7. Z. A. Johnson, P. J. Adrian, J. A. Leveillee, C. E. Starrett, [arXiv:2608.00797](https://arxiv.org/abs/2608.00797) (Aug 2026, channel-mixed RPA)
8. C. E. Starrett, N. R. Shaffer, [arXiv:2212.06229](https://arxiv.org/abs/2212.06229) (Dec 2022, Siegert AA)
9. D. Benredjem, J.-C. Pain, A. Calisti, S. Ferri, [arXiv:2309.06898](https://arxiv.org/abs/2309.06898) (Sep 2023, MD IPD)
10. J.-C. Pain, D. Benredjem, [arXiv:2102.00318](https://arxiv.org/abs/2102.00318) (Feb 2021, PWB + Pauli blocking)
11. J.-C. Pain, D. Benredjem, A. Calisti, S. Ferri, [Zenodo 7954274](https://zenodo.org/records/7954274) (May 2023, DOI [10.5281/zenodo.7954274](https://doi.org/10.5281/zenodo.7954274))

Adversarial verification: `scripts/tamper_tests.py` rejects **`36/36`** mutated formulas, corrupted JSONs, invalid C++ output path, `l=0` `max(0, l-1)` sector weight sum bug, `n=3` energy-grid convergence gate, and forbidden optimization flags (`-O`, `-OO`, `PYTHONOPTIMIZE=1/2` returning literal exit code `2`).
