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
| Max $3\times 3$ $K$-matrix unitarity error (all 25 densities) | `1.828e-15` |
| Python/NumPy $3\times 3$ $K$-matrix unitarity error | `4.441e-16` |

> **Numerical bug caught and fixed:** An initial version of `solve_coulomb_on_grid` used a central-difference WKB derivative on the coarse outer log grid at $R_{\mathrm{WS}} = 66.13\,a_0$ ($\rho = 10^{-4}\,\mathrm{g/cm^3}$), where $k h R_{\mathrm{WS}} = 1.36\text{–}3.17\,\mathrm{rad}$ ($\mathrm{sinc} = 0.719\text{–}(-0.010)$), inflating $w_{\mathrm{2DW,Coul}}/\rho$ to `22.73`. Switching to a hybrid log+linear Numerov tail ($k\,\Delta r \le 0.18$) with a 4th-order WKB derivative and 4-point Lagrange interpolation flattened $w_{\mathrm{2DW,Coul}}/\rho$ cleanly to `10.63–11.41 eV/(g/cm^3)` across $\rho = 10^{-4}\text{–}8\times 10^{-3}\,\mathrm{g/cm^3}$.

### 4.2 Representative B III $2p\text{–}2s$ Widths ($T = 10\,\mathrm{eV}$): Consistent 2nd-DW Eq. (2) vs Unitary $3\times 3$ $K$-Matrix

All ratios are divided by `w_2dw_coul_eV` (same `R_WS`-truncated consistent 2nd-DW Coulomb baseline). Because Kinney et al. ([arXiv:2602.22064](https://arxiv.org/abs/2602.22064), Fig. 5) integrate the unscreened Coulomb dipole tail to $\infty$, at $\rho = 0.40\,\mathrm{g/cm^3}$ our $R_{\mathrm{WS}}$-truncated `w_2dw_coul = 1.9237 eV` is smaller than their Fig. 5(a) Coulomb curve ($\sim 4.5\,\mathrm{eV}$), while `w_de = 0.808 eV` and `w_dtot = 0.276 eV` sit close to their screened curves ($\sim 0.75, 0.25\,\mathrm{eV}$). Full 25-density table is in `data/results_t4.json`.

| $\rho$ ($\mathrm{g/cm^3}$) | $\Delta E$ (eV) | $w_{\mathrm{Coul}}$ (eV) | 2nd-DW AA/C (fine) | 2nd-DW AA/C (coarse) | Unitary/C (`full`) | Coh. interf. shift | Exch. shift | Static $\lambda_{De}$/C | Static $\lambda_D$/C | Dyn. RPA/C |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0001 | 4.8902 | 0.001063 | 1.13905 | 1.01341 | 0.86985 | -5.1081% | -4.57% | 0.99806 | 0.99242 | 0.86955 |
| 0.0003 | 4.9123 | 0.003199 | 0.98823 | 1.12673 | 0.95253 | -0.4290% | -4.89% | 0.99433 | 0.97834 | 0.95163 |
| 0.0010 | 4.9531 | 0.010742 | 1.12201 | 1.17320 | 1.01549 | -0.5546% | -4.81% | 0.98227 | 0.93555 | 1.01227 |
| 0.0030 | 5.0065 | 0.033953 | 1.06166 | 1.27875 | 0.96442 | -0.7336% | -4.99% | 0.93706 | 0.81707 | 0.95570 |
| 0.0050 | 5.0391 | 0.057044 | 1.00016 | 1.12346 | 0.94611 | -0.7790% | -5.00% | 0.90378 | 0.74344 | 0.93259 |
| 0.0100 | 5.0956 | 0.111344 | 1.06371 | 1.19241 | 0.95485 | -0.8942% | -4.99% | 0.85020 | 0.63965 | 0.92890 |
| 0.0120 | 5.1166 | 0.131938 | 1.17426 | 1.18009 | 1.03405 | -0.8963% | -4.81% | 0.83470 | 0.61224 | 0.99787 |
| 0.0160 | 5.1418 | 0.171350 | 1.11889 | 1.23196 | 1.02222 | -0.8755% | -4.97% | 0.80872 | 0.56875 | 0.97615 |
| 0.0450 | 5.2544 | 0.409191 | 0.93409 | 0.96971 | 0.87058 | -0.5361% | -5.66% | 0.70238 | 0.41554 | 0.77936 |
| **0.0520** | 5.3112 | 0.466375 | **1.60915** | 1.06136 | **0.96123** | -0.8118% | -5.78% | 0.68453 | 0.39290 | 0.84460 |
| **0.0600** | 5.3291 | 0.524183 | **1.86534** | 1.43050 | **1.05975** | -0.9465% | -5.65% | 0.66762 | 0.37239 | 0.91527 |
| **0.0750** | 5.3529 | 0.624976 | **1.56560** | **2.36531** | **1.11653** | -0.7906% | -5.69% | 0.64128 | 0.34170 | 0.90963 |
| 0.1000 | 5.3857 | 0.780470 | 1.25055 | 1.46070 | 1.05812 | -0.5435% | -6.22% | 0.60626 | 0.30321 | 0.79541 |
| 0.1500 | 5.4376 | 1.064232 | 1.14255 | 1.14719 | 0.99439 | -0.5308% | -6.73% | 0.55257 | 0.24971 | 0.66280 |
| 0.2500 | 5.5359 | 1.511918 | 0.92199 | 1.01301 | 0.83034 | -0.2297% | -7.64% | 0.48363 | 0.19008 | 0.45527 |
| 0.3500 | 5.6396 | 1.798268 | 0.76183 | 0.79191 | 0.70391 | +0.2819% | -8.70% | 0.43928 | 0.15676 | 0.33273 |
| 0.4000 | 5.6948 | 1.923743 | 0.68576 | 0.70646 | 0.64127 | +0.5237% | -9.30% | 0.42015 | 0.14368 | 0.28530 |

Key takeaways:
- **Resonance-resolution sensitivity in 2nd-DW Eq. (2):** Coarse vs fine energy grids shift `w_2dw_aa` by up to **`51.612%`** ($\rho = 0.052\,\mathrm{g/cm^3}$) and `-33.810%` ($\rho = 0.075\,\mathrm{g/cm^3}$, coarse `2.36531` vs fine `1.56560`).
- **Unitarization smooths the $n=3$ spike:** While consistent 2nd-DW spikes to `1.86534` at $0.060\,\mathrm{g/cm^3}$, the unitary $3\times 3$ $K$-matrix moves smoothly through `0.87058 -> 0.96123 -> 1.05975 -> 1.11653 -> 1.05812` and falls to `0.64127` at `0.40 g/cm^3`.
- **Coherent $S_\alpha S_\beta^*$ interference shift:** Ranges from **`-5.1081%`** ($\rho = 10^{-4}$) and `-0.43%` to `-0.95%` ($\rho = 3\times 10^{-4}\text{–}0.15$), flipping sign to `+0.2819%` ($0.35$) and `+0.5237%` ($0.40$)—leaving the $n=3$ smoothing intact while quantitatively accounting for the cross term omitted in `#11598` rev-2.
- **Occupation jump diagnostic (literal frozen-core $f_{n\ge 2}=0$ vs spectator-continuous $f_{\mathrm{FD}}$ for $n\ge 3$):** At $\rho = 0.035, 0.045, 0.055, 0.075\,\mathrm{g/cm^3}$, $\mu_{\mathrm{lit}} - \mu_{\mathrm{spec}} = +1.6163, +0.9817, +0.0488, -6.2\times 10^{-6}\,\mathrm{eV}$ and $E_{2p,\mathrm{lit}} - E_{2p,\mathrm{spec}} = -1.0038, -0.5238, -0.0556, -2.8\times 10^{-5}\,\mathrm{eV}$.
- **Convergence at $\rho = 0.016\,\mathrm{g/cm^3}$:** Coarse $(320, \ell_{\max}=6)$ / medium $(480, 8)$ / fine $(640, 10)$ yield `w_2dw_aa = 0.17707 / 0.19172 / 0.19829 eV` (med vs fine **`3.310%`**) and `w_u_full = 0.16290 / 0.17516 / 0.18068 eV` (med vs fine **`3.058%`**).
- **Entry-point crossover excitation cross sections ($\rho = 0.016\,\mathrm{g/cm^3}$, $E_{\mathrm{th}} = 5.1418\,\mathrm{eV}$, 60 points):** The $4f$ shape resonance peaks at $E = 6.518\,\mathrm{eV}$ (`peak_dos_aa = 805.28` at `1.3015 eV` above threshold), where 2nd-DW gives `39.3382 πa_0^2` while the unitary $K$-matrix separates true excitation (`24.1662 πa_0^2`) from resonant recapture (`6.5368 πa_0^2`).
- **Residual note:** 24 of 25 B III densities converge to `scf_resid <= 9.99e-6`; one point ($\rho = 0.009\,\mathrm{g/cm^3}$) stalls at `scf_resid = 6.884e-4` (still smooth against neighboring `0.008` and `0.010 g/cm^3` rows).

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

Adversarial verification: `scripts/tamper_tests.py` rejects **`34/34`** mutated formulas, corrupted JSONs, invalid C++ output path, and forbidden optimization flags (`-O`, `-OO`, `PYTHONOPTIMIZE=1/2` returning literal exit code `2`).
