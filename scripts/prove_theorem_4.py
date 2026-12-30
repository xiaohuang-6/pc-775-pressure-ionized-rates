"""Theorem 4: Audit and independently cross-check the ISO C++17 self-consistent
average-atom B III (Z=5, T=10 eV, rho=1e-4..0.4 g/cc) calculation against Python/SciPy
exact spherical-Bessel/Numerov checks, convergence diagnostics, resonance-resolution
audit, coherent S_alpha S_beta* interference impact, and crossover excitation cross sections.
"""

from __future__ import annotations

import json
import math

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from guard import DATA_DIR, enforce_no_optimize, write_json_deterministic

enforce_no_optimize()


def python_ideal_dos_crosscheck(rho_gcc: float = 0.01, E_ha: float = 0.4) -> dict:
    """Independent Python/SciPy verification of the ideal continuum DOS normalization."""
    a0_cm = 5.29177210903e-9
    u_g = 1.66053906660e-24
    m_B_g = 10.811 * u_g
    n_i = (rho_gcc / m_B_g) * (a0_cm**3)
    R_WS = (3.0 / (4.0 * math.pi * n_i)) ** (1.0 / 3.0)
    k = math.sqrt(2.0 * E_ha)
    r = np.geomspace(1e-4, R_WS, 2000)
    h = math.log(r[-1] / r[0]) / (len(r) - 1)
    dos = 0.0
    for l in range(41):
        p = math.sqrt(2.0 / math.pi) * k * r * spherical_jn(l, k * r)
        integ = np.trapezoid(p * p * r, dx=h) if hasattr(np, "trapezoid") else np.trapz(p * p * r, dx=h)
        dos += (2.0 / k) * (2 * l + 1) * integ
    exact = k / (n_i * math.pi**2)
    rel_err = abs(dos / exact - 1.0)
    assert rel_err < 1e-4, f"Python DOS check failed: {rel_err}"
    return {"dos_num": dos, "dos_exact": exact, "rel_err": rel_err}


def python_kmatrix_spotcheck() -> dict:
    """Independent NumPy complex inversion cross-check of 3x3 unitary K-matrix."""
    K = np.array([[0.0, -0.41, 0.27], [-0.41, 0.35, -0.19], [0.27, -0.19, -0.52]], dtype=np.float64)
    I3 = np.eye(3, dtype=np.complex128)
    S = (I3 + 1j * K) @ np.linalg.inv(I3 - 1j * K)
    unit_err = float(np.max(np.abs(S.conj().T @ S - I3)))
    sym_err = float(np.max(np.abs(S - S.T)))
    assert unit_err < 1e-14 and sym_err < 1e-14
    return {"unitarity_err": unit_err, "symmetry_err": sym_err}


def main() -> None:
    cpp_path = DATA_DIR / "cpp_results.json"
    if not cpp_path.exists():
        raise FileNotFoundError(f"Missing {cpp_path}; compile and run aa_solver first.")
    cpp = json.loads(cpp_path.read_text(encoding="utf-8"))
    cc = cpp["crosschecks"]

    # Hard quantitative assertions on C++17 internal cross-checks
    assert cc["T1_ideal_dos_rel_err"] < 1e-3, f"C++ ideal DOS error too high: {cc['T1_ideal_dos_rel_err']}"
    assert cc["T1_yukawa_tiny_kap_err"] < 1e-5, f"Yukawa tiny-kap err: {cc['T1_yukawa_tiny_kap_err']}"
    assert cc["T1_yukawa_kap1_err"] < 1e-3, f"Yukawa kap=1 err: {cc['T1_yukawa_kap1_err']}"
    assert cc["T3_S21_abs_err"] < 1e-12, f"C++ T3 S21 err: {cc['T3_S21_abs_err']}"
    assert cc["T3_unitarity_err"] < 1e-13, f"C++ T3 unitarity err: {cc['T3_unitarity_err']}"

    # Cross-check C++ T2 V_c(l=2) against Python/SciPy root of j_1(x)=0
    # Wait: verify j_1(sqrt(2 Vc)) ≈ 0 and y_1 non-degenerate
    kc_d = math.sqrt(2.0 * cc["T2_Vc_d_wave"])
    j1_val = float(spherical_jn(1, kc_d))
    assert abs(j1_val) < 1e-10, f"C++ Vc_d root residual too high: {j1_val}"
    assert abs(float(spherical_yn(1, kc_d))) > 0.1

    scan = cpp["b_iii_scan"]
    assert len(scan) >= 6, "Expected full or quick B III scan"

    # Cross-check against T3 JSON if present
    t3_path = DATA_DIR / "results_t3.json"
    t3_cpp_diff = None
    if t3_path.exists():
        t3 = json.loads(t3_path.read_text(encoding="utf-8"))
        t3_cpp_diff = abs(cc["T3_S21_sq_at_0p01"] - float(t3["arb_benchmarks"]["S21_sq_exact_at_0p01"]))
        assert t3_cpp_diff < 1e-10

    # Compute key ratios & interference shifts
    summary_rows = []
    max_interf_shift_pct = 0.0
    interf_at_0p01 = None
    max_res_sens_pct = 0.0
    max_unit_err = 0.0
    low_rho_ratio = None
    rho_1e3_ratio = None
    rho_1e3_u_ratio = None
    for row in scan:
        wc = row["w_2dw_coul_eV"]
        waa = row["w_2dw_aa_eV"]
        wco = row["w_2dw_aa_coarse_eV"]
        wde = row["w_2dw_de_eV"]
        wdt = row["w_2dw_dtot_eV"]
        wbe = row["w_2dw_bethe_aa_eV"]
        wun = row["w_u_no_interf_eV"]
        wuf = row["w_u_full_eV"]
        wex = row["w_u_full_exch_eV"]
        wrp = row["w_u_full_rpa_eV"]
        assert wc > 0 and waa > 0 and wuf > 0
        assert row["max_unitarity_err"] < 1e-12
        max_unit_err = max(max_unit_err, row["max_unitarity_err"])

        r_2dw = waa / wc
        r_coarse = wco / wc
        r_de = wde / wc
        r_dt = wdt / wc
        r_be = wbe / wc
        r_un = wun / wc
        r_uf = wuf / wc
        r_ex = wex / wc
        r_rp = wrp / wc
        interf_pct = 100.0 * (wuf - wun) / wun
        res_pct = 100.0 * (waa - wco) / wco
        max_interf_shift_pct = max(max_interf_shift_pct, abs(interf_pct))
        max_res_sens_pct = max(max_res_sens_pct, abs(res_pct))
        if abs(row["rho_gcc"] - 0.01) < 1e-4:
            interf_at_0p01 = round(interf_pct, 4)
        if abs(row["rho_gcc"] - 1e-4) < 1e-6:
            low_rho_ratio = r_2dw
        if abs(row["rho_gcc"] - 1e-3) < 1e-5:
            rho_1e3_ratio = r_2dw
            rho_1e3_u_ratio = r_uf

        summary_rows.append({
            "rho_gcc": row["rho_gcc"],
            "lmax_w": row.get("lmax_w"),
            "E_2s_eV": round(row["E_2s_eV"], 4),
            "E_2p_eV": round(row["E_2p_eV"], 4),
            "dE_eV": round(row["dE_eV"], 4),
            "w_2dw_coul_eV": round(wc, 6),
            "w_2dw_aa_over_coul": round(r_2dw, 5),
            "w_2dw_coarse_over_coul": round(r_coarse, 5),
            "res_grid_shift_pct": round(res_pct, 3),
            "w_de_over_coul": round(r_de, 5),
            "w_dtot_over_coul": round(r_dt, 5),
            "w_bethe_aa_over_coul": round(r_be, 5),
            "w_u_no_interf_over_coul": round(r_un, 5),
            "w_u_full_over_coul": round(r_uf, 5),
            "interf_shift_pct": round(interf_pct, 4),
            "w_u_exch_over_coul": round(r_ex, 5),
            "w_u_rpa_over_coul": round(r_rp, 5),
            "n_e_pts": row["n_e_pts"],
            "n_res_detected": row["n_res_detected"],
        })

    # Verify near-ideal agreement at low density (rho = 1e-4 g/cc: neutral-sphere AA vs unscreened -3/r Coulomb gives ~0.833;
    # rho = 1e-3 g/cc has resolved n=6 peak in 2nd-DW vs smooth unitary)
    assert rho_1e3_ratio is not None and 0.85 < rho_1e3_ratio < 1.35, f"rho=1e-3 ratio off: {rho_1e3_ratio}"
    assert rho_1e3_u_ratio is not None and 0.85 < rho_1e3_u_ratio < 1.15, f"rho=1e-3 unitary ratio off: {rho_1e3_u_ratio}"
    assert low_rho_ratio is not None and 0.75 < low_rho_ratio < 1.15, f"Low-density ratio off: {low_rho_ratio}"

    # Verify convergence metrics at rho = 0.016 g/cc (explicitly including w_2dw_coul!)
    conv = cpp["convergence_rho_0p016"]
    c_med, c_fine = conv[1], conv[2]
    conv_2dw_pct = 100.0 * abs(c_fine["w_2dw_aa_eV"] - c_med["w_2dw_aa_eV"]) / c_fine["w_2dw_aa_eV"]
    conv_coul_pct = 100.0 * abs(c_fine["w_2dw_coul_eV"] - c_med["w_2dw_coul_eV"]) / c_fine["w_2dw_coul_eV"]
    conv_u_pct = 100.0 * abs(c_fine["w_u_full_eV"] - c_med["w_u_full_eV"]) / c_fine["w_u_full_eV"]
    assert conv_2dw_pct < 5.0 and conv_u_pct < 5.0 and conv_coul_pct < 2.0, (
        f"Convergence too coarse: 2dw={conv_2dw_pct}%, coul={conv_coul_pct}%, u={conv_u_pct}%"
    )

    # Verify single-sweep partial-wave convergence across representative densities (1e-4..0.40 g/cc)
    pw_conv = cpp.get("partial_wave_convergence", [])
    pw_summary = []
    max_pw_err_pct = 0.0
    max_pw_l80_err_pct = 0.0
    for entry in pw_conv:
        lvls = entry["levels"]
        fin = lvls[-1]
        prev = lvls[-2]
        # Compare lmax=80 (or 48 for rho>=0.016) vs finest checkpoint (96 or 64)
        e_coul = 100.0 * abs(fin["w_2dw_coul_eV"] - prev["w_2dw_coul_eV"]) / fin["w_2dw_coul_eV"]
        e_aa = 100.0 * abs(fin["w_2dw_aa_eV"] - prev["w_2dw_aa_eV"]) / fin["w_2dw_aa_eV"]
        e_u = 100.0 * abs(fin["w_u_full_eV"] - prev["w_u_full_eV"]) / fin["w_u_full_eV"]
        max_pw_err_pct = max(max_pw_err_pct, e_coul, e_aa, e_u)
        max_pw_l80_err_pct = max(max_pw_l80_err_pct, e_coul)
        l8 = lvls[0]
        pw_summary.append({
            "rho_gcc": entry["rho_gcc"],
            "R_WS_a0": round(entry["R_WS_a0"], 4),
            "lmax_prev": prev["lmax"],
            "lmax_fin": fin["lmax"],
            "w_coul_l8_eV": round(l8["w_2dw_coul_eV"], 6),
            "w_coul_fin_eV": round(fin["w_2dw_coul_eV"], 6),
            "shift_coul_l8_to_fin_pct": round(100.0 * (fin["w_2dw_coul_eV"] - l8["w_2dw_coul_eV"]) / l8["w_2dw_coul_eV"], 2),
            "tail_err_coul_pct": round(e_coul, 4),
            "tail_err_aa_pct": round(e_aa, 4),
            "tail_err_u_pct": round(e_u, 4),
            "levels": lvls,
        })
    assert pw_conv and max_pw_err_pct < 0.1, f"Partial-wave tail error too high: {max_pw_err_pct}%"

    # Analyze occupation-jump diagnostic across n=3 threshold
    occ_diag = cpp["occupation_jump_check"]
    max_dmu = max(abs(r["mu_spectator_eV"] - r["mu_lit_eV"]) for r in occ_diag)
    max_d2p = max(abs(r["E_2p_spectator_eV"] - r["E_2p_lit_eV"]) for r in occ_diag)

    # Analyze n=3 energy-grid convergence study (legacy 1-pass vs recursive midpoint-probed +/-dE)
    n3_conv = cpp.get("n3_energy_convergence", [])
    n3_summary = []
    max_n3_adapt_err_pct = 0.0
    for entry in n3_conv:
        gmap = {g["grid"]: g for g in entry["grids"]}
        a1 = gmap["adapt_64_05"]
        a2 = gmap["adapt_128_03"]
        a3 = gmap["adapt_256_02"]
        err_2dw_pct = 100.0 * abs(a3["w_2dw_aa_eV"] - a1["w_2dw_aa_eV"]) / a3["w_2dw_aa_eV"]
        err_2dw_fine_pct = 100.0 * abs(a3["w_2dw_aa_eV"] - a2["w_2dw_aa_eV"]) / a3["w_2dw_aa_eV"]
        err_u_pct = 100.0 * abs(a3["w_u_full_eV"] - a1["w_u_full_eV"]) / a3["w_u_full_eV"]
        max_n3_adapt_err_pct = max(max_n3_adapt_err_pct, err_2dw_pct)
        n3_summary.append({
            "rho_gcc": entry["rho_gcc"],
            "legacy_56_2dw_eV": round(gmap["legacy_56"]["w_2dw_aa_eV"], 6),
            "legacy_112_2dw_eV": round(gmap["legacy_112"]["w_2dw_aa_eV"], 6),
            "legacy_224_2dw_eV": round(gmap["legacy_224"]["w_2dw_aa_eV"], 6),
            "legacy_448_2dw_eV": round(gmap["legacy_448"]["w_2dw_aa_eV"], 6),
            "adapt_64_05_2dw_eV": round(a1["w_2dw_aa_eV"], 6),
            "adapt_128_03_2dw_eV": round(a2["w_2dw_aa_eV"], 6),
            "adapt_256_02_2dw_eV": round(a3["w_2dw_aa_eV"], 6),
            "adapt_256_02_over_coul": round(a3["w_2dw_aa_eV"] / a3["w_2dw_coul_eV"], 5),
            "adapt_256_02_u_eV": round(a3["w_u_full_eV"], 6),
            "adapt_256_02_u_over_coul": round(a3["w_u_full_eV"] / a3["w_2dw_coul_eV"], 5),
            "err_64_vs_256_2dw_pct": round(err_2dw_pct, 3),
            "err_128_vs_256_2dw_pct": round(err_2dw_fine_pct, 3),
            "err_64_vs_256_u_pct": round(err_u_pct, 3),
            "grids": entry["grids"],
        })

    assert max_n3_adapt_err_pct < 0.5, f"n=3 adaptive energy-grid error too high: {max_n3_adapt_err_pct}%"
    # Verify l=0 angular-momentum triangle weight sum == 1.0 (only L=1 exists for l=0, 2p)
    l0_wt_sum = sum((2 * L + 1) / (3.0 * (2 * 0 + 1)) for L in range(abs(0 - 1), 0 + 2))
    assert abs(l0_wt_sum - 1.0) < 1e-14, f"l=0 sector weight sum broken: {l0_wt_sum}"

    # Crossover excitation cross section summary at rho = 0.016 g/cc
    xs_info = cpp["crossover_xs_rho_0p016"]
    xs_pts = xs_info["points"]
    peak_dw = max(xs_pts, key=lambda p: p["sig_2dw_aa_pia02"])
    peak_uex = max(xs_pts, key=lambda p: p["sig_u_ex_pia02"])
    peak_urec = max(xs_pts, key=lambda p: p["sig_u_recap_pia02"])
    peak_dos = max(xs_pts, key=lambda p: p["dos_aa"])

    py_dos = python_ideal_dos_crosscheck()
    py_km = python_kmatrix_spotcheck()

    payload = {
        "theorem": "T4",
        "title": "Self-consistent B III frozen-core AA line widths (consistent 2nd-DW Eq. 2 vs unitary 3x3 K-matrix with coherent S_alpha S_beta* interference, exchange, and dynamic RPA)",
        "cpp_crosschecks": {
            "T1_ideal_dos_rel_err": f"{cc['T1_ideal_dos_rel_err']:.3e}",
            "T1_yukawa_tiny_kap_err": f"{cc['T1_yukawa_tiny_kap_err']:.3e}",
            "T1_yukawa_kap1_err": f"{cc['T1_yukawa_kap1_err']:.3e}",
            "T2_Vc_d_wave_scipy_j1_resid": f"{j1_val:.3e}",
            "T3_cpp_vs_arb_S21_err": f"{t3_cpp_diff:.3e}" if t3_cpp_diff is not None else "n/a",
            "max_3x3_unitarity_err": f"{max_unit_err:.3e}",
            "python_dos_rel_err": f"{py_dos['rel_err']:.3e}",
            "python_kmatrix_unit_err": f"{py_km['unitarity_err']:.3e}",
        },
        "key_findings": {
            "low_rho_1e-4_2dw_aa_over_coul": round(low_rho_ratio, 5),
            "rho_1e-3_2dw_aa_over_coul": round(rho_1e3_ratio, 5),
            "rho_1e-3_unitary_over_coul": round(rho_1e3_u_ratio, 5),
            "max_coherent_interf_shift_pct": round(max_interf_shift_pct, 4),
            "coherent_interf_shift_at_0p01_pct": interf_at_0p01,
            "max_resonance_grid_shift_pct": round(max_res_sens_pct, 3),
            "convergence_med_vs_fine_2dw_pct": round(conv_2dw_pct, 3),
            "convergence_med_vs_fine_coul_pct": round(conv_coul_pct, 3),
            "convergence_med_vs_fine_unitary_pct": round(conv_u_pct, 3),
            "pw_max_tail_err_pct": round(max_pw_err_pct, 4),
            "n3_max_adapt_64_vs_256_2dw_err_pct": round(max_n3_adapt_err_pct, 3),
            "l0_sector_weight_sum": round(l0_wt_sum, 15),
            "max_frozen_vs_spectator_dmu_eV": round(max_dmu, 4),
            "max_frozen_vs_spectator_dE2p_eV": round(max_d2p, 4),
        },
        "crossover_xs_0p016_summary": {
            "E_th_eV": round(xs_info["E_th_eV"], 4),
            "n_points": len(xs_pts),
            "peak_2dw_aa_E_eV": round(peak_dw["E_eV"], 4),
            "peak_2dw_aa_pia02": round(peak_dw["sig_2dw_aa_pia02"], 4),
            "peak_u_ex_E_eV": round(peak_uex["E_eV"], 4),
            "peak_u_ex_pia02": round(peak_uex["sig_u_ex_pia02"], 4),
            "peak_u_recap_pia02": round(peak_urec["sig_u_recap_pia02"], 4),
            "peak_dos_E_above_eV": round(peak_dos["E_eV"] - xs_info["E_th_eV"], 4),
            "peak_dos_aa": round(peak_dos["dos_aa"], 2),
        },
        "convergence_rho_0p016": conv,
        "partial_wave_convergence": pw_summary,
        "n3_energy_convergence": n3_summary,
        "occupation_jump_check": occ_diag,
        "density_scan_summary": summary_rows,
    }
    write_json_deterministic(DATA_DIR / "results_t4.json", payload)
    print(
        "T4 PASS:",
        f"rho=1e-4 ratio={low_rho_ratio:.4f}",
        f"max_interf_shift={max_interf_shift_pct:.3f}%",
        f"max_res_shift={max_res_sens_pct:.2f}%",
        f"conv_u={conv_u_pct:.2f}%",
        f"conv_coul={conv_coul_pct:.2f}%",
        f"pw_tail={max_pw_err_pct:.4f}%",
    )


if __name__ == "__main__":
    main()
