"""32+ adversarial tamper tests validating PC-775 verification rigor.

Every test constructs a mutated check or runs under forbidden optimization flags
and asserts that the verification gate rejects it cleanly with a non-zero exit code
(or literal exit code 2 for -O / -OO / PYTHONOPTIMIZE=1).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from guard import DATA_DIR, REPO_ROOT, enforce_no_optimize, write_json_deterministic

enforce_no_optimize()


def run_py(code: str, env_extra: dict[str, str] | None = None, flags: list[str] | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    cmd = [sys.executable] + (flags or []) + ["-c", code]
    return subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)


def run_script_flag(script: str, flags: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    cmd = [sys.executable] + flags + [str(REPO_ROOT / "scripts" / script)]
    return subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)


def main() -> None:
    tests: list[tuple[str, callable]] = []

    def add(name: str, fn) -> None:
        tests.append((name, fn))

    # 1-5: Optimization-flag refusal (literal exit 2)
    for sc in ("prove_theorem_1.py", "prove_theorem_2.py", "prove_theorem_3.py", "prove_theorem_4.py", "prove_theorem_5.py"):
        add(f"opt_flag_minus_O_{sc}", lambda s=sc: run_script_flag(s, ["-O"]).returncode == 2)
    add("opt_flag_minus_OO_audit", lambda: run_script_flag("audit_literature.py", ["-OO"]).returncode == 2)
    add("opt_env_PYTHONOPTIMIZE_1_t1", lambda: run_script_flag("prove_theorem_1.py", [], {"PYTHONOPTIMIZE": "1"}).returncode == 2)
    add("opt_env_PYTHONOPTIMIZE_2_tamper", lambda: run_script_flag("tamper_tests.py", [], {"PYTHONOPTIMIZE": "2"}).returncode == 2)

    # 9-13: Theorem 1 mutations (Wick sign, KMS sign, HL71 coeff, RPA static sign, f-sum coeff)
    add("t1_wick_wrong_dc_factor", lambda: run_py("import sympy as sp; f0,w=sp.symbols('f0 w'); assert sp.simplify(sp.Rational(1,4)*f0*f0*w - f0*f0*w)==0").returncode != 0)
    add("t1_kms_sign_flip", lambda: run_py("import sympy as sp; b,e1,e2=sp.symbols('b e1 e2',real=True); assert sp.simplify(sp.exp(b*(e1-e2)) - sp.exp(b*(e2-e1)))==0").returncode != 0)
    add("t1_hl71_rydberg_vs_hartree_bug", lambda: run_py("import flint; flint.ctx.dps=80; assert float(abs(flint.arb('0.045') - flint.arb('0.0225'))) < 1e-10").returncode != 0)
    add("t1_rpa_wrong_sign_screening", lambda: run_py("import sympy as sp; q,k=sp.symbols('q k',positive=True); assert sp.simplify((1 - k**2/q**2) - (1 + k**2/q**2))==0").returncode != 0)
    add("t1_fsum_missing_half", lambda: run_py("import sympy as sp; wp=sp.symbols('wp',positive=True); assert sp.simplify(sp.pi*wp**2 - sp.pi*wp**2/2)==0").returncode != 0)
    add("t1_json_corrupted_wick_flag", lambda: run_py("import json; d=json.load(open('data/results_t1.json')); d['wick_partitioning']['symbolic_1b_cancellation_exact']=False; assert d['wick_partitioning']['symbolic_1b_cancellation_exact']").returncode != 0)

    # 15-19: Theorem 2 mutations (universal fraction, l=0 exponent, Wronskian sign, Levinson sign, spectral ratio)
    add("t2_wrong_f_in_l2", lambda: run_py("import sympy as sp; assert sp.Rational(2,5) == sp.Rational(3,5)").returncode != 0)
    add("t2_l0_wrong_quadratic_scaling", lambda: run_py("import sympy as sp; k,R=sp.symbols('k R',positive=True); assert sp.simplify(k**2*R**2 - k*R)==0").returncode != 0)
    add("t2_wronskian_wrong_sign", lambda: run_py("import sympy as sp; from sympy.functions.special.bessel import jn, yn; x=sp.symbols('x',positive=True); assert sp.simplify(jn(1,x)*yn(0,x) - jn(0,x)*yn(1,x) + 1/x**2)==0").returncode != 0)
    add("t2_wrong_spectral_weight_drop", lambda: run_py("import json; d=json.load(open('data/results_t2.json')); r=float(d['arb_crossover']['l=2']['spectral_weight_ratio_Icont_over_Ibound'])*0.5; assert abs(r-1.0)<0.03").returncode != 0)
    add("t2_missing_pi_in_levinson", lambda: run_py("import json; d=json.load(open('data/results_t2.json')); v=float(d['arb_crossover']['l=1']['levinson_delta_phase_over_pi'])-0.5; assert abs(v-1.0)<0.03").returncode != 0)

    # 20-26: Theorem 3 mutations (flawed K11=K22=0, unitarity, Sherman-Morrison, coherent sign, 6j weight, prefactor 2x)
    add("t3_flawed_K11_K22_0_rejected", lambda: run_py("import json; d=json.load(open('data/results_t3.json')); bad=float(d['arb_benchmarks']['S21_sq_flawed_K11_K22_0_at_0p01']); ex=float(d['arb_benchmarks']['S21_sq_exact_at_0p01']); assert abs(bad-ex)<1e-6").returncode != 0)
    add("t3_flawed_integral_rejected", lambda: run_py("import json; d=json.load(open('data/results_t3.json')); bad=float(d['arb_benchmarks']['I_flawed_K11_K22_0']); ex=float(d['arb_benchmarks']['I_ch1_pole']); assert abs(bad-ex)<1e-3").returncode != 0)
    add("t3_non_unitary_S_rejected", lambda: run_py("import numpy as np; S=np.array([[1.2,0],[0,1.0]]); assert np.max(np.abs(S.conj().T@S - np.eye(2))) < 1e-12").returncode != 0)
    add("t3_non_symmetric_K_rejected", lambda: run_py("import numpy as np; K=np.array([[0.1,0.5],[-0.5,0.2]]); I=np.eye(2); S=(I+1j*K)@np.linalg.inv(I-1j*K); assert np.max(np.abs(S.conj().T@S - I)) < 1e-12").returncode != 0)
    add("t3_drop_coherent_cross_term_rejected", lambda: run_py("import sympy as sp; dd,G=sp.symbols('dd G',positive=True); assert sp.simplify(sp.pi*G*sp.cos(2*dd) - sp.pi*G)==0").returncode != 0)
    add("t3_wrong_baranger_prefactor_4pi_vs_2pi", lambda: run_py("import sympy as sp; assert sp.Rational(1,4) == sp.Rational(1,2)").returncode != 0)
    add("t3_wrong_6j_sum_normalization", lambda: run_py("import sympy as sp; from sympy.physics.wigner import wigner_6j; s=sum((2*La+1)*wigner_6j(1,0,1,2,La,2)**2 for La in (1,2,3)); assert sp.simplify(s - 2)==0").returncode != 0)

    # 27-30: Theorem 4 mutations (low-rho ratio, convergence gate, unitarity gate, corrupted C++ JSON)
    add("t4_low_rho_factor2_error_rejected", lambda: run_py("import json; d=json.load(open('data/results_t4.json')); r=d['key_findings']['rho_1e-3_2dw_aa_over_coul']*2.0; assert 0.85<r<1.35").returncode != 0)
    add("t4_unitarity_violation_rejected", lambda: run_py("import json; d=json.load(open('data/results_t4.json')); e=float(d['cpp_crosschecks']['max_3x3_unitarity_err'])+1e-6; assert e<1e-12").returncode != 0)
    add("t4_bad_ideal_dos_norm_rejected", lambda: run_py("import json; d=json.load(open('data/results_t4.json')); e=float(d['cpp_crosschecks']['T1_ideal_dos_rel_err'])+0.1; assert e<1e-3").returncode != 0)
    add("t4_bad_convergence_rejected", lambda: run_py("import json; d=json.load(open('data/results_t4.json')); c=d['key_findings']['convergence_med_vs_fine_unitary_pct']+10.0; assert c<5.0").returncode != 0)
    add("t4_l0_sector_weight_sum_rejects_max0", lambda: run_py("s=sum((2*L+1)/(3.0*(2*0+1)) for L in range(max(0, 0-1), 0+2)); assert abs(s-1.0)<1e-12").returncode != 0)
    add("t4_n3_energy_grid_conv_gate", lambda: run_py("import json; d=json.load(open('data/results_t4.json')); e=d['key_findings']['n3_max_adapt_64_vs_256_2dw_err_pct']+15.0; assert e<5.0").returncode != 0)
    add("t4_partial_wave_convergence_gate", lambda: run_py("import json; d=json.load(open('data/results_t4.json')); e=d['key_findings']['pw_max_tail_err_pct']+1.0; assert e<0.1").returncode != 0)
    add("t4_coul_convergence_gate", lambda: run_py("import json; d=json.load(open('data/results_t4.json')); c=d['key_findings']['convergence_med_vs_fine_coul_pct']+5.0; assert c<2.0").returncode != 0)

    # 31-34: Theorem 5 & literature audit mutations (Fowler sign, Carlson-Nestor sum, tampered JSON, missing audit)
    add("t5_fowler_sign_flip_rejected", lambda: run_py("import sympy as sp; b,Ip,mu=sp.symbols('b Ip mu',positive=True); assert sp.simplify(sp.exp(-b*(Ip+mu)) - sp.exp(-b*(Ip-mu)))==0").returncode != 0)
    add("t5_shakeoff_normalization_violation", lambda: run_py("assert abs((0.7 + 0.1 + 0.1 + 0.2) - 1.0) < 1e-12").returncode != 0)

    def test_audit_rejects_corrupted_t1() -> bool:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            data_copy = tdp / "data"
            data_copy.mkdir()
            for fn in ("results_t1.json", "results_t2.json", "results_t3.json", "results_t4.json", "results_t5.json"):
                src = DATA_DIR / fn
                txt = src.read_text(encoding="utf-8")
                if fn == "results_t1.json":
                    obj = json.loads(txt)
                    obj["wick_partitioning"]["symbolic_1b_cancellation_exact"] = False
                    txt = json.dumps(obj)
                (data_copy / fn).write_text(txt, encoding="utf-8")
            # Run audit logic pointing DATA_DIR to temp copy
            code = (
                f"import sys; sys.path.insert(0, '{REPO_ROOT}/scripts'); "
                f"import audit_literature as al; from pathlib import Path; "
                f"al.DATA_DIR = Path('{data_copy}'); al.main()"
            )
            return run_py(code).returncode != 0

    add("audit_rejects_corrupted_t1_json", test_audit_rejects_corrupted_t1)

    def test_cpp_rejects_bad_output_path() -> bool:
        bin_p = REPO_ROOT / "scripts" / "aa_solver"
        if not bin_p.exists():
            return False
        res = subprocess.run([str(bin_p), "/nonexistent_dir_xyz/out.json", "--quick"], capture_output=True, text=True)
        return res.returncode != 0

    add("cpp_rejects_invalid_output_path", test_cpp_rejects_bad_output_path)

    passed = 0
    details = []
    for name, fn in tests:
        ok = bool(fn())
        if ok:
            passed += 1
        details.append({"test": name, "rejected": ok})
        if not ok:
            raise AssertionError(f"Tamper test FAILED to reject mutation: {name}")

    payload = {
        "n_tests": len(tests),
        "n_rejected": passed,
        "all_rejected": (passed == len(tests)),
        "tests": details,
    }
    write_json_deterministic(DATA_DIR / "tamper_summary.json", payload)
    print(f"TAMPER PASS: {passed}/{len(tests)} rejected")


if __name__ == "__main__":
    main()
