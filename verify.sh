#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export FLINT_NUM_THREADS=1

echo "=== [1/7] Refuse -O and PYTHONOPTIMIZE=1 (literal exit 2) ==="
set +e
python3 -O scripts/prove_theorem_1.py >/dev/null 2>&1
rc1=$?
PYTHONOPTIMIZE=1 python3 scripts/prove_theorem_1.py >/dev/null 2>&1
rc2=$?
set -e
test "$rc1" -eq 2 || { echo "FAIL: -O returned $rc1 instead of 2"; exit 1; }
test "$rc2" -eq 2 || { echo "FAIL: PYTHONOPTIMIZE=1 returned $rc2 instead of 2"; exit 1; }
echo "OK: -O exit=$rc1, PYTHONOPTIMIZE=1 exit=$rc2"

echo "=== [2/7] Compile ISO C++17 aa_solver (-Wall -Wextra -Werror) ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror scripts/aa_solver.cpp -o scripts/aa_solver

echo "=== [3/7] Run C++17 self-consistent AA & Baranger solver ==="
./scripts/aa_solver data/cpp_results.json

echo "=== [4/7] Run SymPy + 80-dps python-flint Arb theorem proofs (T1-T5) ==="
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/prove_theorem_3.py
python3 -B scripts/prove_theorem_4.py
python3 -B scripts/prove_theorem_5.py

echo "=== [5/7] Dynamic primary-source literature audit ==="
python3 -B scripts/audit_literature.py

echo "=== [6/7] Run 32+ adversarial tamper tests ==="
python3 -B scripts/tamper_tests.py

echo "=== [7/7] Hygiene gates (PYC_COUNT=0, LEAK_HITS=0, manifest) ==="
PYC_COUNT=$(find . -path ./.git -prune -o \( -name '*.pyc' -o -name '*.pyo' -o -name '__pycache__' \) -print | wc -l)
PAT_LEAK="/psc""ratch|/glo""bal/homes|/glo""bal/u1|xhu""ang6|INC02""68777"
LEAK_HITS=$(grep -rnE "$PAT_LEAK" --exclude-dir=.git --exclude='aa_solver' . | wc -l || true)
PDF_HITS=$(find . -path ./.git -prune -o \( -name '*.pdf' -o -name '*.tex' \) -print | wc -l)
echo "PYC_COUNT=$PYC_COUNT LEAK_HITS=$LEAK_HITS PDF_HITS=$PDF_HITS"
test "$PYC_COUNT" -eq 0
test "$LEAK_HITS" -eq 0
test "$PDF_HITS" -eq 0

python3 -B scripts/build_manifest.py
echo "ALL VERIFICATION GATES PASSED."
