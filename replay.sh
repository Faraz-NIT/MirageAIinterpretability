#!/usr/bin/env bash
# Offline only. No command in this wrapper launches a job or downloads a model.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
PY="${PYTHON:-python}"
"$PY" -c 'if not __debug__: raise SystemExit("Run Python without -O or PYTHONOPTIMIZE")'

checks() {
    sha256sum -c FROZEN.sha256
    "$PY" kaggle/check_jobs.py --with-world
    "$PY" verify_revision.py
    "$PY" verify_contrast.py
    "$PY" verify_estimates.py
    "$PY" verify_transfer.py
    "$PY" check_cpu.py --strict
    "$PY" verify_glyph.py "$@"
}

tests() {
    "$PY" check_theory.py
    "$PY" test_score_revision.py
    "$PY" test_contrast.py
    "$PY" test_transfer.py
    "$PY" test_verify_transfer.py
    "$PY" test_summarize.py
    "$PY" test_verify_revision.py
}

figures() {
    "$PY" summarize.py --results results --out analysis
    "$PY" portability.py
    "$PY" transfer_summary.py
    "$PY" revision_plots.py --results results --out paper/figures
    "$PY" cell_tables.py
}

case "${1:-check}" in
    check) checks ;;
    test) tests ;;
    full) tests; checks --full ;;
    glyph) "$PY" newglyph.py --results results --out results/newglyph ;;
    figures) figures ;;
    paper) figures; bash paper/build.sh ;;
    *) echo 'Usage: bash replay.sh [check|test|full|glyph|figures|paper]' >&2; exit 2 ;;
esac
