#!/bin/sh
set -eu
cd "$(dirname "$0")"
# Point S2_PYTHON to the existing scientific environment if python3 is not that environment.
S2_PYTHON=${S2_PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$S2_PYTHON" theory.py
"$S2_PYTHON" compare_banks.py
"$S2_PYTHON" supplement.py
"$S2_PYTHON" choice_strata.py
"$S2_PYTHON" figures.py
"$S2_PYTHON" report.py
"$S2_PYTHON" verify.py
"$S2_PYTHON" -m unittest discover -s . -p 'test_*.py'
