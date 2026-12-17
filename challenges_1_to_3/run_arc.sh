#!/usr/bin/env bash
# Run inside a CPU allocation. No package installs and no live instrument calls.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
unset AFM_TWIN_KEY SMARTAFM_API_KEY
if [[ -n "${AFM_PYTHON:-}" ]]; then py="$AFM_PYTHON"
elif [[ -x "$HOME/envs/afm31/bin/python" ]]; then py="$HOME/envs/afm31/bin/python"
elif [[ -x "$HOME/envs/afm31_tinker/bin/python" ]]; then py="$HOME/envs/afm31_tinker/bin/python"
else py=python3
fi
if [[ "${1:-}" == status ]]; then exec "$py" -u status.py "${2:-main}"; fi
exec "$py" -u arc.py "$@"
