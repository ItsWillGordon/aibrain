#!/bin/sh
# ops/gate/cov_safety.sh [PYTHON]: the unit, safety and sim tests under branch coverage of the
# safety modules; fails below AIBRAIN_COV_MIN percent (default 90, the total measured when this was published).
# The module list is ops/gate/CRITICAL_PATHS.txt, so the two cannot drift apart.
# The coverage data file lives in a temp directory, never in the checkout.
set -u
here=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$here/../.." && pwd)
PY=${1:-${AIBRAIN_PY:-python3}}
MIN=${AIBRAIN_COV_MIN:-90}
cd "$REPO" || exit 2
MODS=$(sed -e 's/#.*//' -e 's/[[:space:]]*$//' -e '/^$/d' "$here/CRITICAL_PATHS.txt" | tr '\n' ',' | sed 's/,$//')
[ -n "$MODS" ] || { echo "cov_safety: no modules listed" >&2; exit 2; }
TMPD=$(mktemp -d "${TMPDIR:-/tmp}/aibrain-cov.XXXXXX") || exit 2
trap 'rm -rf "$TMPD"' EXIT
COVERAGE_FILE="$TMPD/.coverage.safety"
PYTHONDONTWRITEBYTECODE=1
export COVERAGE_FILE PYTHONDONTWRITEBYTECODE
"$PY" -m coverage run --branch --include="$MODS" -m pytest -q -p no:randomly -p no:cacheprovider \
  tests/unit tests/sim || exit 1
"$PY" -m coverage report -m --fail-under="$MIN"
