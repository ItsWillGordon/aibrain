#!/bin/sh
# ops/gate/gate.sh: the gate runner. Run it before every commit; the exit code is the truth.
#
#   gate.sh fast    ruff, secrets scan (tree, and git history when there is one), critical-paths list,
#                   then the unit and sim tests
#   gate.sh full    fast, plus the safety modules under branch coverage (ops/gate/cov_safety.sh)
#
# Exit: 0 pass | 1 a check FAILED or is MISSING | 2 usage
# stdout is one PASS/FAIL/MISSING/INFO line per check with its seconds. The full output of every check
# goes to a log file whose path is the last line. A check whose script does not exist prints
# `MISSING <name>` and FAILS the gate: nothing is ever skipped silently.
#
# Interpreter: $AIBRAIN_PY if set, else .venv/bin/python (made by `uv sync`), else python3 on PATH.
# It needs the dev dependencies (pytest, ruff, coverage). Examples:
#   uv run ops/gate/gate.sh fast
#   AIBRAIN_PY=/path/to/python ops/gate/gate.sh full
# Other settings: AIBRAIN_GATE_LOG (log file, default: a new temp file), AIBRAIN_COV_MIN (see cov_safety.sh).
# No bytecode and no tool caches are written into the checkout.

here=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$here/../.." && pwd)
PYTHONDONTWRITEBYTECODE=1
export PYTHONDONTWRITEBYTECODE

usage() {
  echo "usage: gate.sh fast | full" >&2
  exit 2
}

mode=${1:-}
case $mode in
  fast|full) [ $# -eq 1 ] || usage ;;
  *) usage ;;
esac

if [ -n "${AIBRAIN_PY:-}" ]; then
  PY=$AIBRAIN_PY
elif [ -x "$REPO/.venv/bin/python" ]; then
  PY=$REPO/.venv/bin/python
else
  PY=python3
fi
if ! "$PY" -c 'import sys; sys.exit(0)' >/dev/null 2>&1; then
  echo "gate.sh: no usable Python at '$PY' (set AIBRAIN_PY)" >&2
  exit 2
fi

LOG=${AIBRAIN_GATE_LOG:-$(mktemp "${TMPDIR:-/tmp}/aibrain-gate.XXXXXX")}
: > "$LOG" || exit 2
cd "$REPO" || exit 2
fail=0

# run_check NAME SCRIPT-OR-EMPTY COMMAND...: one result line; a missing script fails the gate.
run_check() {
  name=$1
  script=$2
  shift 2
  if [ -n "$script" ] && [ ! -f "$script" ]; then
    echo "MISSING $name ($script)"
    echo "--- $name MISSING $script" >> "$LOG"
    fail=1
    return
  fi
  start=$(date +%s)
  echo "--- $name: $*" >> "$LOG"
  "$@" >> "$LOG" 2>&1
  rc=$?
  secs=$(( $(date +%s) - start ))
  echo "--- $name rc=$rc ${secs}s" >> "$LOG"
  if [ $rc -eq 0 ]; then
    echo "PASS $name (${secs}s)"
  else
    echo "FAIL $name rc=$rc (${secs}s)"
    fail=1
  fi
}

echo "INFO gate $mode, python: $("$PY" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"

run_check ruff "" "$PY" -m ruff check --no-cache src tests ops
run_check secrets_tree ops/gate/secrets_scan.py "$PY" ops/gate/secrets_scan.py --tree
if git -C "$REPO" rev-parse --verify -q HEAD >/dev/null 2>&1; then
  run_check secrets_history ops/gate/secrets_scan.py "$PY" ops/gate/secrets_scan.py --history
else
  echo "INFO secrets_history: no git history here, tree scan only"
fi
run_check critical_paths ops/gate/critical_paths_check.py "$PY" ops/gate/critical_paths_check.py --verify
# informational: which changed files are on the critical list (needs git; never fails the gate)
if git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
  changed=$(git -C "$REPO" status --porcelain 2>/dev/null | cut -c4- | "$PY" ops/gate/critical_paths_check.py 2>/dev/null)
  if [ -n "$changed" ]; then
    echo "INFO critical files changed (second review): $(echo "$changed" | tr '\n' ' ')"
  fi
fi
run_check tests "" "$PY" -m pytest -q -p no:cacheprovider tests/unit tests/sim
if [ "$mode" = full ]; then
  run_check cov_safety ops/gate/cov_safety.sh sh ops/gate/cov_safety.sh "$PY"
fi

if [ $fail -eq 0 ]; then
  echo "GATE PASS ($mode)"
else
  echo "GATE FAIL ($mode)"
fi
echo "log: $LOG"
exit $fail
