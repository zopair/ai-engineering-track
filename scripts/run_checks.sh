#!/usr/bin/env bash
# Run everything that can run offline and report the exit codes honestly.
set -u
cd "$(dirname "$0")/.."

echo "== python =="
python3 -V
echo
echo "== unit tests =="
python3 -m pytest -q
pytest_status=$?
echo
echo "== evals =="
python3 -m aitrack.evals
eval_status=$?
echo
echo "== cli demo =="
python3 -m aitrack.cli demo
demo_status=$?
echo
echo "pytest exit=$pytest_status  evals exit=$eval_status  demo exit=$demo_status"
if [ "$pytest_status" -ne 0 ] || [ "$eval_status" -ne 0 ] || [ "$demo_status" -ne 0 ]; then
  exit 1
fi
