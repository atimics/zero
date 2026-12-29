#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
${CC:-cc} -std=c11 -O2 bench.c -lm -o "$tmp/bench"
"$tmp/bench" --check
"$tmp/bench" ../../corpus/blake.txt 50 42 > "$tmp/results"
cat "$tmp/results"
grep -q 'selected test_bpb=' "$tmp/results"
"$tmp/bench" ../../corpus/blake.txt 50 42 3 > "$tmp/fixed"
test "$(awk '/^id=3 / {print $6}' "$tmp/results")" = "$(awk '/^id=3 / {print $6}' "$tmp/fixed")"
if "$tmp/bench" bench.c 1 42 9; then exit 1; fi
if "$tmp/bench" check.sh 1 42; then exit 1; fi

"$tmp/bench" ../../corpus/blake.txt 50 42 0 > "$tmp/control"
"$tmp/bench" --fit ../../corpus/blake.txt 50 42 1 0 2 0 > "$tmp/founder"
grep -q "valid_bpb=$(awk '/id=0 / {split($6,a,"=");print a[2]}' "$tmp/control")" "$tmp/founder"
if grep -q 'test_bpb' "$tmp/founder"; then exit 1; fi
if "$tmp/bench" --fit ../../corpus/blake.txt 1 42 32 0 2 0; then exit 1; fi
python3 evolve.py "$tmp/bench" ../../corpus/blake.txt "$tmp/run.json" --steps 2 --generations 2
python3 -B - "$tmp/run.json" <<'PY'
import json
import sys
from evolve import FOUNDER, breed
a, b = json.load(open(sys.argv[1]))["generations"]
assert len(a["ranked"]) == len(b["ranked"]) == 12
assert set(map(tuple, a["next_population"])) == {tuple(r["genome"]) for r in b["ranked"]}
assert set(breed([FOUNDER], 1, 17)) == {tuple(r["genome"]) for r in a["ranked"]}
for generation in (a, b):
    rows = generation["ranked"]
    assert generation["elites"] == [r["genome"] for r in rows[:3]]
    assert rows == sorted(rows, key=lambda r: (r["mean_bpb"], r["genome"]))
    assert all("test_bpb" not in run for row in rows for run in row["runs"])
PY
