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

if "$tmp/bench" --fit ../../corpus/blake.txt 1 42 1 0 2 0 1 0 32; then exit 1; fi
if "$tmp/bench" --fit ../../corpus/blake.txt 1 42 1 0 2 0 0 0 96; then exit 1; fi
python3 -B generation2.py "$tmp/bench" "$tmp/two.json" --steps 2
python3 -B - "$tmp/two.json" <<'PY'
import json
import sys
from generation2 import cost
result = json.load(open(sys.argv[1]))
for rows in result["islands"].values():
    assert len({tuple(r["genome"]) for r in rows}) == 16
    assert {r["genome"][5] for r in rows} == {0, 1, 2}
    assert {r["genome"][6] for r in rows} == {32, 64, 128}
    assert any(r["genome"][4] for r in rows)
    assert all(r["fitness"] == r["mean_bpb"] + .002 * cost(r["genome"]) for r in rows)
for trial in result["trials"]:
    assert all(("test_bpb" in r) == (trial["corpus"] == "blake") for r in trial["runs"])
assert result["finalists"][0]["genome"] in [r["genome"] for r in result["confirmation"]]
PY

"$tmp/bench" --sample ../../corpus/blake.txt 2 301 12 0 0 -2 3 2 128 'My lord, ' > "$tmp/sample"
grep -Fq '[My lord, ]' "$tmp/sample"
if "$tmp/bench" --sample ../../corpus/blake.txt 2 301 12 0 0 -2 3 2 128 ''; then exit 1; fi

${CC:-cc} -O2 -std=c11 -DWIDTH=486 wide.c -lm -o "$tmp/wide"
"$tmp/wide" ../../corpus/blake.txt 2 "$tmp/weights" 'My lord, ' > "$tmp/train"
grep -q 'params=250059' "$tmp/train"
test "$(wc -c < "$tmp/weights")" -eq 1000236
"$tmp/wide" ../../corpus/blake.txt 0 "$tmp/weights" 'My lord, ' > "$tmp/load"
sed -n '/^test_bpb=/,$p' "$tmp/train" > "$tmp/initial"
sed -n '/^test_bpb=/,$p' "$tmp/load" > "$tmp/restored"
grep -Fq '[My lord, ]' "$tmp/restored"
cmp "$tmp/initial" "$tmp/restored"
if "$tmp/wide" ../../corpus/blake.txt 0 "$tmp/initial"; then exit 1; fi

${CC:-cc} -O2 -std=c11 -DWIDTH=128 deep.c -lm -o "$tmp/deep"
python3 split_plays.py "$tmp/plays"
for mode in 0 1 2 3; do
    "$tmp/deep" "$mode" 301 -1 1 x x
done
"$tmp/deep" 3 301 2 1 "$tmp/plays" "$tmp/deep.bin" 'My lord, ' > "$tmp/deep-train"
"$tmp/deep" 3 301 0 1 "$tmp/plays" "$tmp/deep.bin" 'My lord, ' > "$tmp/deep-load"
sed -n '/^test=/,$p' "$tmp/deep-train" > "$tmp/deep-original"
grep -Fq '[My lord, ]' "$tmp/deep-load"
cmp "$tmp/deep-original" "$tmp/deep-load"
sh subword-check.sh
