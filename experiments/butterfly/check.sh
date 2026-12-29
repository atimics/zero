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
