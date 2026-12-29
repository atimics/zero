#!/bin/sh
# Pass a new output directory to train, or an existing weights directory to sample.
set -eu
out=${1:?pass output directory}
steps=${2:-15000}
if [ "$steps" = 0 ]; then
    test -d "$out"
else
    mkdir "$out"
fi
out=$(cd "$out" && pwd)
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for w in 486 1945 9727; do
    ${CC:-cc} -O3 -std=c11 -march=native -fno-math-errno -ffp-contract=fast \
        -DWIDTH="$w" wide.c -lm -o "$tmp/wide"
    "$tmp/wide" ../../corpus/shakespeare.txt "$steps" "$out/$w.bin" \
        'To be, or not to be' 'My lord, ' 'The moon '
done
