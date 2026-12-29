#!/bin/sh
set -eu
out=${1:?new output directory}
mkdir "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")"
python3 split_plays.py "$out/plays"
cc -O3 -march=native -std=c11 -DWIDTH=128 deep.c -lm -o "$out/deep"
for seed in 301 302; do
    for spec in 00 01 11 21 31; do
        prefix="$out/$seed-$spec"
        "$out/deep" "${spec%?}" "$seed" 37883 "${spec#?}" "$out/plays" "$prefix.bin" \
            'To be, or not to be' 'My lord, ' 'The moon ' > "$prefix.txt"
    done
done
