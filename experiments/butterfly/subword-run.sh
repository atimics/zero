#!/bin/sh
set -eu
out=${1:?new output directory}
mkdir "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")"
python3 split_plays.py "$out/plays"
python3 pieces.py "$out/plays" "$out/pieces"
${CC:-cc} -O3 -std=c11 -march=native -DWIDTH=128 subword.c -lm -o "$out/sub"
for seed in 301 302; do
    for mode in 0 1 2 3; do
        "$out/sub" "$out/pieces" "$mode" "$seed" 2 "$out/$seed-$mode.bin" > "$out/$seed-$mode.txt"
    done
done
for seed in 301 302; do
    python3 -B specialists.py "$out/pieces" "$out/$seed-0.bin" --single-clock > "$out/$seed-0.json"
    python3 -B specialists.py "$out/pieces" "$out/$seed-3.bin" > "$out/$seed-3.json"
done
python3 -B verify-pieces.py "$out"
