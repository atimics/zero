#!/bin/sh
set -eu
cd "$(dirname "$0")"
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
python3 -B - "$dir" <<'PY'
import sys
from pathlib import Path
from pieces import Codec, fit, V
from struct import pack
src = b"here comes the sun.\n" * 12
codec = Codec(fit(src, 262))
raw = src + bytes(range(256)) + "This isn’t all — 月".encode()
assert codec.decode(codec.encode(raw)) == raw
assert len(codec.encode(src)) < len(src)
p = Path(sys.argv[1])
(p/'meta').write_bytes(b''.join(bytes((1,i%3==0,i%7==0)) for i in range(V)))
for j,name in enumerate(('train','valid','test')):
    ids = [(i*37+j)%V for i in range(4097)]
    (p/name).write_bytes(pack('<4097H',*ids))
PY
${CC:-cc} -std=c11 -O2 -DWIDTH=128 subword.c -lm -o "$dir/sub"
for m in 0 3; do
    "$dir/sub" "$dir" "$m" 301 -1 x
    "$dir/sub" "$dir" "$m" 301 1 "$dir/state" > "$dir/fit"
    "$dir/sub" "$dir" "$m" 301 0 "$dir/state" > "$dir/load"
    grep '^test_bpb=' "$dir/fit" > "$dir/tested"
    grep -Eq '^test_bpb=[0-9]' "$dir/tested"
    grep "^test_bpb=" "$dir/load" > "$dir/restored"
    cmp "$dir/tested" "$dir/restored"
done
