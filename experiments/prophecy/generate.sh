#!/bin/sh
# Usage: sh generate.sh /path/to/crownlesscarriage NEW_DIRECTORY
set -eu
src=$(cd "$1" && pwd)
test "$(git -C "$src" rev-parse HEAD)" = 37549cda83a727467bcc1a50c790ab8e0a96a2f7
mkdir "$2"
out=$(cd "$2" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
here=$(cd "$(dirname "$0")" && pwd)
cd "$src"
export work out
sed -n '/^add_library(crownless_sim$/,/^)/p' CMakeLists.txt | grep '^    src/.*\.c$' |
  xargs -P 6 -n 1 sh -ec 'cc -O2 -Isrc -c "$0" -o "$work/$(basename "$0").o"'
cc -O2 -Isrc "$here/observe.c" "$work"/*.o -lm -o "$work/observe"
seq 0 31 | xargs -P 6 -n 1 sh -ec '
  "$work/observe" $((30000+$0*64)) $((30064+$0*64)) 52 >"$work/$0.tsv"
  mv "$work/$0.tsv" "$out/"'
