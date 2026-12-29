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
case "${3:-normal}" in
    normal) flag="" ;;
    faithful) flag="-DFAITHFUL_ARCHIVE" ;;
    *) exit 2 ;;
esac
cc $flag -O2 -Isrc "$here/century.c" "$work"/*.o -lm -o "$work/century"
seq 51000 51079 | xargs -P 7 -n 1 sh -ec '
  "$work/century" "$0" >"$work/$0.tsv"
  mv "$work/$0.tsv" "$out/"'
