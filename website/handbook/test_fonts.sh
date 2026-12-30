#!/usr/bin/env bash
# Exercise the real extraction and Fontconfig checks with offline downloads.
set -euo pipefail
export fixtures
fixtures=$(realpath "${1:?Pass the verified archive directory}")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export calls="$work/requests"
export mode=retry
archives="$work/archives"
script=$(realpath "$(dirname "$0")/fonts.sh")
cd "$work"

# Simulate curl exit 7 on the first Arch endpoint and serve the mirror locally.
mkdir bin
cat > bin/curl <<'SH'
#!/usr/bin/env bash
set -eu
while [[ "$1" != -o ]]; do shift; done
echo "$3" >> "$calls"
if [[ "$mode" == offline || "$3" == https://archive.archlinux.org/* ]]; then
  exit 7
fi
if [[ "$mode" == corrupt ]]; then
  echo invalid > "$2"
else
  cp "$fixtures/$2" "$2"
fi
SH
chmod +x bin/curl
export PATH="$work/bin:$PATH"

bash "$script" cold "$archives" > cold.log
test -f cold/refreshed
test "$(wc -l < "$calls")" -eq 3
grep -q '^https://geo.mirror.pkgbuild.com/' "$calls"
mode=offline
: > "$calls"
bash "$script" warm "$archives" > warm.log
test ! -s "$calls"
test ! -e warm/refreshed
diff -u cold.log warm.log
test -d warm/cache
test ! -e cache

# Reject a bad hit and bad replacement bytes before extracting either package.
echo invalid > "$archives/dejavu.deb"
mode=corrupt
if bash "$script" rejected "$archives" > rejected.log 2>&1; then
  exit 1
fi
test "$(wc -l < "$calls")" -eq 4
test ! -e rejected/usr
test ! -e rejected/refreshed

mode=retry
: > "$calls"
bash "$script" repaired "$archives" > repaired.log 2>&1
test "$(wc -l < "$calls")" -eq 1
test -f repaired/refreshed
cmp "$fixtures/dejavu.deb" "$archives/dejavu.deb"
diff -u <(tail -18 warm.log) <(tail -18 repaired.log)
