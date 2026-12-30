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

# Serve verified fixtures locally and simulate endpoint failures.
mkdir bin
cat > bin/curl <<'SH'
#!/usr/bin/env bash
set -eu
while [[ "$1" != -o ]]; do shift; done
echo "$3" >> "$calls"
if [[ "$mode" == recover || "$mode" == late ]]; then
  if [[ "$3" == https://geo.mirror.pkgbuild.com/* ]]; then
    exit 7
  fi
  if [[ "$3" == https://archive.archlinux.org/* ]]; then
    count=$(grep -c '^https://archive.archlinux.org/' "$calls")
    if (( count == 1 )) || [[ "$mode" == late && $count -lt 4 ]]; then
      exit 22  # curl -f on HTTP 503
    fi
  fi
elif [[ "$mode" == offline || "$3" == https://archive.archlinux.org/* ]]; then
  exit 7
fi
if [[ "$mode" == corrupt ]]; then
  echo invalid > "$2"
else
  cp "$fixtures/$2" "$2"
fi
SH
# Assert retry order without waiting through real network backoff.
printf '#!/usr/bin/env bash\nexit 0\n' > bin/sleep
chmod +x bin/curl bin/sleep
export PATH="$work/bin:$PATH"

bash "$script" cold "$archives" > cold.log
test -f cold/refreshed
test "$(wc -l < "$calls")" -eq 3
grep -q '^https://geo.mirror.pkgbuild.com/' "$calls"
# The primary recovers after its first request, but the mirror stays down.
mode=recover
: > "$calls"
bash "$script" recovered "$work/empty-cache" > recovered.log
diff -u cold.log recovered.log
cut -d/ -f3 "$calls" | diff -u - <(printf '%s\n' \
  archive.archlinux.org geo.mirror.pkgbuild.com archive.archlinux.org deb.debian.org)

# Three transient 503s must still leave a fourth primary attempt.
mode=late
: > "$calls"
bash "$script" late "$work/late-cache" > late.log
diff -u cold.log late.log
cut -d/ -f3 "$calls" | diff -u - <(printf '%s\n' \
  archive.archlinux.org geo.mirror.pkgbuild.com \
  archive.archlinux.org geo.mirror.pkgbuild.com \
  archive.archlinux.org archive.archlinux.org deb.debian.org)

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
test "$(grep -c "^https://deb.debian.org/" "$calls")" -eq 4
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
