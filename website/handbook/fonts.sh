#!/usr/bin/env bash
# Prepare a fresh job-local Fontconfig tree for the Handbook renderers.
set -euo pipefail
mkdir -- "${1:?Pass a new directory for the font tree}"
# Cache only archives. Copy hits into the fresh tree before checking them,
# so concurrent local cache updates cannot change the bytes we extract.
archives=$(realpath -m -- "${2:-$1/archives}")
mkdir -p -- "$archives"
cd -- "$1"

fetch_archive() {
  local file=$1 digest=$2 primary=$3 attempt=0 url
  local -a sources=("$primary" "$primary" "$primary" "$primary")
  if [[ -n ${4:-} ]]; then
    # Mirror attempts supplement the four attempts at the primary.
    sources=("$primary" "$4" "$primary" "$4" "$primary" "$primary")
  fi
  if [[ -f "$archives/$file" && ! -L "$archives/$file" ]] &&
    cp -- "$archives/$file" "$file" &&
    echo "$digest  $file" | sha256sum --check; then
    return
  fi

  # Retry connection failures as well as interrupted or corrupt transfers.
  for url in "${sources[@]}"; do
    ((++attempt))
    if curl -fsSL --connect-timeout 10 --max-time 45 -o "$file" "$url" &&
      echo "$digest  $file" | sha256sum --check; then
      local staged
      staged=$(mktemp "$archives/.download.XXXXXXXX")
      cp -- "$file" "$staged"
      mv -fT -- "$staged" "$archives/$file"
      touch refreshed
      return
    fi
    if (( attempt < ${#sources[@]} )); then
      sleep "$attempt"
    fi
  done
  echo "Could not verify $file after $attempt attempts" >&2
  return 1
}

liberation=ttf-liberation-2.1.5-2-any.pkg.tar.zst
fetch_archive liberation.tar.zst \
  cf3c0ae816f6086fc29481e6d82a928d35abde22924fb8cd936f13dd9fe4bd05 \
  "https://archive.archlinux.org/packages/t/ttf-liberation/$liberation" \
  "https://geo.mirror.pkgbuild.com/extra/os/x86_64/$liberation"
fetch_archive dejavu.deb \
  8892669e51aab4dc56682c8e39d8ddb7d70fad83c369344e1e240bf3ca22bb76 \
  https://deb.debian.org/debian/pool/main/f/fonts-dejavu/fonts-dejavu-core_2.37-6_all.deb

bsdtar -xf liberation.tar.zst usr/share/fonts
bsdtar -xOf dejavu.deb "data.tar.*" | bsdtar -xf - "./usr/share/fonts"

# Some Fontconfig versions resolve relative caches from the caller's cwd.
root=$(python3 -c 'from pathlib import Path; from xml.sax.saxutils import escape; print(escape(str(Path.cwd())))')
cat > fonts.conf <<XML
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
  <dir>$root/usr/share/fonts/liberation</dir>
  <dir>$root/usr/share/fonts/truetype/dejavu</dir>
  <cachedir>$root/cache</cachedir>
  <alias binding="strong"><family>sans-serif</family><prefer><family>Liberation Sans</family><family>DejaVu Sans</family></prefer></alias>
  <alias binding="strong"><family>serif</family><prefer><family>Liberation Serif</family><family>DejaVu Serif</family></prefer></alias>
  <alias binding="strong"><family>monospace</family><prefer><family>Liberation Mono</family><family>DejaVu Sans Mono</family></prefer></alias>
</fontconfig>
XML
export FONTCONFIG_FILE="$PWD/fonts.conf"
# Record exact files and refuse any system fallback or missing faces.
find "$PWD/usr/share/fonts" -name '*.ttf' | sort > expected
fc-list --format '%{file}\n' | sort > selected
diff -u expected selected
test "$(wc -l < selected)" -eq 18
while IFS= read -r file; do
  sha256sum "${file#"$PWD/"}"
done < selected
