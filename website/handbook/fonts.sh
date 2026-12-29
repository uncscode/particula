#!/usr/bin/env bash
# Prepare a fresh job-local Fontconfig tree for the Handbook renderers.
set -euo pipefail
mkdir -- "${1:?Pass a new directory for the font tree}"
cd -- "$1"
arch=https://archive.archlinux.org/packages/t/ttf-liberation
base=https://deb.debian.org/debian/pool/main/f
curl -fsSL --retry 3 "$arch/ttf-liberation-2.1.5-2-any.pkg.tar.zst" -o liberation.tar.zst
curl -fsSL --retry 3 "$base/fonts-dejavu/fonts-dejavu-core_2.37-6_all.deb" -o dejavu.deb
sha256sum --check <<'SUMS'
cf3c0ae816f6086fc29481e6d82a928d35abde22924fb8cd936f13dd9fe4bd05  liberation.tar.zst
8892669e51aab4dc56682c8e39d8ddb7d70fad83c369344e1e240bf3ca22bb76  dejavu.deb
SUMS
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
