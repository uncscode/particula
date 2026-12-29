# Handbook editions

The manual **Handbook editions** workflow builds the complete Handbook from the
public site at the selected revision. The Handbook drawer supplies reading
order, including supplementary readings. A mismatch with the Markdown inventory
stops the build. Keep cited publications and private working materials out of
the repository. Include only original or licensed figures under `docs/images`
with meaningful alternatives and preserve attribution. Review rights for new
material before publication. File location alone cannot establish rights.

For individual parts, follow the [standalone build instructions](volumes.md).

## Edition policy

The [v0.1.1 preview](https://github.com/uncscode/particula/releases/tag/handbook-v0.1.1)
is available as PDF and EPUB. The first stable edition is planned for **v1.0.0**.
The Handbook uses its own three-component version. The workflow marks
all `v0.*` releases as prereleases. An edition tag such as `handbook-v0.1.0`
does not change the Python package version. Publishing stays manual.

Both formats open with a cover, a title page and a copyright and citation
page. The build typesets the edition over the original generated illustration
in `sea-to-space.png` and supplies `cover.png` for catalog use. The cover is
for digital distribution. Confirm trim, resolution, bleed and spine dimensions
with the printer before preparing a physical jacket.

## Verify without publishing

In Actions, choose a revision and enter an edition such as `v0.1.1`.
Leave **Publish** unchecked. Download the workflow artifact and run
`sha256sum --check SHA256SUMS` inside it. This path has read-only repository
access. There is no scheduled publication or Pages deployment.

For local verification start at the repository root with the
[site environment](../README.md#run-locally), Node 26.13.0, Python 3.12,
Chrome or Chromium, Poppler, Java and the
[EPUBCheck 5.3.0 distribution](https://github.com/w3c/epubcheck/releases/tag/v5.3.0).
Use the archive checksum pinned in the workflow. Allow memory for printing a
single document with thousands of pages. Use the repository resource wrapper
where required. Run in a fresh checkout or rebuild the site after any edit.

```bash
python -m pip install -r website/handbook/requirements.txt
npm --prefix website ci
export CHROMIUM_EXECUTABLE="$(command -v chromium || command -v google-chrome)"
node --test website/scripts/handbook.test.mjs
python -m unittest discover -s website/handbook
npm --prefix website run build
python website/handbook/build.py v0.1.1 --output .artifacts/editions
python website/handbook/verify.py .artifacts/editions
java -Xmx3g -jar epubcheck-5.3.0/epubcheck.jar .artifacts/editions/particula-handbook.epub --failonwarnings
```

Both editions expand derivations and embed Mermaid diagrams as static PNGs.
Include an `accDescr` in each diagram for its text alternative.
Citations and links outside the book still
need Internet access. EPUB embeds PNG figures and equations for readers with
limited SVG or MathML support. Equation images scale with text size and
include TeX alternatives. A visually hidden MathML copy supports structured
reading in compatible assistive technology. Check a narrow reader and a
larger screen, including long expressions and tables. In the tagged A4 PDF,
try the outline, an index entry linking into a derivation, a figure and the
last column of the lunar workshop table. Check the reading order and assistive
technology on supported devices before claiming accessibility conformance.
Browser and font versions can affect pagination. Checksums identify each
build, even when the edition and sources match.

## Publish an approved edition

1. Verify the intended revision and edition on upstream main. Use a fresh
   `vMAJOR.MINOR.PATCH` identifier. Check the source revision, permissions and reader
   results. Recheck if main changes.
2. Run **Handbook editions** from upstream main with the same identifier and
   **Publish** enabled. It rebuilds and verifies before the write job downloads
   the checked files and verifies their checksums. It creates the tag
   `handbook-vMAJOR.MINOR.PATCH` at the dispatch SHA and leaves the package release
   marked latest. No package version change or PyPI credential is involved.
3. Check both books and the cover against `SHA256SUMS` and open them offline. Keep
   existing tags and URLs intact. Investigate any failed or partial upload
   before retrying. Use a new edition for corrections.
4. In a reviewed site change, set the default edition in
   [handbook-downloads.mjs](../src/components/handbook-downloads.mjs) to the
   verified identifier. The empty default hides both links when no
   verified edition is available. The stable landing address is
   [Handbook downloads](https://particula.science/theory/#downloads).
   Direct links use the edition tag and fixed `particula-handbook.pdf` and
   `particula-handbook.epub` filenames. To withdraw a link, restore the prior
   known-good edition or the empty default and rebuild the site.
