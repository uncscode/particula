# Handbook editions

The **Handbook editions** workflow builds the complete Handbook and seven
standalone parts from the public site at the selected revision.
The Handbook drawer supplies reading order, including supplementary
readings. A mismatch with the Markdown inventory stops the build. Keep cited
publications and private working materials out of the repository. Include only original or licensed figures under `docs/images`
with meaningful alternatives and preserve attribution. Review rights for new
material before publication. File location alone cannot establish rights.

For individual parts, follow the [standalone build instructions](volumes.md).

## Edition policy

The [v0.2.2 edition](https://github.com/uncscode/particula/releases/tag/handbook-v0.2.2)
clarifies air trajectories, cyclone paths, entrainment and heat flow.
It adds 28 citations to Wallace and Hobbs across 20 articles.
The [v0.2.1 edition](https://github.com/uncscode/particula/releases/tag/handbook-v0.2.1)
uses the outline numbers in section headings and references throughout
the complete Handbook and Parts I–VII. The earlier [v0.2.0 edition](https://github.com/uncscode/particula/releases/tag/handbook-v0.2.0)
includes the complete Handbook and Parts I–VII in PDF and EPUB.
The [v0.1.1 preview](https://github.com/uncscode/particula/releases/tag/handbook-v0.1.1)
remains available in both formats. Increases to [VERSION](VERSION)
produce regular GitHub releases, including for
`v0.*`. Handbook tags use `handbook-vMAJOR.MINOR.PATCH`. Each points to the
exact source commit and leaves the Python package version and latest release
unchanged. Historical editions retain their original status.

Both formats open with a cover, a title page and a copyright and citation
page. The build typesets the edition over the original generated illustration
in `sea-to-space.png` and supplies `cover.png` for catalog use. The cover is
for digital distribution. Confirm trim, resolution, bleed and spine dimensions
with the printer before preparing a physical jacket.

## Verify without publishing

For a release PR, verify the proposed edition on the branch that contains
the Handbook changes. Use the local steps below or select that branch in
Actions. The automatic PR checks cover release selection and fonts. They
do not build the candidate books.

In Actions, run **Handbook editions** at the desired revision. Leave the
edition blank to use [VERSION](VERSION) from that revision or enter a
candidate version if the bump will come later. Manual runs only verify.
Download and extract the workflow artifact and run
`sha256sum --check SHA256SUMS` inside it. This path has read-only repository
access. There is no scheduled publication or Pages deployment.

For local verification start at the repository root with the
[site environment](../README.md#run-locally), Node 26.13.0, Python 3.12,
Chrome or Chromium, Fontconfig, bsdtar, Poppler, Java and the
[EPUBCheck 5.3.0 distribution](https://github.com/w3c/epubcheck/releases/tag/v5.3.0).
Use the EPUBCheck archive checksum pinned in the workflow.
[fonts.sh](fonts.sh) checks the pinned Liberation 2.1.5 and DejaVu 2.37
archives, extracts them to a new directory and lists the hashes of the
18 selected fonts. Keep the resulting Fontconfig setting active during
tests and rendering so the PDF uses only the credited fonts. Allow memory
for printing thousands of pages. Use the repository resource wrapper
where required. Run in a fresh checkout or rebuild the site after any edit.
If you are testing a future version before editing VERSION, assign that
version to `EDITION` in the block below.

```bash
(
set -e
python -m pip install -r website/handbook/requirements.txt
npm --prefix website ci
font_dir=$(mktemp -d)
trap 'rm -rf -- "$font_dir"' EXIT
bash website/handbook/fonts.sh "$font_dir/fonts"
export FONTCONFIG_FILE="$font_dir/fonts/fonts.conf"
export CHROMIUM_EXECUTABLE="$(command -v chromium || command -v google-chrome)"
node --test website/scripts/handbook.test.mjs
python -m unittest discover -s website/handbook
npm --prefix website run build
EDITION=$(cat website/handbook/VERSION)
export EDITION
python website/handbook/build.py "$EDITION" --output combined
python website/handbook/verify.py combined
python website/handbook/volumes.py "$EDITION" --output volumes
python website/handbook/release.py package
for file in editions/*.epub; do
  java -Xmx3g -jar epubcheck-5.3.0/epubcheck.jar "$file" --failonwarnings
done
cd editions && sha256sum --check SHA256SUMS
)
```

Use fresh output directories. Stop on any failure. The standalone builder
verifies each part before writing its report. Run all eight EPUB checks.

Both formats expand derivations and embed Mermaid diagrams as static PNGs.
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

1. You can increase [VERSION](VERSION) in the same PR as the Handbook
   changes. To publish later, leave it unchanged and bump it in a separate
   PR when ready. Choose an unused, higher `vMAJOR.MINOR.PATCH` with no
   leading zeroes. Before merging the bump,
   [verify the candidate](#verify-without-publishing) and review rights,
   reader results and the candidate files. Repeat verification if the
   book inputs or proposed version change.
2. Merging the bump triggers publication automatically. On a normal push
   to `uncscode/particula` main, the workflow compares VERSION before the
   entire push with its final value. Only a strict increase to an existing
   version rebuilds and verifies the books for publication. PRs, forks
   and manual runs cannot publish. Only the publication job has write
   access. It checks the artifact again, refuses an existing
   tag or draft, uploads to a new draft and compares all 18 asset names,
   sizes and SHA-256 digests. It then creates a new tag at the verified
   push SHA and checks the returned ref and commit before publishing.
   A competing tag stops publication even if it points to the same SHA.
3. Download all public assets and run `sha256sum --check SHA256SUMS`. Expect
   `cover.png`, the combined `particula-handbook.pdf` and
   `particula-handbook.epub`, and seven pairs named
   `particula-handbook-part-i.pdf` and `particula-handbook-part-i.epub`
   through `part-vii`. Check the books offline.
4. In a reviewed site change, set the default edition in
   [handbook-downloads.mjs](../src/components/handbook-downloads.mjs) to the
   verified identifier. Register standalone titles for that edition only
   after checking their filenames. Register the [web covers](covers/README.md)
   in `coverDirectory` after verifying them against that edition.
   The empty default hides all links and covers when no
   verified edition is available. The stable landing address is
   [Handbook downloads](https://particula.science/theory/#downloads).
   Complete Handbook links use the edition tag and fixed `particula-handbook.pdf` and
   `particula-handbook.epub` filenames. To withdraw a link, restore the prior
   known-good edition or the empty default and rebuild the site.

## Reuse font downloads

The [setup action](setup-fonts/action.yml) restores the two archives using
a key derived from `fonts.sh`, including both SHA-256 pins. A pull request
can read the default branch cache, but entries saved by a PR belong to its
merge ref. Main cannot use those entries. Normal upstream main pushes warm
the default branch cache even when the edition stays unchanged. Manual
runs warm the cache for the selected ref. GitHub can evict entries under
storage pressure, so a cache hit is never guaranteed.

Warming is best effort. A build restores the cache again after selection,
including any packages just saved by that run. On a miss or corruption it
downloads, verifies and saves replacements before rendering. PR checks and
edition builds require both verified archives and all 18 faces. Each setup
uses a fresh Fontconfig tree. Extracted files stay local to the job.

For local reuse, pass a persistent archive directory as the optional
second argument to `fonts.sh`, for example
`bash website/handbook/fonts.sh "$font_dir/fonts" "$HOME/.cache/particula/handbook-archives"`.
Use a fresh first directory each time. Each setup tries the Arch archive
up to four times for Liberation, with a mirror attempt after each of the
first two failures. DejaVu gets up to four attempts at the Debian URL.
Each request has a 10-second connection timeout and a 45-second total
limit. If the build cannot verify both packages, it stops. Keep the pins
intact and retry when the source is reachable.

## Stop a pending edition

To withdraw an edition, **cancel its in-progress Handbook editions run**
in Actions, including any pending retry. Reverting VERSION alone cannot
guarantee cancellation. The publisher reads upstream main's VERSION before
creating the draft and again after verifying uploads, just before reserving
the tag. A lower, missing, malformed or unreadable version stops the run.
An equal or higher version allows the original edition to proceed at its
original push SHA, so a later increase does not cancel an earlier one.

A temporary rollback between reads can go unnoticed. A rollback or
cancellation after the final read may arrive too late to stop a tag or
publication. Inspect the draft, tag and public release after cancellation.
A stopped upload or a failed second check can leave an unpublished draft.
Reconcile it against the original run as described below. Do not retry or
promote a withdrawn edition.

## Recover an interrupted publication

Inspect the original push run, release ID, draft status and tag before
retrying. A timeout can occur after GitHub accepts a write. Save the
original verification artifact before it expires. Record the push SHA,
edition, artifact ID and SHA-256 of `SHA256SUMS`. Check the manifest against
the run log and run `sha256sum --check SHA256SUMS` on the extracted files.
Never move or delete a tag or replace public assets.

- **Initial draft request refused or response lost.** GitHub can refuse
  the original push SHA before any upload. Check for the exact tag, drafts
  and published releases for the edition, even if no release ID was logged.
  If any exist or the result is uncertain, stop and reconcile those records
  before creating anything. If all three are absent, an authorized maintainer
  with publication approval can use existing authority to create a draft at
  the original push SHA. Keep Actions permissions unchanged. Use only the
  saved verified artifact. Do not rebuild or retarget to current main.
  Verify the draft edition and target, then upload and compare all 18 names,
  sizes and SHA-256 digests against that artifact. Create the tag only if
  absent and verify its exact ref and commit SHA. Stop on any conflict or
  mismatch. Publish that same draft as a regular release with `--latest=false`.
- **Incomplete upload with no tag.** A maintainer can remove a confirmed
  failed draft from this run and rerun only the failed publication job
  while its verified artifact is available.
- **Tag creation refused.** If workflows changed on main after the push,
  the Actions token may be unable to tag the original commit. Reruns retain
  that SHA. Keep the verified draft and artifact. Do not widen workflow
  permissions or retarget the release to current main. An authorized
  maintainer can independently verify the original commit and asset hashes,
  then create the missing tag at that exact SHA using existing authority.
  Stop if the tag already exists and investigate its origin.
- **Tag exists and the draft remains.** Automatic retries refuse existing
  tags. Confirm the reservation belongs to this run and resolves to the
  original commit. Recheck the draft ID, edition and all 18 uploaded names,
  sizes and SHA-256 digests against the saved artifact. With publication
  approval, a maintainer can publish that same draft as a regular release
  with `--latest=false`. If already public, verify the existing release.
  If any evidence is missing or inconsistent, leave the records intact
  and investigate. Use a new reviewed version for corrections.

## Check the credits in a proof

Every export ends with **Sources and permissions**. Match a numbered credit
in a caption or reference to the same number in the back matter. Numbers
belong to that export. The [source list](sources.csv) uses article routes
and reference anchors so that section numbers can change. The MODIS entry
matches the NASA detector tables link in the caption. When adding a source,
check its authors, title, stable link, version, changes, any supplied notices
and any exclusions. Keep the reference and caption with the article. Update
the list and [credit details](credits.py) together.

The verifier compares extracted text, links and font notices against the
selected routes. Run it on each independent export. Check the physical proof
for readable URLs, unclipped lines and legible symbols. Review the actual
font versions and any Type 3 glyphs separately. The font check uses PDF
names, embedding and subset flags. It cannot authenticate a font program.
On Linux, the [font setup](fonts.sh) uses a job-local cache and strong
aliases for serif, sans-serif and monospace. Each alias prefers Liberation
with DejaVu as fallback. Check the article characters against the installed
fonts and inspect the PDF for missing glyphs. The notices reproduce the [DejaVu 2.37 license](https://github.com/dejavu-fonts/dejavu-fonts/blob/version_2_37/LICENSE)
and the license shipped with Liberation 2.1.5 (Arch package
`ttf-liberation 2.1.5-2`), with trailing spaces removed. Review changes to
fallback fonts or bundled font files before accepting a new proof.

These checks do not establish permission to distribute. In particular,
check that the intended use fits the [Ewing article’s noncommercial
terms](https://creativecommons.org/licenses/by-nc/2.0/). The eScholarship
link identifies the copy used to read the plotted values. The Francia
article license does not cover the separately cited thesis. Check archive
files against their own terms, including [Titan](https://doi.org/10.5281/zenodo.6466566) and
[KSJ](https://doi.org/10.5281/zenodo.22008294). Check the KAUST Campus
investigator acknowledgment against the data headers and review the
[AERONET usage guidance](https://aeronet.gsfc.nasa.gov/data_usage.html).
Review figure provenance,
contributor permissions, artwork and branding separately before publication.
