# Standalone Handbook editions

Follow the [local build instructions](README.md#verify-without-publishing)
through the site build. From the repository root, use a fresh output
directory and the same Handbook edition identifier for the whole series.
For example, to verify a candidate locally, run the following.

```bash
(
  python website/handbook/volumes.py v0.2.0 --output .artifacts/volumes || exit 1
  for file in .artifacts/volumes/part-*/*.epub; do
    java -Xmx3g -jar epubcheck-5.3.0/epubcheck.jar "$file" --failonwarnings || exit 1
  done
)
```

For selected volumes, insert `--parts IV VII` before `|| exit 1` on the
Python line.

Each part directory contains `particula-handbook.pdf`, `particula-handbook.epub`,
the [finished front](covers/README.md) as `cover.png` and a `volume.json`
report of routes, index entries, reader links and online destinations.
The PDF has a 4:5 cover and A4 interiors. Each EPUB has its own identifier.
Build times, browser versions and fonts can affect file bytes and pagination.

The Handbook drawer sets the order. The builder checks links across the
full site Handbook before splitting it. Each part includes its own index
and all local images. Links to Handbook pages outside the part are marked
“(web)” and require a connection, as do external citations. Verification
checks the packaged local targets and renders the reader pages offline.
It does not fetch online destinations or publish the files.
