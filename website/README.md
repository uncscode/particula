# Particula documentation

Astro + Starlight is the sole documentation build. Markdown and percent-cell
Python sources live under `docs/`; builds consume saved results and never run
scientific workloads. Retired MkDocs files and notebooks remain available in
Git history at `4f669de11` and are no longer stored in the checkout.

## Run locally

Use the tested Node **26.13.0** and Python **3.12** environment:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[data,thermo,gpu]' -e ./packages/particula-aiomfac -r website/requirements.txt
npm --prefix website ci
npm --prefix website run build
npm --prefix website run preview -- --port 4321
```

The site environment includes a kernel for capturing example output.
[Research installations](../docs/guide/getting-started/installation/index.md)
can run the Python scripts directly without that tooling.

Open the loopback URL printed by Astro.
Keep the terminal open while reviewing and press Ctrl+C there to stop the server.

`npm --prefix website run dev` watches authored sources. Verify search with the
production build served by `preview`. The Python launcher uses the repository's
`.venv` when present; `PARTICULA_DOCS_PYTHON` selects another interpreter.

### Disposable local checks

For a one-off check or automated job on Linux or macOS, use a dedicated Git
checkout with the docs Python environment active. From its root, wrap the
entire job, including installation and inspection, in one foreground command.

```bash
python scripts/docs_disposable.py -- bash -ec '
  npm --prefix website ci
  npm --prefix website test
  npm --prefix website run build
  python scripts/check_docs_structure.py --site-dir website/dist
'
```

Add any rendered-page checks or screenshot capture **inside** the quotes.
Keep logs and evidence outside the disposable directories, for example in
`.artifacts/`. Stop any preview before the command exits. For a persistent
preview or an existing install, use the ordinary commands above.

The wrapper reserves seven paths under `website/` for disposable output.
On success or failure it removes only the directories the job created at
`node_modules/`, `dist/`, `.astro/`, `src/content/docs/`, `public/downloads/`,
`public/images/` and `public/results/`. It keeps saved `website/results/`
and reports in `website/.cache/`.

The wrapper refuses to start if any output already exists. It checks for
tracked files and symlinks at the output paths or their parents before
running and again before cleanup. Avoid concurrent builds in this checkout.
The wrapper preserves the command's failure status and exits nonzero if
cleanup fails. Ctrl+C reaches the whole job. After the command exits, the
wrapper waits up to five seconds for remaining processes in its group. If
any remain, it leaves the outputs in place and reports an error. Keep all
checks in the foreground and avoid detached workers. After an interrupted
run, check for active workers and leftover files before retrying.

## Source and output ownership

- `docs/`: canonical narrative, homepage, scientific Python and shared assets.
- `website/navigation.json`: Explore topics and the five content sections.
- `website/topics.json`: scientific topics, canonical studies, script keys,
  companion resources and relationships used to generate Studies navigation.
- `website/examples.json`: all runnable sources, entry points, CPU/CUDA policy,
  timeouts and declared helper/data dependencies.
- `website/results/`: saved figures, tables, text, executed source and provenance.
  Each stable run key owns a manifest and its published outputs.
- `website/templates/`: generated API overview text.
- `website/src/content/docs/`, `public/results/`, `public/downloads/`,
  `public/images/`, `.cache/`, and `dist/`: disposable generated outputs.

Results use 300 DPI figures. Local user and checkout paths are redacted, while
relative filenames, line numbers and warnings remain. Progress bars are grouped
in closed disclosures. Failed refreshes preserve the previous successful bundle.

Fingerprints cover ordered executable cells, invocation, device, input bytes and
figure export settings. Prose-only changes do not invalidate results. The
package revision and source hash are recorded separately; a matching example
fingerprint does not claim execution against every later library revision.
See [authoring instructions](AUTHORING.md) and
[API diagnostics](API_DIAGNOSTICS.md).

## Validation and publishing

```bash
npm --prefix website test
.venv/bin/python scripts/check_docs_structure.py
.venv/bin/python scripts/docs_examples.py check --changed --base upstream/main
npm --prefix website run build
.venv/bin/python scripts/docs_report.py
```

After building, run the search and 404 checks with the installed Playwright
Core and Chromium. The check serves the build from disk and blocks external
requests. Set `PLAYWRIGHT_MODULE` to use a different Playwright installation.

```bash
CHROMIUM_EXECUTABLE="$(command -v chromium)" node website/scripts/check-404-browser.mjs
```

In **Find a script**, type `clou`, open search with Ctrl+K or ⌘K, then
press Escape or repeat the shortcut. Typing `d` should complete `cloud`.
The header button and the 404 search form each restore focus to their own
control. If the original field is gone, focus returns to the header button.

CI validates every saved bundle and executes changed ordinary CPU examples
without replacing published results. CUDA and long-running examples require an
explicit local refresh; hosted CPU skips are reported honestly.

PRs, main pushes and merge-queue builds upload `documentation-validation`,
containing validation and execution reports, the source inventory, legacy API
anchors, and API diagnostics. PRs and merge-queue builds do not upload a site preview.
Production builds alone upload the verified site for the deployment job.

Only successful upstream main builds publish to the existing `gh-pages` branch.
PRs and merge-queue builds never publish production. Historical migration and
rollback notes remain in Git history at `4f669de11`.

## Custom domain

GitHub Pages serves the root of `gh-pages`. Astro copies `public/CNAME` to
the root of each deployment. Keep it aligned with `site` in `astro.config.mjs`
and the published URL in `scripts/docs_site.py`. The site uses the domain
root, including local previews.

Coordinate the first production deployment with the domain owner. Confirm
organization verification, retain its TXT record and check the repository's
[Pages settings](https://github.com/uncscode/particula/settings/pages)
for `particula.science` before pointing DNS to Pages. Replace the parking
records with [GitHub's apex records and www alias](https://docs.github.com/en/pages/configuring-a-custom-domain-for-your-github-pages-site/managing-a-custom-domain-for-your-github-pages-site).
Enable HTTPS enforcement once the certificate is ready. Check the old
project homepage and a deep link for redirects, then verify the new site's
assets, search, downloads and `www` redirect.

Follow the [reporting checklist](ANALYTICS.md#move-reporting-to-particulascience)
for GA4, Search Console and Google Ads.
