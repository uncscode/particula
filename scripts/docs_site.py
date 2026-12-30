"""Prepare and verify the Starlight documentation without running examples."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
import posixpath
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import docs_studies
import docs_theory
import docs_topics
import yaml
from docs_examples import (
    ROOT,
    bundle,
    registry,
    result_state,
    sections,
)
from study_downloads import write_study_zip

SITE = ROOT / "website"
CONTENT = SITE / "src/content/docs"
BASE = "/"
PUBLISHED = "https://particula.science/"
PAGES = sorted(
    str(p.relative_to(ROOT / "docs"))
    for section in ("guide", "studies", "theory", "contribute")
    for p in (ROOT / "docs" / section).rglob("*.md")
)


def route(path):
    """Map a source path to a stable directory route."""
    return docs_studies.route(path)


def local_routes():
    """Return routes present in the complete documentation site."""
    return (
        {route(p) for p in PAGES}
        | {route(c["source"]) for c in registry().values()}
        | {"", "API", "api"}
        | {
            docs_topics.topic_route(t["id"])
            for t in docs_topics.load()["topics"]
        }
    )


def rewrite_links(text, source):
    """Translate authored relative links outside code into local/public URLs."""

    def replace(match):
        image, label, href = match.groups()
        parts = urlsplit(href)
        if parts.scheme or parts.netloc or href.startswith("#"):
            return match.group(0)
        target = posixpath.normpath(
            posixpath.join(str(Path(source).parent), unquote(parts.path))
        )
        if href.startswith("/"):
            target = "docs/" + parts.path.lstrip("/")
        fragment = "#" + parts.fragment if parts.fragment else ""
        if target.startswith("docs/images/"):
            destination = BASE + target.removeprefix("docs/")
        elif target.startswith(
            ("website/public/study-data/", "website/results/")
        ):
            asset = target.removeprefix("website/").removeprefix("public/")
            destination = BASE + asset
        elif Path(target).suffix == ".py":
            ids = {c["source"]: key for key, c in registry().items()}
            destination = (
                BASE + route(target) + "/"
                if target in ids
                else "https://github.com/uncscode/particula/blob/main/" + target
            )
        elif target.startswith("docs/"):
            page = route(target)
            # Rendered link verification checks the destination after build.
            destination = BASE + (page + "/" if page else "")
        else:
            destination = (
                "https://github.com/uncscode/particula/blob/main/" + target
            )
        return f"{image}[{label}]({destination}{fragment})"

    # Sized figures use standalone HTML images so the bundled Markdown
    # can retain both the authored width and a source-relative path.
    images = posixpath.relpath("docs/images", Path(source).parent) + "/"
    image_src = re.compile(
        r"""^([ \t]*<img\b[^>\n]*?[ \t]src=["'])""" + re.escape(images), re.M
    )
    parts = re.split(r"(^```[^\n]*\n.*?^```[^\n]*$)", text, flags=re.M | re.S)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(!?)\[([^\]\n]+)\]\(([^)\s]+)\)", replace, parts[i])
        parts[i] = image_src.sub(r"\g<1>" + BASE + "images/", parts[i])
    return "".join(parts)


def write_page(path, title, body, source=None, extra=None):
    """Write a generated page with valid metadata and source attribution."""
    destination = CONTENT / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"title": title}
    if str(path) != "index.mdx":
        metadata["slug"] = route(path)
    if source:
        metadata["editUrl"] = (
            "https://github.com/uncscode/particula/edit/main/" + source
        )
    if extra:
        metadata.update(extra)
    if source and str(path) != "index.mdx":
        body += docs_topics.page_links(source, docs_topics.load(), BASE)
    destination.write_text(
        "---\n"
        + yaml.safe_dump(metadata, sort_keys=False)
        + "---\n\n"
        + body
        + "\n"
    )


def output_markdown(outputs, url, title):
    """Render captured scientific output, keeping plots outside code folds."""
    result = []
    progress = []
    progress_bar = re.compile(r"\d+(?:\.\d+)?%\|.*?\|\s*[\d,.]+/[\d,.]+")
    for output in outputs:
        if "image" in output:
            result.append(
                '<figure class="scientific-figure">'
                f'<img src="{url}/{output["image"]}" '
                f'alt="{html.escape(title)}: saved scientific figure" '
                'loading="lazy" />'
                f"<figcaption>{html.escape(title)} · "
                "saved execution output</figcaption></figure>"
            )
        elif "html" in output:
            result.append(
                '<div class="result-table">\n\n' + output["html"] + "\n\n</div>"
            )
        elif output.get("text", "").strip():
            # Keep scientific text visible; collect terminal progress updates.
            visible = []
            for line in output["text"].splitlines():
                clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line)
                if progress_bar.search(clean):
                    progress.append(clean.strip())
                elif clean.strip():
                    visible.append(clean)
            if visible:
                result.append(
                    '<pre class="result-output" data-pagefind-ignore><code>'
                    + html.escape("\n".join(visible))
                    + "</code></pre>"
                )
    if progress:
        result.append(
            '<details class="execution-progress" data-pagefind-ignore>'
            "<summary>Execution progress</summary>"
            '<pre class="result-output"><code>'
            + html.escape("\n".join(progress))
            + "</code></pre></details>"
        )
    return "\n\n".join(result)


def example_downloads(key, config, source):
    """Publish source and a runnable bundle when helpers are needed."""
    download = SITE / "public/downloads" / f"{key}.py"
    download.parent.mkdir(parents=True, exist_ok=True)
    download.write_text(source)
    if config.get("inputs"):
        archive = download.with_suffix(".zip")
        write_study_zip(archive, ROOT, config, source)
    return docs_studies.download_links(key, bool(config.get("inputs")), BASE)


# Script fingerprints omit most library code. Only flag the specific
# pre-correction executions, so a fresh run automatically loses the notice.
_VISCOSITY_RUNS = json.loads(
    (SITE / "condensation-viscosity-runs.json").read_text()
)


def _viscosity_run(manifest):
    """Identify saved condensation runs made before issue #2208 was fixed."""
    return manifest.get("example") in _VISCOSITY_RUNS.get(
        manifest.get("revision"), ()
    )


def result_notice(state, manifest):
    """Describe the evidence behind the displayed figures."""
    if state != "current":
        return "Results from an earlier run—refresh needed", "caution"
    if _viscosity_run(manifest):
        return "Earlier condensation results with the viscosity path", "caution"
    if manifest.get("historical_run"):
        return "Historical simulation, updated figures", "caution"
    return "Matching saved results", "note"


def render_credit(manifest):
    """Describe the source of a historical run or saved-data redraw."""
    credit = ""
    if "plot_source_revision" in manifest:
        credit = (
            "This native execution used the archived scientific package "
            "and the example and plotting code from "
            f"revision `{manifest['plot_source_revision'][:9]}`.\n\n"
        )
    if "rendered_at" in manifest:
        credit += (
            f"Plots rendered from saved data on {manifest['rendered_at'][:10]} "
            f"UTC (revision `{manifest['render_revision'][:9]}`); "
            "simulation not rerun.\n\n"
        )
    if _viscosity_run(manifest):
        credit += (
            "This run used the earlier viscosity-based condensation law. "
            "Current defaults use each vapor’s diffusivity and thermal speed. "
            "Rerun before comparing growth or evaporation rates. "
            f"[See what changed]({BASE}guide/processes/condensation/"
            "#vapor-diffusivity-and-the-collision-limit).\n\n"
        )
    return credit


def render_example(key, config, study_links="", breadcrumb=""):
    """Render current source and saved output without execution."""
    directory, manifest = bundle(key)
    state = result_state(config, manifest)
    source = (ROOT / config["source"]).read_text()
    chunks = [
        breadcrumb
        + "[View code](#python-source) · "
        + example_downloads(key, config, source)
    ]
    url = BASE + f"results/{key}"
    if directory:
        destination = SITE / "public/results" / key
        shutil.copytree(directory, destination, dirs_exist_ok=True)
        status, kind = result_notice(state, manifest)
        executed_source = (
            "executed_source.py" if "rendered_at" in manifest else "source.py"
        )
        rendering = render_credit(manifest)
        data_link = (
            f"[Numerical plot data]({url}/data.json).\n\n"
            if "data.json" in manifest.get("files", {})
            else ""
        )
        runtime = (
            f" · Script runtime: **{manifest['elapsed_seconds']:,.2f} s**"
            if "elapsed_seconds" in manifest
            else ""
        )
        chunks.append(
            f":::{kind}[{status}]\nExecution: **{manifest['device']}** · "
            f"{manifest['executed_at'][:10]} UTC{runtime}. "
            f"Particula revision `{manifest['revision'][:9]}`. "
            f"[Executed source]({url}/{executed_source}) · "
            f"[Run metadata]({url}/manifest.json).\n\n"
            + rendering
            + data_link
            + "A matching script fingerprint is not a claim of validation "
            "against every later library revision.\n:::"
        )
    else:
        chunks.append(
            ":::note[Awaiting saved results]\nNo saved execution is available "
            f"for this example. Its **{config['policy']}** execution is "
            "explicit; building this page does not run it.\n:::"
        )
    code_index = 0
    code_anchor = '<span id="python-source"></span>\n\n'
    invocation_index = len(chunks)
    for cell in sections(source):
        if cell.cell_type == "markdown":
            prose = re.sub(r"^# (.+)$", r"## \1", cell.source, flags=re.M)
            chunks.append(rewrite_links(prose, config["source"]))
        elif cell.cell_type == "code" and cell.source.strip():
            chunks.append(
                "<details>\n<summary>Python · "
                f"section {code_index + 1}</summary>\n\n"
                f"{code_anchor}```python\n{cell.source}\n```\n\n</details>"
            )
            code_anchor = ""
            if state == "current" and code_index < len(manifest["outputs"]):
                chunks.append(
                    output_markdown(
                        manifest["outputs"][code_index], url, config["title"]
                    )
                )
            code_index += 1
            invocation_index = len(chunks)
        elif cell.cell_type == "code":
            code_index += 1
            invocation_index = len(chunks)
    if config.get("invoke"):
        invocation = [
            f"<details>\n<summary>Explicit {config['device']} "
            "invocation</summary>\n\n"
            f"```python\n{config['invoke']}\n```\n\n</details>"
        ]
        if state == "current":
            invocation.append(
                output_markdown(manifest["outputs"][-1], url, config["title"])
            )
        # Execution appends this call after all code cells. Show its evidence
        # there too, before the author's trailing interpretation and closure.
        chunks[invocation_index:invocation_index] = invocation
    if state == "stale":
        chunks.append(
            "## Previous run outputs\n\nThese outputs belong to the executed "
            "source linked above, not the updated code sections."
        )
        chunks.extend(
            output_markdown(o, url, config["title"])
            for o in manifest["outputs"]
        )
    chunks.append(study_links)
    write_page(
        route(config["source"]) + ".md",
        config["title"],
        "\n\n".join(chunks),
        config["source"],
    )


def legacy_api_pages():
    """Load symbol anchors recorded from the pre-migration publication."""
    return json.loads((SITE / "legacy-api-anchors.json").read_text())["pages"]


def preserve_api_members(data, pages):
    """Retain documented concrete-module members in the docs-only model.

    Starlight uses __all__ as a documentation filter. The previous site also
    documented concrete-only members, so extend only the extracted model's
    exports with existing members recorded in the publication inventory.
    This does not alter package exports or invent removed symbols.
    """
    for page, anchors in pages.items():
        parts = page.removeprefix("API/").removesuffix("/index.html").split("/")
        node = data.get(parts[0], {})
        for part in parts[1:]:
            node = node.get("members", {}).get(part, {})
        if "exports" not in node or node["exports"] is None:
            continue
        prefix = ".".join(parts) + "."
        names = {
            anchor[len(prefix) :].split(".")[0].split("--")[0]
            for anchor in anchors
            if anchor.startswith(prefix)
        }
        node["exports"] = sorted(
            set(node["exports"]) | (names & node.get("members", {}).keys())
        )


def generate_api():
    """Cache Griffe data using the original generator's exclusions."""
    cache = SITE / ".cache"
    cache.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    digest.update(Path(__file__).read_bytes())
    digest.update((SITE / "legacy-api-anchors.json").read_bytes())
    for path in sorted((ROOT / "particula").rglob("*.py")):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    digest.update(
        subprocess.check_output(  # noqa: S603 -- fixed interpreter and argv
            [sys.executable, "-m", "griffe", "--version"]
        )
    )
    stamp = cache / "api.sha256"
    if not stamp.exists() or stamp.read_text() != digest.hexdigest():
        result = subprocess.run(  # noqa: S603 -- fixed interpreter and argv
            [
                sys.executable,
                "-m",
                "griffe",
                "dump",
                "particula",
                "-s",
                str(ROOT),
                "-d",
                "google",
                "-f",
                "-r",
                "--no-resolve-external",
                "-X",
                "-o",
                str(cache / "griffe.json"),
            ],
            capture_output=True,
            text=True,
        )
        (cache / "griffe.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(result.stderr)
        data = json.loads((cache / "griffe.json").read_text())

        def prune(node):
            members = node.get("members", {})
            for name, child in list(members.items()):
                if child.get("kind") == "module" and (
                    "test" in name.lower() or name == "build"
                ):
                    del members[name]
                elif child.get("kind") == "module":
                    prune(child)

        prune(data["particula"])
        preserve_api_members(data, legacy_api_pages())
        (cache / "griffe.json").write_text(json.dumps(data))
        stamp.write_text(digest.hexdigest())
    print(
        "Griffe API extraction ready "
        "(warnings retained in website/.cache/griffe.log)"
    )


def write_catalog(catalog):
    """Save the resolved catalog for Astro components."""
    (SITE / ".cache").mkdir(exist_ok=True)
    api_backlinks = {}
    for target, links in catalog.backlinks.items():
        if target.startswith("api:"):
            symbol = target.removeprefix("api:")
            module = docs_studies.api_route(symbol, ROOT).split("#")[0]
            api_backlinks.setdefault(module, []).extend(
                {"symbol": symbol, "title": title, "url": url}
                for title, url in links
            )
    (SITE / ".cache/studies.json").write_text(
        json.dumps(
            {
                "rows": catalog.rows,
                "topics": catalog.topics,
                "categories": docs_studies.CATEGORIES,
                "navigation": catalog.navigation(),
                "apiBacklinks": api_backlinks,
            },
            ensure_ascii=False,
        )
    )


def prepare_article(page, catalog):
    """Render Markdown prose with its collection links and study resources."""
    source = ROOT / "docs" / page
    text = source.read_text()
    frontmatter = re.match(r"\A---\n(.*?)\n---\n", text, flags=re.S)
    metadata = {}
    if frontmatter:
        authored = yaml.safe_load(frontmatter[1]) or {}
        if description := authored.get("description"):
            metadata["description"] = description
        if "theorySection" in authored:
            metadata["theorySection"] = authored["theorySection"]
        text = text[frontmatter.end() :]
    heading = re.search(r"^# (.+)$", text, re.M)
    title = heading[1] if heading else source.stem.replace("-", " ").title()
    if heading:
        anchor = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        text = (
            text[: heading.start()]
            + f'<a id="{anchor}"></a>\n'
            + text[heading.end() :]
        )
    # The original title fragment and all theory-* IDs remain permanent.
    title = docs_theory.display_title(page, title, metadata)
    key = "docs/" + page
    # Present the correction without changing the frozen protocol bytes.
    if key == (
        "docs/studies/validation/coagulation/native-sampling/"
        "super-droplet-protocol.md"
    ):
        title = catalog.title(key)
        text = (
            "> **Archived protocol.** The Brownian design is superseded. "
            "Read the [pairing and scoring correction]"
            "(super-droplet.md#brownian-correction) before using it.\n\n" + text
        )
    if key in catalog.collections.values() or key == docs_studies.SCRIPT_INDEX:
        text = re.sub(
            r"<!-- STUDY_LIST_START -->.*?<!-- STUDY_LIST_END -->",
            "",
            text,
            flags=re.S,
        )
    text = rewrite_links(text, key).strip()
    if key == docs_studies.SCRIPT_INDEX:
        # The index contains ordinary links before filters initialize.
        text = (
            "import StudyCatalog from '@components/StudyCatalog.astro';\n\n"
            + text
            + "\n\n<StudyCatalog />"
        )
        page = str(Path(page).with_suffix(".mdx"))
    carousels = {
        "docs/studies/index.md": 'label="Illustrated studies" literatureLink',
        "docs/studies/explorations/index.md": (
            'label="Illustrated exploratory studies" collection="explorations"'
        ),
    }
    if key in carousels:
        text = (
            "import StudyCarousel from '@components/StudyCarousel.astro';\n\n"
            + text
            + f"\n\n<StudyCarousel {carousels[key]} />"
        )
        page = str(Path(page).with_suffix(".mdx"))
    # The literature gallery already links every study through a figure card.
    if (
        key in catalog.collections.values()
        and key != "docs/studies/literature/index.md"
    ):
        folder = str(Path(key).parent)
        text += "\n\n" + "\n".join(
            f"- [{catalog.title(child)}]({BASE}{route(child)}/)"
            for child in catalog.children(folder)
        )
    write_page(
        page,
        title,
        catalog.breadcrumb(key, BASE) + text + catalog.links(key, BASE),
        key,
        extra=metadata,
    )
    return (
        title
        if page.startswith("theory/") and metadata.get("theorySection")
        else None
    )


def prepare():
    """Prepare documentation pages from source files and saved outputs."""
    topic_graph = docs_topics.require_valid()
    catalog = docs_studies.StudyCatalog.load(ROOT, topic_graph)
    write_catalog(catalog)
    (SITE / ".cache/handbook-numbers.json").write_text(
        json.dumps(docs_theory.handbook_numbers())
    )
    if CONTENT.exists():
        shutil.rmtree(CONTENT)
    CONTENT.mkdir(parents=True)
    for name in ("results", "downloads", "images"):
        target = SITE / "public" / name
        if target.exists():
            shutil.rmtree(target)
    shutil.copytree(ROOT / "docs/images", SITE / "public/images")
    # Serve the same annotated source that generates the live showcase.
    downloads = SITE / "public/downloads"
    downloads.mkdir()
    shutil.copyfile(
        ROOT / "docs/contribute/templates/theory-section.md",
        downloads / "theory-section.md",
    )
    handbook_titles = {}
    for page in PAGES:
        if page == "guide/topics/index.md":
            continue  # The maintained offline entry has a generated explorer.
        title = prepare_article(page, catalog)
        if title:
            handbook_titles["docs/" + page] = title
    (SITE / ".cache/handbook-titles.json").write_text(
        json.dumps(handbook_titles)
    )
    for key, config in registry().items():
        render_example(
            key,
            config,
            catalog.links(config["source"], BASE),
            catalog.breadcrumb(config["source"], BASE),
        )
    # Replace the Material-specific home template with native Starlight.
    home = rewrite_links((ROOT / "docs/index.md").read_text(), "docs/index.md")
    write_page(
        "index.mdx",
        "Aerosol and cloud modeling in Python",
        home,
        "docs/index.md",
        {
            "template": "splash",
            "description": (
                "Model aerosol particles and cloud droplets with Particula, "
                "an open-source Python package. Explore the theory, run a "
                "simulation, and compare predictions with measurements."
            ),
            "head": [
                {
                    "tag": "meta",
                    "attrs": {"property": "og:type", "content": "website"},
                }
            ],
            "hero": {
                "title": "Small particles.\nBig questions.",
                "tagline": (
                    "Use Particula to model how aerosol particles grow, "
                    "collide, and form cloud droplets. Run the calculations "
                    "in Python and compare them with measurements."
                ),
                "actions": [
                    {
                        "text": "Install agent skills",
                        "link": BASE + "guide/agent-plugins/",
                        "attrs": {"data-plugin-icon": "particula-helper"},
                    },
                ],
            },
        },
    )
    write_page(
        "api.md",
        "API reference",
        (SITE / "templates/api.md").read_text()
        + docs_topics.page_links("api", topic_graph, BASE),
        extra={
            "description": (
                "Look up Python signatures, units, and source code for "
                "Particula aerosol particles, gas properties, and "
                "physical processes."
            )
        },
    )
    write_page(
        "contribute/script-examples.md",
        "Author a Python example",
        (SITE / "AUTHORING.md").read_text(),
    )
    docs_topics.generate(write_page, topic_graph)
    generate_api()
    print(f"Prepared {len(list(CONTENT.rglob('*.*')))} authored/example pages")


class Links(HTMLParser):
    """Collect page links, local assets, and fragment anchors."""

    def __init__(self, text):
        """Parse one rendered HTML page."""
        super().__init__()
        self.links = []
        self.ids = set()
        self.is_redirect = False
        self.downloads = set()
        self.executions = []
        self.study_homes = []
        self.study_links = set()
        self.embedded_results = set()
        self._sidebar_depth = 0
        self.feed(text)

    def handle_endtag(self, tag):
        """Resume collecting article references after the shared sidebar."""
        if tag == "nav" and self._sidebar_depth:
            self._sidebar_depth -= 1

    def handle_starttag(self, tag, attrs):
        """Collect only attributes relevant to link validation."""
        attrs = dict(attrs)
        if tag == "nav" and (
            self._sidebar_depth or attrs.get("id") == "starlight__sidebar"
        ):
            self._sidebar_depth += 1
        if "data-particula-redirect" in attrs:
            self.is_redirect = True
        if "data-study-home" in attrs:
            self.study_homes.append(attrs["data-study-home"])
        if "data-execution" in attrs:
            self.executions.append(attrs["data-execution"])
        if tag == "a" and "download" in attrs:
            self.downloads.add(attrs.get("href"))
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag in {"a", "img", "script", "link", "iframe"}:
            value = attrs.get("href" if tag in {"a", "link"} else "src")
            if value:
                self.links.append(value)
                self._record_study_link(tag, attrs, value)

    def _record_study_link(self, tag, attrs, value):
        """Exclude sidebar entries, including unmarked collection links."""
        if self._sidebar_depth or "data-study-home" in attrs:
            return
        if tag != "a" and value.startswith("/results/"):
            self.embedded_results.add(unquote(urlsplit(value).path))
        if value.startswith(("/studies/", "/downloads/", "/results/")):
            self.study_links.add(value)


def redirects(dist):
    """Reuse applicable relocation records for retained destinations."""
    records = json.loads((ROOT / "docs/.assets/relocations.json").read_text())
    # Keep the original MkDocs API landing URL alongside the new overview.
    api_landing = dist / "API/index.html"
    api_landing.parent.mkdir(exist_ok=True)
    api_landing.write_text(
        "<!doctype html><html data-particula-redirect><head>"
        '<meta name="robots" content="noindex">'
        f'<meta http-equiv="refresh" content="0;url={BASE}api/">'
        "<title>API reference</title></head><body>"
        f'<a href="{BASE}api/">Open API reference</a></body></html>'
    )
    destinations = {}
    fragments = {}
    routes = local_routes()
    for old, new in records["moves"].items():
        if (
            old == new
            or not new.startswith("docs/")
            or not old.endswith((".md", ".py", ".ipynb"))
        ):
            continue
        target = route(new)
        if target not in routes:
            continue
        alias = route(old)
        if alias == target:
            continue
        if alias in destinations and destinations[alias] != target:
            raise ValueError(f"Conflicting redirect destinations for {alias}")
        destinations[alias] = target
    for key, value in records["fragments"].items():
        old, fragment = key.split("#", 1)
        page, anchor = value.split("#", 1)
        mapping = fragments.setdefault(route(old), {})
        destination = BASE + route(page) + "/#" + anchor
        if fragment in mapping and mapping[fragment] != destination:
            raise ValueError(f"Conflicting redirect fragments for {key}")
        mapping[fragment] = destination
    for alias, target in destinations.items():
        destination = BASE + target + "/"
        output = dist / alias / "index.html"
        if (
            output.exists()
            and "data-particula-redirect" not in output.read_text()
        ):
            raise ValueError(f"Redirect collision: {alias}")
        output.parent.mkdir(parents=True, exist_ok=True)
        mapping = fragments.get(alias, {})
        output.write_text(
            "<!doctype html><html data-particula-redirect><head>"
            '<meta name="robots" content="noindex">'
            "<title>Documentation moved</title>"
            f'<link rel="canonical" href="{destination}"></head><body>'
            f'<a href="{destination}">Open the current guide</a>'
            f"<script>const map={json.dumps(mapping)};"
            "location.replace(map[decodeURIComponent(location.hash.slice(1))]"
            f"||{json.dumps(destination)}+location.hash)</script></body></html>"
        )
    return 1 + len(destinations)


def _link_target(dist, page, path):
    """Resolve a local URL path against the site root or its referring page."""
    if path.startswith("/"):
        target = dist / unquote(path.removeprefix(BASE))
    elif path:
        target = (page.parent / unquote(path)).resolve()
    else:
        return page
    return target / "index.html" if target.is_dir() else target


def check_rendered_links(dist, pages):
    """Check local link targets, assets, and fragments in built HTML."""
    errors = []
    verified = set()
    for page, parsed in pages.items():
        for href in parsed.links:
            if href in verified:
                continue
            url = urlsplit(href)
            if url.scheme or url.netloc:
                if url.netloc == "uncscode.github.io" and (
                    url.path == "/particula"
                    or url.path.startswith("/particula/")
                ):
                    errors.append(
                        f"Old site URL: {href} in {page.relative_to(dist)}"
                    )
                if url.netloc != urlsplit(PUBLISHED).netloc:
                    continue
            target = _link_target(dist, page, url.path)
            if not target.exists():
                errors.append(
                    f"Missing target {href} in {page.relative_to(dist)}"
                )
            elif (
                url.fragment
                and target.suffix == ".html"
                and unquote(url.fragment) not in pages[target].ids
            ):
                errors.append(
                    f"Missing anchor {href} in {page.relative_to(dist)}"
                )
            elif url.path.startswith("/"):
                # Shared navigation repeats on every page. Only successful
                # root-relative targets (including the fragment) are reusable.
                verified.add(href)
    return errors


def check_study_catalog(dist, pages):
    """Count rendered catalog keys and canonical sidebar homes by identity."""
    errors = []
    catalog = docs_studies.StudyCatalog.load(ROOT, docs_topics.load(ROOT))
    home = dist / "studies/index.html"
    expected = [route(r["source"]) for r in catalog.studies]
    expected.append(route(docs_studies.SCRIPT_INDEX))
    if home not in pages or Counter(pages[home].study_homes) != Counter(
        expected
    ):
        errors.append("Each study must appear once in the primary Studies menu")
    script_index = dist / "studies/scripts/index.html"
    if script_index not in pages or Counter(
        pages[script_index].executions
    ) != Counter(list(registry())):
        errors.append(
            "Script catalog must contain every execution key exactly once"
        )
    return errors


def check_inventory(dist, pages):
    """Validate complete page, fragment, and source-download coverage."""
    errors = []
    for page_route in local_routes():
        if not (dist / page_route / "index.html").exists():
            errors.append(f"Missing inventoried page {page_route}")
    records = json.loads((ROOT / "docs/.assets/relocations.json").read_text())
    for old, destination in records["fragments"].items():
        source, anchor = destination.split("#", 1)
        target = dist / route(source) / "index.html"
        if target not in pages or anchor not in pages[target].ids:
            errors.append(f"Missing relocated anchor {old} -> {destination}")
    errors.extend(check_study_catalog(dist, pages))
    for key, config in registry().items():
        page = pages.get(dist / route(config["source"]) / "index.html")
        for suffix in ["py", "zip"] if config.get("inputs") else ["py"]:
            path = f"downloads/{key}.{suffix}"
            if not (dist / path).is_file():
                errors.append(f"Missing study download {path}")
            if not page or BASE + path not in page.downloads:
                errors.append(f"Missing download link for {path}")
    if any(".trash" in p.relative_to(dist).parts for p in dist.rglob("*")):
        errors.append("Archived files leaked into the published site")
    return errors


def check_llms_index(dist):
    """Check the published LLM index and its targets without network access."""
    index = dist / "llms.txt"
    if not index.is_file():
        return ["Missing published llms.txt"]
    text = index.read_text()
    errors = []
    if text != (SITE / "public/llms.txt").read_text():
        errors.append("Published llms.txt differs from its maintained source")
    links = re.findall(r"\[[^\]\n]+\]\(([^)\s]+)\)", text)
    if not text.startswith("# Particula\n") or not links:
        errors.append(
            "llms.txt needs a project heading and documentation links"
        )
    raw = "https://raw.githubusercontent.com/uncscode/particula/main/"
    for href in links:
        if href.startswith(raw):
            root, relative = ROOT, href.removeprefix(raw)
        elif href.startswith(PUBLISHED):
            root, relative = dist, href.removeprefix(PUBLISHED)
        else:
            errors.append(f"Unsupported llms.txt target or revision: {href}")
            continue
        target = (root / unquote(urlsplit(relative).path)).resolve()
        if not target.is_relative_to(root.resolve()):
            errors.append(f"llms.txt target escapes its root: {href}")
            continue
        if href.startswith(PUBLISHED) and target.is_dir():
            target /= "index.html"
        if ".trash" in target.parts or not target.is_file():
            errors.append(f"Missing or archived llms.txt target: {href}")
    return errors


def check_api_modules(dist, pages, modules):
    """Check individual pages, module navigation and the full-text download."""
    errors = []
    api = dist / "API/particula"
    landing = pages.get(api / "index.html")
    links = set(landing.links) if landing else set()
    reference = api / "llms.txt"
    for module in modules:
        if not (dist / module / "index.html").is_file():
            errors.append(f"Missing API module {module}")
        if landing and module != "API/particula" and f"/{module}/" not in links:
            errors.append(f"Missing module link on API page: {module}")
    if not reference.is_file():
        return [*errors, "Missing full-text API reference"]
    text = reference.read_text()
    if not re.search(r"^## particula\.", text, re.M):
        return [*errors, "Full-text API reference lacks member documentation"]
    inline = set(re.findall(r"^# ([\w.]+)\n\n\*module\*$", text, re.M))
    for module in modules:
        name = module.removeprefix("API/").replace("/", ".")
        if name not in inline:
            errors.append(f"Missing full-text API module {name}")
    return errors


def check_searchable_studies(urls, study_routes):
    """Each canonical study has exactly one actual Pagefind entry."""
    errors = []
    indexed = Counter(
        unquote(urlsplit(url).path).removeprefix(BASE).strip("/")
        for url in urls
    )
    for study in study_routes:
        if indexed[study] != 1:
            errors.append(f"Expected one searchable entry for {study}")
    return errors


def check_sitemaps(dist):
    """Keep the sitemap index and page locations on the published origin."""
    errors = []
    urls = []
    if not (dist / "sitemap-index.xml").is_file():
        errors.append("Missing sitemap index")
    for sitemap in dist.glob("sitemap-*.xml"):
        for loc in re.findall(r"<loc>(.*?)</loc>", sitemap.read_text()):
            if not loc.startswith(PUBLISHED):
                errors.append(f"Unexpected sitemap origin: {loc}")
            urls.append(loc)
    return urls, errors


def check_discovery(dist, pages, study_routes=()):
    """Inspect actual search fragments and sitemap URLs for retired content."""
    errors = []
    fragments = list((dist / "pagefind").rglob("*.pf_fragment"))
    if not fragments:
        errors.append("Missing Pagefind search fragments")
    urls = []
    for fragment in fragments:
        data = gzip.decompress(fragment.read_bytes())
        prefix = b"pagefind_dcd"
        if not data.startswith(prefix):
            errors.append(f"Unknown search fragment format: {fragment.name}")
            continue
        urls.append(json.loads(data[len(prefix) :])["url"])
    errors.extend(check_searchable_studies(urls, study_routes))
    sitemap_urls, sitemap_errors = check_sitemaps(dist)
    errors.extend(sitemap_errors)
    urls.extend(sitemap_urls)
    for url in urls:
        path = unquote(urlsplit(url).path).removeprefix(BASE).lstrip("/")
        if path.endswith(".xml"):
            continue
        target = dist / path / "index.html"
        if ".trash" in Path(path).parts:
            errors.append(f"Archive indexed in search/sitemap: {url}")
        elif target not in pages:
            errors.append(f"Unknown page indexed in search/sitemap: {url}")
        elif pages[target].is_redirect:
            errors.append(f"Redirect indexed in search/sitemap: {url}")
    return sorted(set(errors))


def preserve_fragment_aliases(dist):
    """Keep unambiguous MkDocs heading IDs alongside Starlight heading IDs."""
    records = json.loads((ROOT / "docs/.assets/relocations.json").read_text())
    for destination in set(records["fragments"].values()):
        source, anchor = destination.split("#", 1)
        target = dist / route(source) / "index.html"
        if not target.exists():
            continue
        text = target.read_text()
        ids = Links(text).ids
        if anchor in ids:
            continue
        matches = [
            value
            for value in ids
            if re.sub("-+", "-", value).strip("-") == anchor
        ]
        if len(matches) == 1:
            pattern = (
                r'(<h[1-6]\b[^>]*\bid="' + re.escape(matches[0]) + r'"[^>]*>)'
            )
            text = re.sub(
                pattern,
                lambda m,
                anchor=anchor: f'<span id="{html.escape(anchor)}"></span>'
                + m[0],
                text,
                count=1,
            )
            target.write_text(text)


def preserve_api_anchors(dist, inventory):
    """Place old module and docstring anchors beside their current sections.

    Missing symbols are errors, never silently redirected to a page heading.
    MkDocs' nested docstring headings resolve to their owning symbol section.
    """
    errors = []
    for page, anchors in inventory.items():
        target = dist / page
        if not target.is_file():
            errors.append(f"Missing legacy API page {page}")
            continue
        text = target.read_text()
        ids = Links(text).ids
        module = page.removeprefix("API/").removesuffix("/index.html")
        module = module.replace("/", ".")
        for anchor in anchors:
            if anchor in ids:
                continue
            owner = anchor.split("--", 1)[0]
            if owner == module:
                pattern = r"(<h1\b[^>]*>)"
            elif "--" in anchor and owner in ids:
                pattern = r'(<[^>]+\bid="' + re.escape(owner) + r'"[^>]*>)'
            else:
                errors.append(f"Missing legacy API symbol {page}#{anchor}")
                continue
            text, count = re.subn(
                pattern,
                lambda match, anchor=anchor: (
                    f'<span id="{html.escape(anchor, quote=True)}"></span>'
                    + match[0]
                ),
                text,
                count=1,
            )
            if count:
                ids.add(anchor)
            else:
                errors.append(f"Missing API anchor target {page}#{anchor}")
        target.write_text(text)
    return errors


def prepare_not_found(dist):
    """Keep the error page usable when a hashed stylesheet is unavailable."""
    not_found = dist / "404.html"
    page = not_found.read_text().replace(
        PUBLISHED + "404/", PUBLISHED + "404.html"
    )
    head, end, body = page.partition("</head>")

    class Stylesheets(HTMLParser):
        """Read Astro-generated stylesheet tags in document order."""

        def handle_starttag(self, tag, attrs):
            """Embed screen CSS in place, preserving the cascade."""
            nonlocal head
            if tag != "link":
                return
            link = dict(attrs)
            if link.get("rel") != "stylesheet" or link.get("media") == "print":
                return
            href = link.get("href", "")
            if not re.fullmatch(r"/_astro/[\w.-]+\.css", href):
                raise ValueError(f"Unexpected 404 stylesheet path: {href}")
            css = (dist / href[1:]).read_text()
            # Relative assets would resolve against the missing page's URL.
            for url in re.findall(r"url\(([^)]+)\)", css, re.I):
                if not url.strip(" \"'").startswith(
                    ("/", "data:", "#", "https:")
                ):
                    raise ValueError("Relative asset URL in 404 stylesheet")
            if "</style" in css.lower():
                raise ValueError("Unexpected closing tag in 404 stylesheet")
            media = html.escape(link.get("media", "all"))
            head = head.replace(
                self.get_starttag_text(),
                f'<style media="{media}">{css}</style>',
                1,
            )

    Stylesheets().feed(head)
    not_found.write_text(head + end + body)


def _parse_page(path):
    """Read rendered HTML in the worker and return its link inventory."""
    return path, Links(path.read_text())


def _study_inputs(dist, links, study_runs):
    """Map registered sources and published results to referring articles."""
    inputs = {}
    homes = {key: home for home, runs in study_runs.items() for key in runs}
    for key, config in registry().items():
        source = config["source"]
        if not source.startswith("docs/studies/") or not source.endswith(".py"):
            continue
        urls = [
            f"/{route(source)}",
            f"/downloads/{key}.py",
            f"/downloads/{key}.zip",
        ]
        if key in homes:
            urls.append(f"/{homes[key]}")
        # Only index files present in both the checkout and the built site.
        # Deleted files and unknown result bundles still trigger a full run.
        results = SITE / "results" / key
        files = [
            file
            for file in results.glob("*")
            if file.is_file() and (dist / "results" / key / file.name).is_file()
        ]
        urls.extend(f"/results/{key}/{file.name}" for file in files)
        readers = sorted(set().union(*(links.get(url, ()) for url in urls)))
        inputs[source] = readers
        for file in files:
            inputs[f"website/results/{key}/{file.name}"] = readers
    return inputs


def theory_inputs(dist, pages, sections, study_runs):
    """Index direct book inputs and the studies linked from each article."""
    routes = set(sections.values())
    inputs = {}
    for page in PAGES:
        if page.startswith("theory/"):
            path = f"/{route(page)}/"
            inputs[f"docs/{page}"] = [path] if path in routes else []
    links = defaultdict(set)
    embedded = set()
    for path in sorted(routes):
        article = pages.get(dist / path.strip("/") / "index.html")
        if article is None:
            continue  # The full site inventory reports missing pages.
        embedded.update(article.embedded_results)
        figures = {
            unquote(urlsplit(link).path)
            for link in article.links
            if link.startswith("/images/")
        }
        for figure in sorted(figures):
            inputs.setdefault("docs" + figure, []).append(path)
        for link in article.study_links:
            links[unquote(urlsplit(link).path).rstrip("/")].add(path)
    inputs.update(_study_inputs(dist, links, study_runs))
    for page in PAGES:
        if page.startswith("studies/") and (
            readers := links.get(f"/{route(page)}")
        ):
            inputs[f"docs/{page}"] = sorted(readers)
    # A study figure displayed in a chapter is book content. Ordinary
    # links to a study or its downloads still select just the readers.
    for result in sorted(embedded):
        inputs[f"website{result}"] = sorted(routes)
    return inputs


def verify():
    """Verify routes, links, API coverage, and generated assets."""
    dist = SITE / "dist"
    prepare_not_found(dist)
    preserve_fragment_aliases(dist)
    api_anchors = legacy_api_pages()
    api_errors = preserve_api_anchors(dist, api_anchors)
    redirected = redirects(dist)
    # All HTML rewrites must finish before workers read the site. Reuse the
    # same bounded pool for both passes and preserve source order.
    with ProcessPoolExecutor(max_workers=2) as pool:
        pages = dict(pool.map(_parse_page, dist.rglob("*.html"), chunksize=8))
        theory, issues = docs_theory.verify(
            ROOT,
            dist,
            {page: route(page) for page in PAGES},
            map_pages=pool.map,
        )
    errors = check_rendered_links(dist, pages)
    cname = dist / "CNAME"
    if (
        not cname.is_file()
        or cname.read_text().strip() != urlsplit(PUBLISHED).hostname
    ):
        errors.append("Published CNAME does not match the website domain")
    errors.extend(api_errors)
    errors.extend(check_inventory(dist, pages))
    errors.extend(issues)
    study_runs = {
        route(r["source"]): r["study"].get("runs", [])
        for r in docs_topics.load()["resources"]
        if "study" in r
    }
    errors.extend(check_discovery(dist, pages, study_runs.keys()))
    errors.extend(check_llms_index(dist))
    data = json.loads((SITE / ".cache/griffe.json").read_text())
    modules = []

    def walk(node, path):
        modules.append(path)
        for name, child in node.get("members", {}).items():
            if child.get("kind") == "module":
                walk(child, path + "/" + name)

    walk(data["particula"], "API/particula")
    errors.extend(check_api_modules(dist, pages, modules))
    if not (dist / "pagefind/pagefind.js").exists():
        errors.append("Missing Pagefind search index")
    report = {
        "html_pages": len(pages),
        "theory_sections": theory,
        "theory_inputs": theory_inputs(dist, pages, theory, study_runs),
        "api_modules": len(modules),
        "legacy_api_anchors": sum(map(len, api_anchors.values())),
        "redirects": redirected,
        "errors": sorted(set(errors)),
    }
    (SITE / ".cache/verification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    if errors:
        raise ValueError("\n".join(sorted(set(errors))[:60]))
    print(json.dumps({k: v for k, v in report.items() if k != "theory_inputs"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "verify"])
    args = parser.parse_args()
    prepare() if args.command == "prepare" else verify()
