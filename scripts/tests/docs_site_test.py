"""Exercise source-link translation and saved-output placement."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import docs_site as site  # noqa: E402


def test_theory_inputs_cover_shared_figures_and_index_pages(
    tmp_path, monkeypatch
):
    """A figure edit must exercise every numbered page that displays it."""
    monkeypatch.setattr(
        site,
        "PAGES",
        ["theory/index.md", "theory/a.md", "theory/b/index.md", "guide/c.md"],
    )
    monkeypatch.setattr(site, "registry", lambda: {})
    sections = {"1.1": "/theory/a/", "1.2": "/theory/b/"}
    article = site.Links(
        '<img src="/images/a%20b.svg#left"><img src="/images/a%20b.svg">'
        '<a href="/guide/c/">Guide</a>'
    )
    pages = {
        tmp_path / "theory/a/index.html": article,
        tmp_path / "theory/b/index.html": article,
    }
    assert site.theory_inputs(tmp_path, pages, sections, {}) == {
        "docs/theory/index.md": [],
        "docs/theory/a.md": ["/theory/a/"],
        "docs/theory/b/index.md": ["/theory/b/"],
        "docs/images/a b.svg": ["/theory/a/", "/theory/b/"],
    }


def test_not_found_embeds_screen_styles_only(tmp_path):
    """Preserve style order and avoid fetching CSS at a missing URL."""
    assets = tmp_path / "_astro"
    assets.mkdir()
    css = 'body {background: url("/images/cloud.svg")}'
    (assets / "theme.abc.css").write_text(css)
    (assets / "mobile.xyz.css").write_text("nav {display: grid}")
    print_link = (
        '<link rel="stylesheet" media="print" href="/_astro/print.css">'
    )
    page = tmp_path / "404.html"
    page.write_text(
        f'<head><link rel="canonical" href="{site.PUBLISHED}404/">'
        '<link href="/_astro/theme.abc.css" rel="stylesheet">'
        f"{print_link}"
        '<link rel="stylesheet" href="/_astro/mobile.xyz.css" media="screen">'
        "</head><body>Page not found</body>"
    )
    site.prepare_not_found(tmp_path)
    result = page.read_text()
    assert f'href="{site.PUBLISHED}404.html"' in result
    assert f'<style media="all">{css}</style>{print_link}' in result
    assert '<style media="screen">nav {display: grid}</style>' in result
    assert "_astro/theme" not in result
    assert result.endswith("</head><body>Page not found</body>")
    site.prepare_not_found(tmp_path)
    assert page.read_text() == result


@pytest.mark.parametrize("css", ["a {background:url(../logo.svg)}", "</STYLE>"])
def test_not_found_rejects_styles_that_break_when_embedded(tmp_path, css):
    """Fail the build before changing URL resolution or closing a style early."""
    (tmp_path / "_astro").mkdir()
    (tmp_path / "_astro/theme.css").write_text(css)
    (tmp_path / "404.html").write_text(
        '<head><link rel="stylesheet" href="/_astro/theme.css"></head>'
    )
    with pytest.raises(ValueError, match="404 stylesheet"):
        site.prepare_not_found(tmp_path)


def test_links_use_base_for_complete_site():
    """All migrated links use the local base; fenced code stays untouched."""
    text = "[First run](getting-started/first-simulation.md)\n[Other](processes/wall-loss.md)\n```python\nprint('[x](fake.md)')\n```"
    result = site.rewrite_links(text, "docs/guide/index.md")
    assert "](/guide/getting-started/first-simulation/)" in result
    assert "[Other](/guide/processes/wall-loss/)" in result
    assert "print('[x](fake.md)')" in result


def test_link_rewriting_leaves_destination_checks_to_verification(monkeypatch):
    """Resolve local links without rebuilding the site inventory per link."""
    monkeypatch.setattr(site, "local_routes", lambda: pytest.fail("inventory"))
    result = site.rewrite_links(
        "[Home](../index.md#start) [New](new.md) [API](/API/particula/)",
        "docs/guide/index.md",
    )
    assert result == "[Home](/#start) [New](/guide/new/) [API](/API/particula/)"


def test_sized_figure_uses_bundled_path_and_site_url():
    """Keep the offline image path in examples and the width on the site."""
    figure = '<img src="../../images/demo/plot.svg" width="400" alt="Plot" />'
    example = f"```html\n{figure}\n```"
    text = f"{figure}\n\n{example}"
    source = "docs/theory/thermodynamics/demo.md"
    result = site.rewrite_links(text, source)
    assert result == text.replace("../../images/", "/images/", 1)
    assert site.rewrite_links(result, source) == result
    assert site.rewrite_links(text, "docs/guide/demo.md") == text


def test_guide_embeds_saved_figure_from_local_result_bundle():
    """The guide and runnable example share the published image asset."""
    result = site.rewrite_links(
        "![Calibration](../../../website/results/demo/figure-1.png)",
        "docs/guide/processes/demo.md",
    )
    assert result == "![Calibration](/results/demo/figure-1.png)"


def test_study_table_links_to_the_published_csv():
    """Keep a repo-relative source link and serve the CSV on the study site."""
    result = site.rewrite_links(
        "[Spectra](../../../../website/public/study-data/demo/spectra.csv)",
        "docs/studies/literature/demo/index.md",
    )
    assert result == "[Spectra](/study-data/demo/spectra.csv)"


def test_theory_template_works_in_a_new_topic(tmp_path, monkeypatch):
    """Copying the annotated source enables Theory tools on any new slug."""
    catalog = site.docs_studies.StudyCatalog.load(
        site.ROOT, site.docs_topics.load()
    )
    template = site.ROOT / "docs/contribute/templates/theory-section.md"
    page = "theory/example/new-question.md"
    target = tmp_path / "docs" / page
    target.parent.mkdir(parents=True)
    target.write_text(template.read_text().replace("0.0", "12.4"))
    monkeypatch.setattr(site, "ROOT", tmp_path)
    monkeypatch.setattr(site, "CONTENT", tmp_path / "prepared")
    site.prepare_article(page, catalog)
    text = (site.CONTENT / page).read_text()
    assert "theorySection: true" in text
    assert "slug: theory/example/new-question" in text
    assert 'id="theory-12.4.1-eq2"' in text
    assert "(#theory-12.4.1-eq2)" in text
    assert "(/images/size-measure/toc.svg)" in text
    assert "(/guide/data-model/#diameter-spectra)" in text
    assert "(/theory/properties/size-distributions/" in text


def test_archived_protocol_links_to_its_own_study(tmp_path, monkeypatch):
    """Direct visits must show the correction and the CPU report breadcrumb."""
    catalog = site.docs_studies.StudyCatalog.load(
        site.ROOT, site.docs_topics.load()
    )
    folder = "studies/validation/coagulation/native-sampling"
    page = f"{folder}/super-droplet-protocol.md"
    monkeypatch.setattr(site, "CONTENT", tmp_path)
    site.prepare_article(page, catalog)
    text = (tmp_path / page).read_text()
    assert "title: Archived super-droplet comparison protocol" in text
    assert "The Brownian design is superseded" in text
    assert f"(/{folder}/super-droplet/#brownian-correction)" in text
    path = text.split("</nav>", 1)[0]
    assert f'href="/{folder}/super-droplet/"' in path
    assert "scalable_coagulation" not in path


def test_figures_are_visible_and_stdout_is_escaped():
    """Figures are visible and stdout is escaped."""
    result = site.output_markdown(
        [{"image": "plot.png"}, {"text": "<script>bad()</script>"}],
        "/results/demo",
        "Example",
    )
    assert '<img src="/results/demo/plot.png"' in result
    assert "&lt;script&gt;" in result
    assert "<details>" not in result


@pytest.mark.parametrize("replotted", [False, True])
def test_stale_results_are_separated_from_current_code(
    tmp_path, monkeypatch, replotted
):
    """Stale results retain original execution timing, including after replot."""
    source = tmp_path / "docs/example.py"
    source.parent.mkdir()
    source.write_text("# %%\nx = 3\n")
    run = tmp_path / "run"
    run.mkdir()
    (run / "source.py").write_text("x = 2\n")
    manifest = {
        "device": "CPU",
        "executed_at": "2026-11-13",
        "revision": "abc123456789",
        "elapsed_seconds": 46.779719744983595,
        "outputs": [[{"text": "2"}]],
    }
    if replotted:
        manifest.update(
            rendered_at="2026-11-16",
            render_revision="def123456789",
            render_elapsed_seconds=0.25,
        )
    monkeypatch.setattr(site, "ROOT", tmp_path)
    monkeypatch.setattr(site, "SITE", tmp_path / "website")
    monkeypatch.setattr(site, "CONTENT", tmp_path / "content")
    monkeypatch.setattr(site, "bundle", lambda _: (run, manifest))
    monkeypatch.setattr(site, "result_state", lambda *_: "stale")
    site.render_example("demo", {"source": "docs/example.py", "title": "Demo"})
    page = (tmp_path / "content/example.md").read_text()
    assert "refresh needed" in page
    assert "Script runtime: **46.78 s**" in page
    assert "0.25 s" not in page
    assert (
        page.index("x = 3")
        < page.index("Previous run outputs")
        < page.index('class="result-output"')
    )


@pytest.mark.parametrize("state", ["current", "stale", "missing"])
def test_invocation_results_precede_closure(tmp_path, monkeypatch, state):
    """Keep code outputs attached and final evidence before interpretation."""
    source = tmp_path / "docs/example.py"
    source.parent.mkdir()
    source.write_text(
        "# %% [markdown]\n# Opening question\n"
        "# %%\nx = 3\n"
        "# %% [markdown]\n# Explain the next stage\n"
        "# %%\ndef run():\n    return x\n"
        "# %% [markdown]\n# Interpret the figure\n"
        "# %% [markdown]\n# Next investigation\n"
    )
    run = tmp_path / "run"
    run.mkdir()
    manifest = {
        "device": "CPU",
        "executed_at": "2026-11-15",
        "revision": "abc123456789",
        "outputs": [
            [{"text": "first-stage-output"}],
            [],
            [{"image": "final-figure.png"}],
        ],
    }
    monkeypatch.setattr(site, "ROOT", tmp_path)
    monkeypatch.setattr(site, "SITE", tmp_path / "website")
    monkeypatch.setattr(site, "CONTENT", tmp_path / "content")
    monkeypatch.setattr(
        site,
        "bundle",
        lambda _: (None, None) if state == "missing" else (run, manifest),
    )
    monkeypatch.setattr(site, "result_state", lambda *_: state)
    site.render_example(
        "demo",
        {
            "source": "docs/example.py",
            "title": "Demo",
            "invoke": "run()",
            "device": "cpu",
            "policy": "cpu",
        },
    )
    page = (tmp_path / "content/example.md").read_text()
    assert (
        page.index("def run()")
        < page.index("Explicit cpu invocation")
        < page.index("Interpret the figure")
        < page.index("Next investigation")
    )
    if state == "current":
        assert (
            page.index("x = 3")
            < page.index("first-stage-output")
            < page.index("Explain the next stage")
        )
        assert (
            page.index("Explicit cpu invocation")
            < page.index("final-figure.png")
            < page.index("Interpret the figure")
        )
    elif state == "stale":
        assert (
            page.index("Next investigation")
            < page.index("Previous run outputs")
            < page.index("final-figure.png")
        )
    else:
        assert "final-figure.png" not in page
        assert "Awaiting saved results" in page


def test_route_preserves_case_and_underscores():
    """Route preserves case and underscores."""
    assert (
        site.route("docs/API/particula/particle_data.md")
        == "API/particula/particle_data"
    )
    assert site.route("docs/guide/index.md") == "guide"
    assert site.route("docs/guide/searchindex.md") == "guide/searchindex"


def test_download_bundle_runs_with_declared_helpers(tmp_path, monkeypatch):
    """Downloaded helpers remain importable without the repository on sys.path."""
    import subprocess
    import zipfile

    helper = tmp_path / "helpers/fixture.py"
    helper.parent.mkdir()
    helper.write_text("VALUE = 42\n")
    monkeypatch.setattr(site, "ROOT", tmp_path)
    monkeypatch.setattr(site, "SITE", tmp_path / "website")
    links = site.example_downloads(
        "demo",
        {"inputs": ["helpers/fixture.py"], "device": "cpu"},
        "from helpers.fixture import VALUE\nprint(VALUE)\n",
    )
    assert links.count('data-example-key="demo"') == 2
    assert 'data-example-format="py"' in links
    assert 'data-example-format="zip"' in links
    assert "demo.zip" in links
    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(
        tmp_path / "website/public/downloads/demo.zip"
    ) as archive:
        archive.extractall(extracted)  # noqa: S202 -- generated local test archive
    result = subprocess.run(  # noqa: S603 -- fixed generated test script
        [sys.executable, "example.py"],
        cwd=extracted,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "42"


def test_progress_updates_collapse_without_hiding_scientific_results():
    """One closed disclosure collects stream updates but not scientific text."""
    progress = (
        "Executing Runnable:   9%|▉ | 9289/100000 [00:21<03:35, 421.32it/s]"
    )
    result = site.output_markdown(
        [
            {"text": "Starting simulation\n\r" + progress + "\r"},
            {"text": "\x1b[32m" + progress + "\x1b[0m\nMass conserved: True\n"},
            {"image": "plot.png"},
        ],
        "/results/demo",
        "Example",
    )
    assert result.count("<summary>Execution progress</summary>") == 1
    before, folded = result.split('<details class="execution-progress"')
    assert "Mass conserved: True" in before
    assert "<img " in before
    assert "Executing Runnable" not in before
    assert "Executing Runnable" in folded
    assert " open" not in folded
    assert "\x1b" not in result
    assert "&lt;03:35" in folded


def test_same_site_absolute_links_are_validated_locally(tmp_path):
    """An absolute published URL cannot hide a missing local page or anchor."""
    page = tmp_path / "index.html"
    target = tmp_path / "guide/index.html"
    target.parent.mkdir()
    target.write_text('<h1 id="known">Guide</h1>')
    page.write_text(
        '<a href="https://particula.science/missing/">Missing</a>'
        '<a href="https://particula.science/guide/#lost">Lost</a>'
        '<a href="https://particula.science/guide/#known">Good</a>'
    )
    pages = {p: site.Links(p.read_text()) for p in (page, target)}
    errors = site.check_rendered_links(tmp_path, pages)
    assert len(errors) == 2
    assert any("Missing target" in error for error in errors)
    assert any("Missing anchor" in error for error in errors)


def test_repeated_links_preserve_page_and_fragment_errors(tmp_path):
    """Shared navigation may repeat, but relative links depend on the page."""
    pages = {}
    for name in ("first", "second"):
        page = tmp_path / name / "index.html"
        page.parent.mkdir()
        page.write_text(
            '<a href="/first/#ok">Home</a><a href="/first/#lost">Bad</a>'
            '<a href="#ok">Local</a><img src="plot.png">'
        )
        pages[page] = site.Links(page.read_text())
    pages[tmp_path / "first/index.html"].ids.add("ok")
    (tmp_path / "first/plot.png").touch()
    assert site.check_rendered_links(tmp_path, pages) == [
        "Missing anchor /first/#lost in first/index.html",
        "Missing anchor /first/#lost in second/index.html",
        "Missing anchor #ok in second/index.html",
        "Missing target plot.png in second/index.html",
    ]


def test_old_host_and_mounted_assets_cannot_silently_pass(tmp_path):
    """Catch old project links while allowing sibling GitHub Pages sites."""
    page = tmp_path / "index.html"
    links = site.Links(
        '<a href="https://uncscode.github.io/particula/guide/">Guide</a>'
        '<a href="https://uncscode.github.io/another-project/">Other</a>'
        '<iframe src="/particula/study-data/movie.html"></iframe>'
    )
    errors = site.check_rendered_links(tmp_path, {page: links})
    assert len(errors) == 2
    assert any("Old site URL" in error for error in errors)
    assert any("Missing target /particula/" in error for error in errors)


def test_search_and_sitemaps_reject_redirect_and_archive_pages(tmp_path):
    """Inspect compressed search contents, not just index-file existence."""
    import gzip
    import json

    search = tmp_path / "pagefind/fragment"
    search.mkdir(parents=True)
    for key, url in enumerate(("/old/", "/.trash/hidden/")):
        (search / f"{key}.pf_fragment").write_bytes(
            gzip.compress(b"pagefind_dcd" + json.dumps({"url": url}).encode())
        )
    target = tmp_path / "old/index.html"
    target.parent.mkdir()
    target.write_text("<html data-particula-redirect></html>")
    (tmp_path / "sitemap-0.xml").write_text(
        "<urlset><url><loc>https://particula.science/old/</loc>"
        "</url><url><loc>https://example.org/old/</loc></url></urlset>"
    )
    errors = site.check_discovery(
        tmp_path, {target: site.Links(target.read_text())}
    )
    assert any("Unexpected sitemap origin" in error for error in errors)
    assert any("Archive indexed" in error for error in errors)
    assert any("Redirect indexed" in error for error in errors)


def test_legacy_api_members_extend_only_documented_existing_exports():
    """Concrete-only docs remain visible without inventing removed APIs."""
    node = {
        "exports": ["Public"],
        "members": {"Public": {}, "Concrete": {}, "Unrelated": {}},
    }
    data = {"particula": {"members": {"example": node}}}
    site.preserve_api_members(
        data,
        {
            "API/particula/example/index.html": [
                "particula.example.Concrete.method",
                "particula.example.Removed",
            ],
        },
    )
    assert node["exports"] == ["Concrete", "Public"]


def test_legacy_api_anchors_preserve_sections_and_reject_missing_symbols(
    tmp_path,
):
    """Module/prose aliases work; missing actual API documentation fails."""
    page = "API/particula/example/index.html"
    target = tmp_path / page
    target.parent.mkdir(parents=True)
    target.write_text(
        '<h1>Example</h1><h2 id="particula.example.run">run()</h2>'
    )
    anchors = [
        "particula.example",
        "particula.example.run",
        "particula.example.run--parameters",
        "particula.example.Removed",
    ]
    errors = site.preserve_api_anchors(tmp_path, {page: anchors})
    assert len(errors) == 1 and "Removed" in errors[0]
    text = target.read_text()
    assert set(anchors[:-1]) <= site.Links(text).ids
    assert text.index('id="particula.example.run--parameters"') < text.index(
        '<h2 id="particula.example.run"'
    )
    site.preserve_api_anchors(tmp_path, {page: anchors})
    assert target.read_text() == text


def test_example_links_open_illustrated_page(monkeypatch):
    """A tutorial link should expose figures and its separate download links."""
    monkeypatch.setattr(
        site,
        "registry",
        lambda: {
            "example": {"source": "docs/examples/gpu/prepared/example.py"}
        },
    )
    result = site.rewrite_links(
        "[Tutorial](prepared/example.py)", "docs/examples/gpu/index.md"
    )
    assert result == "[Tutorial](/examples/gpu/prepared/example/)"
    assert "downloads" not in result


def test_bundle_preserves_explicit_data_destination(tmp_path, monkeypatch):
    """Standalone data viewers receive the same paths as refresh kernels."""
    import zipfile

    source = tmp_path / "docs/data/results.json"
    source.parent.mkdir(parents=True)
    source.write_text('{"qualified": true}')
    monkeypatch.setattr(site, "ROOT", tmp_path)
    monkeypatch.setattr(site, "SITE", tmp_path / "website")
    site.example_downloads(
        "data",
        {
            "inputs": ["docs/data/results.json"],
            "input_destinations": {"docs/data/results.json": "results.json"},
        },
        "print('viewer')",
    )
    with zipfile.ZipFile(
        tmp_path / "website/public/downloads/data.zip"
    ) as archive:
        assert archive.read("results.json") == source.read_bytes()
        assert "docs/data/results.json" not in archive.namelist()


def test_llms_index_distinguishes_module_pages_from_full_text():
    """Keep both API choices visible before a client downloads the file."""
    index = (site.SITE / "public/llms.txt").read_text()
    api = "https://particula.science/API/particula/"
    assert f"[Browse API modules]({api})" in index
    assert f"[Full-text API reference]({api}llms.txt)" in index


def test_api_modules_check_navigation_and_inline_reference(tmp_path):
    """The generated module inventory must be browsable and readable inline."""
    modules = ["API/particula", "API/particula/aerosol"]
    api = tmp_path / "API/particula"
    (api / "aerosol").mkdir(parents=True)
    landing = api / "index.html"
    landing.write_text('<a href="/API/particula/aerosol/">aerosol</a>')
    pages = {landing: site.Links(landing.read_text())}
    (api / "aerosol/index.html").write_text("<h1>particula.aerosol</h1>")
    reference = api / "llms.txt"
    package = "# particula\n\n*module*\n\n## particula.run\n\nRun a model.\n"
    reference.write_text(
        package + "\n# particula.aerosol\n\n*module*\n\nAerosol state.\n"
    )
    assert site.check_api_modules(tmp_path, pages, modules) == []

    reference.write_text("[aerosol](/API/particula/aerosol/)\n")
    errors = site.check_api_modules(tmp_path, pages, modules)
    assert any("lacks member documentation" in error for error in errors)
    reference.write_text(package)
    pages[landing] = site.Links("<h1>particula</h1>")
    errors = site.check_api_modules(tmp_path, pages, modules)
    assert "Missing full-text API module particula.aerosol" in errors
    assert any("Missing module link" in error for error in errors)


def test_llms_index_checks_published_file_and_repository_targets(
    tmp_path, monkeypatch
):
    """Missing publication, renamed sources and wrong revisions fail offline."""
    root = tmp_path / "repo"
    public = root / "website/public"
    public.mkdir(parents=True)
    dist = root / "website/dist"
    dist.mkdir()
    monkeypatch.setattr(site, "ROOT", root)
    monkeypatch.setattr(site, "SITE", root / "website")
    assert site.check_llms_index(dist) == ["Missing published llms.txt"]
    guide = root / "docs/guide.md"
    guide.parent.mkdir()
    guide.write_text("# Guide\n")
    api = dist / "api/index.html"
    api.parent.mkdir()
    api.write_text("<h1>API</h1>")
    text = (
        "# Particula\n\n"
        "- [Guide](https://raw.githubusercontent.com/uncscode/particula/"
        "main/docs/guide.md)\n"
        "- [API](https://particula.science/api/)\n"
    )
    source = public / "llms.txt"
    published = dist / "llms.txt"
    source.write_text(text)
    published.write_text(text)
    assert site.check_llms_index(dist) == []
    guide.unlink()
    assert any("Missing or archived" in e for e in site.check_llms_index(dist))
    guide.write_text("# Guide\n")
    api.unlink()
    assert any("/api/" in e for e in site.check_llms_index(dist))
    api.write_text("<h1>API</h1>")
    published.write_text(text.replace("main/", "old-release/"))
    errors = site.check_llms_index(dist)
    assert any("differs" in e for e in errors)
    assert any("revision" in e for e in errors)


def test_llms_index_rejects_empty_and_escaping_targets(tmp_path, monkeypatch):
    """A present but useless index or an escaping file is not valid."""
    public = tmp_path / "public"
    public.mkdir()
    dist = tmp_path / "dist"
    dist.mkdir()
    monkeypatch.setattr(site, "ROOT", tmp_path)
    monkeypatch.setattr(site, "SITE", tmp_path)
    for text, expected in (
        ("# Particula\n", "heading and documentation links"),
        (
            "# Particula\n[Escape](https://raw.githubusercontent.com/"
            "uncscode/particula/main/../outside.md)\n",
            "escapes",
        ),
    ):
        (public / "llms.txt").write_text(text)
        (dist / "llms.txt").write_text(text)
        assert any(expected in e for e in site.check_llms_index(dist))


@pytest.mark.parametrize(
    "name", ["gpu-prepared-forcing", "gpu-prepared-cyclic-chamber"]
)
def test_download_launches_with_bundled_spectrum_and_style(name, tmp_path):
    """The standalone launcher loads the reporting assets from its own ZIP."""
    import json
    import subprocess
    import zipfile

    config = json.loads((site.ROOT / "website/examples.json").read_text())[name]
    archive = tmp_path / "download.zip"
    probe = """from pathlib import Path
import inspect
import sys
import particula
from particula import plotting
from particula.particles import get_number_per_decade
from matplotlib import pyplot as plt
import numpy as np

assert __name__ == "__main__"
assert "--cuda" in sys.argv
for helper in (plotting.subplots, get_number_per_decade):
    assert Path(inspect.getfile(helper)).is_relative_to(Path.cwd())
np.testing.assert_allclose(get_number_per_decade([42], [1, 10]), [42])
with plt.style.context("particula.default"):
    fig, ax = plotting.subplots()
    fig.canvas.draw()
"""
    site.write_study_zip(archive, site.ROOT, config, probe)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(tmp_path)  # noqa: S202 -- locally generated ZIP
    subprocess.run(  # noqa: S603 -- locally generated study
        [sys.executable, "example.py", "--cuda"], cwd=tmp_path, check=True
    )


def test_registered_studies_select_all_referring_articles(
    tmp_path, monkeypatch
):
    """A saved result, download or study link can affect multiple articles."""
    source = "docs/studies/example.py"
    monkeypatch.setattr(site, "PAGES", [])
    monkeypatch.setattr(site, "SITE", tmp_path / "website")
    monkeypatch.setattr(
        site,
        "registry",
        lambda: {
            "example": {"source": source},
            "unlinked": {"source": "docs/studies/other.py"},
        },
    )
    dist = tmp_path / "dist"
    for root in (site.SITE, dist):
        results = root / "results/example"
        results.mkdir(parents=True)
        (results / "manifest.json").touch()
        (results / "figure-1-1.png").touch()
    (site.SITE / "results/example/obsolete.png").touch()
    menu = '<a data-study-home="studies/example" href="/studies/example/">Study</a>'
    pages = {
        dist / "a/index.html": site.Links(
            menu + '<a href="/studies/example/#top">Study</a>'
        ),
        dist / "b/index.html": site.Links(
            '<img src="/results/example/figure-1-1.png">'
        ),
        dist / "c/index.html": site.Links(
            '<a href="/downloads/example.zip">ZIP</a>'
        ),
    }
    pages[dist / "d/index.html"] = site.Links(menu)
    sections = {"1.1": "/a/", "1.2": "/b/", "1.3": "/c/", "1.4": "/d/"}
    inputs = site.theory_inputs(dist, pages, sections, {})
    assert inputs == {
        source: ["/a/", "/b/", "/c/"],
        "website/results/example/manifest.json": ["/a/", "/b/", "/c/"],
        # The image itself is embedded in the book. Its file gets every
        # page, including /d/ which only lists the study in the menu.
        "website/results/example/figure-1-1.png": ["/a/", "/b/", "/c/", "/d/"],
        "docs/studies/other.py": [],
    }


def test_study_home_selects_articles_for_every_run(tmp_path, monkeypatch):
    """An article can reference a study without linking to its calculations."""
    home = "studies/literature/example"
    runs = ["first", "second"]
    monkeypatch.setattr(site, "PAGES", [f"{home}/index.md"])
    monkeypatch.setattr(site, "SITE", tmp_path / "website")
    monkeypatch.setattr(
        site,
        "registry",
        lambda: {key: {"source": f"docs/{home}/{key}.py"} for key in runs},
    )
    dist = tmp_path / "dist"
    for root in (site.SITE, dist):
        results = root / "results/second"
        results.mkdir(parents=True)
        (results / "manifest.json").touch()
    # Collection links and secondary entries lack data-study-home.
    menu = (
        '<nav id="starlight__sidebar">'
        f'<a href="/{home}/">Collection</a>'
        f'<a href="/{home}/second/">Secondary entry</a></nav>'
    )
    pages = {
        dist / "a/index.html": site.Links(
            menu + f'<a href="/{home}/#data">Study</a>'
        ),
        dist / "b/index.html": site.Links(
            menu + f'<a href="/{home}/second/">Calculation</a>'
        ),
    }
    sections = {"1.1": "/a/", "1.2": "/b/"}
    inputs = site.theory_inputs(dist, pages, sections, {home: runs})
    assert inputs == {
        f"docs/{home}/index.md": ["/a/"],
        f"docs/{home}/first.py": ["/a/"],
        f"docs/{home}/second.py": ["/a/", "/b/"],
        "website/results/second/manifest.json": ["/a/", "/b/"],
    }


def test_viscosity_notice_follows_saved_execution(monkeypatch):
    """Warn on retained runs until the underlying simulation is refreshed."""
    monkeypatch.setattr(site, "BASE", "/preview/")
    monkeypatch.setattr(site, "_VISCOSITY_RUNS", {"old-law": ["chamber"]})
    manifest = {
        "example": "chamber",
        "revision": "old-law",
        "rendered_at": "2026-12-29",
        "render_revision": "new-plot",
    }
    title, kind = site.result_notice("current", manifest)
    assert kind == "caution" and "viscosity" in title
    assert "Rerun before comparing" in site.render_credit(manifest)
    assert "](/preview/guide/processes/condensation/" in site.render_credit(
        manifest
    )
    assert "refresh needed" in site.result_notice("stale", manifest)[0]
    for other in (
        dict(manifest, example="unrelated"),
        dict(manifest, revision="new-physics"),
    ):
        assert site.result_notice("current", other) == (
            "Matching saved results",
            "note",
        )
        assert "viscosity" not in site.render_credit(other)
