"""Shared title, edition information and rights pages for print and EPUB."""

import os
from html import escape
from pathlib import Path

from lxml import html
from playwright.sync_api import sync_playwright

TITLE = "The Particula Handbook"
FRONT = {
    "cover": "Cover",
    "titlepage": "Title page",
    "copyright": "Copyright and citation",
}


def edition_label(edition):
    """Only the two published previews carry a preview label."""
    if edition in {"v0.1.0", "v0.1.1"}:
        return f"Preview edition {edition}"
    return f"Edition {edition}"


def edition_title(title, edition):
    """Keep PDF, EPUB and volume report titles consistent."""
    return f"{title} · {edition_label(edition)}"


def render_cover(edition, output):
    """Typeset the supplied artwork at twice the layout resolution."""
    source = Path(__file__).with_name("cover.html").resolve()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ.get("CHROMIUM_EXECUTABLE")
        )
        page = browser.new_page(
            viewport={"width": 840, "height": 1188}, device_scale_factor=2
        )
        page.goto(source.as_uri())
        page.locator(".edition").evaluate(
            "(el, label) => el.textContent = label",
            edition_label(edition).removesuffix(edition).upper() + edition,
        )
        page.evaluate("Promise.all([...document.images].map(i => i.decode()))")
        page.evaluate("document.fonts.ready")
        page.screenshot(path=output)
        browser.close()


def front_pages(edition, *, cover_scene=None):
    """Keep the repository notice intact and avoid invented publication data."""
    label = escape(edition_label(edition))
    scene = escape(
        cover_scene
        or "It depicts sea spray, clouds and planetary dust at different "
        "scales."
    )
    license_text = Path("license").read_text().strip()
    paragraphs = "".join(
        f"<p>{escape(p)}</p>" for p in license_text.split("\n\n")
    )
    return {
        "cover": html.fragment_fromstring(f"""
<div class="cover"><img src="cover.png"
 alt="{TITLE}. {label}. Sea spray arcs toward clouds
and a ringed planet."/></div>"""),
        "titlepage": html.fragment_fromstring(f"""
<div class="titlepage">
<h1>{TITLE}</h1>
<p class="byline">Particula contributors</p>
<p>{label}</p>
<div class="project">
<a href="https://particula.science/">
<img src="particula.svg" alt="Particula"/></a>
<p>Website · <a href="https://particula.science/">particula.science</a></p>
<p>GitHub · <a href="https://github.com/uncscode/particula">
github.com/uncscode/particula</a></p>
</div>
</div>"""),
        "copyright": html.fragment_fromstring(f"""
<div class="copyright">
<h1>Copyright and citation</h1>
<p>{label} · Particula contributors</p>
<h2>Suggested citation</h2>
<p>Particula contributors. <em>{TITLE}.</em>
{label}. <a href="https://particula.science/theory/">
https://particula.science/theory/</a></p>
<p>Cite the edition and the section number in the article heading.
For an unnumbered article, cite the edition and article title.
Roman numerals identify parts. Section numbers may change between editions.
For a specific result, also cite the original research in that section.</p>
<h2>Sources and credits</h2>
<p>The <a href="https://github.com/uncscode/particula">
Particula repository</a>
contains the Handbook sources. The online text may change between editions.
The offline editions include the expanded derivations.</p>
<p>The cover illustration was generated with OpenAI image generation.
{scene}
For figure and data credits, see the individual sections and
<em>Sources and permissions</em> at the back of the book.
Check the original sources for third-party reuse terms.</p>
<h2>Project license</h2>
<div class="license">{paragraphs}</div>
</div>"""),
    }
