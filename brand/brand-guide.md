# Particula visual identity

Let the science lead.

Particula is an open-source Python package for aerosol and cloud modeling.
Use the seven-dot particle population to identify the project. Use the
research question, the particles, and the measurements to illustrate a study.

## Choose a logo

| Use | Asset |
| --- | --- |
| Website header or a slide on a light surface | [Horizontal, light background](logos/horizontal-light.svg) |
| Website header or a slide on a dark surface | [Horizontal, dark background](logos/horizontal-dark.svg) |
| A small space where the project name is already visible | [Seven-dot symbol](logos/symbol.svg) |
| A square title slide or profile image | [Stacked wordmark](logos/stacked.svg) |
| Single-ink academic printing | [Monochrome wordmark](logos/monochrome.svg) |

Scale each SVG proportionally and leave at least one dot diameter of clear
space. The wordmarks contain Inter Bold outlines so the letters travel with
the file. The dot positions follow the [plotting mark](../particula/plotting/brand/dots.svg).

## Color and type

Use [colors.json](colors.json) for scripts and [design-tokens.css](design-tokens.css)
for CSS. Both expose the same named palette. On cloud white,
use forest for titles, scientific ink for prose and teal for actions. Dark mode uses
Starlight’s charcoal page and navigation surfaces with pale mint actions.
The featured carousel uses the page background. Scientific paper belongs
inside the literature study artwork.

The website serves Inter for prose and headings and IBM Plex Mono for code.
[Typography tokens](typography.css) define the font stacks and weights.
Set headings in semibold, with bold reserved for the wordmark and opening
headline. Keep mathematical notation in the existing MathJax typography.

Scientific series use teal, rust, indigo and berry. Pair color with marker
shape, line style or a direct label. The [figure style guide](../docs/guide/getting-started/figure-styles.md)
owns the plotting conventions. Choose a saved study figure when making a
scientific claim. Identify conceptual particle scenes as illustrations.

## Writing and templates

Use the [copy guide](copy-guide.md) for project names, calls to action,
scientific comparisons, figure captions, and search descriptions.

| Start from | Format and use |
| --- | --- |
| [Presentation title slide](templates/presentation/slides.html) | A single 16:9 title page with space for the research question, presenter, and meeting. |
| [TOC graphical abstract](templates/graphical-abstract/toc.svg) | A self-contained 3 × 3 inch SVG. The labeled water-uptake schematic illustrates the format. |

Open the title slide in a browser. Replace the bracketed prompts in a text
editor, then print to PDF at 100% with browser headers and footers disabled.
The title slide uses relative paths to the shared styles and logos. Keep the
`brand/` folder together when copying it to another project. Install Inter
locally for matching offline typography. System fonts
provide a fallback.

For a study graphical abstract, adapt the [editable SVG source](templates/graphical-abstract/toc.svg.in).
Update its title and accessible description along with the drawing. The
[literature TOC renderer](../scripts/render_literature_tocs.py) fills in the
seven-dot mark. The [TOC design reference](../plugins/particula-helper/references/toc-design.md)
covers the collection palette and labeling conventions.

To rebuild the sample after editing it, run this Python from the repository root.

```python
from pathlib import Path
from scripts.render_literature_tocs import render_svg

source = Path("brand/templates/graphical-abstract/toc.svg.in")
render_svg(source, source.with_suffix(""))
```

The [social preview](../docs/images/particula-social.png) uses the light
wordmark on scientific paper. Keep its 1200 × 630 canvas when replacing it.
