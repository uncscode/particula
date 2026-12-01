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

[Design tokens](design-tokens.css) supply the website colors. On cloud white,
use forest for titles, scientific ink for prose and teal for actions. Dark mode uses
Starlight’s charcoal page and navigation surfaces with pale mint actions.
In light mode, scientific paper frames the featured literature artwork.

The website serves Inter for prose and headings and IBM Plex Mono for code.
Set headings in semibold, with bold reserved for the wordmark and opening
headline. Keep mathematical notation in the existing MathJax typography.

Scientific series use teal, rust, indigo and berry. Pair color with marker
shape, line style or a direct label. The [figure style guide](../docs/guide/getting-started/figure-styles.md)
owns the plotting conventions. Choose a saved study figure when making a
scientific claim. Identify conceptual particle scenes as illustrations.

## Writing for readers and search

Name the process and observable. “Compare measured and modeled particle size
distributions” gives a reader a concrete task. Use action labels such as
“Run a first simulation.” Define an acronym at first mention when space allows.

Give a landing page a specific title and a one- or two-sentence description
of what readers can do there. For authored Markdown articles, put
`description` in YAML frontmatter. For a topic explorer page, edit that
topic’s description in [the registry](../website/topics.json).

The [social preview](../docs/images/particula-social.png) uses the light
wordmark on scientific paper. Keep its 1200 × 630 canvas when replacing it.
