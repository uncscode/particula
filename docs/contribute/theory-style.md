---
description: Write a numbered Theory section with consistent quantities, figures, notation, worked calculations and links to derivations.
---

# Scientific style for Theory sections

A reader should be able to close every derivation and still decide when a
result applies. Open the [live template](templates/theory-section.md) beside
[§3.1](../theory/properties/size-distributions.md) to see a short and a full
example. The [writing guide](Feature_Workflow/Details/Add_Theory.md) covers file
placement and navigation.

## Give the reader a task

Assume a scientist who knows basic calculus and units but may be new to
aerosol notation or Particula. State any further prerequisites and link to
the point where the reader can learn them. Draft three checks before writing.

| After reading, can someone… | Example from §3.1 |
| --- | --- |
| Explain the mechanism? | Explain why a change of coordinate can shift a peak. |
| Calculate a value with units? | Recover 300 cm⁻³ from the area between 20 and 80 nm. |
| Predict a changed case? | Predict which bin gains the ringed particle when the edge moves. |

Ask one concrete question in the opening. Answer it with a quantity, a
comparison and the condition that matters. Let a physical example carry
the argument across headings. Before a new symbol appears, say what the
reader needs to measure next. At the close, answer the opening question,
state one limit and pose the next question. Leave planned destinations
as plain text.

Use direct verbs and put the quantity next to the operation. “Divide the
bin concentration by its width in decades” tells the reader both what to
divide and which width to use. Read the short view aloud, then open each
proof and check that the next paragraph still follows. Edit for coherence,
continuity, clarity, concision and cadence, in that order.

## Notation registry

Read the symbol together with its qualifiers. For instance, $N(D)$ counts
particles below a threshold per air volume, while $N_i$ describes a bin.
Always state the volume basis and the diameter definition. Use SI at
Particula interfaces unless the documented input says otherwise. State
conversions to plotting units beside the example. In logarithms divide by
a positive reference in the same units and give the base.

| Symbol | Key | Meaning and convention |
| --- | --- | --- |
| `D` | `diameter` | Particle diameter (m). Qualify geometric, mobility or other equivalent diameter. $D_0$ is a reference diameter. |
| `r` | `radius` | Radius (m) for the same size definition, $r=D/2$. |
| `a` | `lower-edge` | Lower edge in the stated size coordinate. State endpoint inclusion. |
| `b` | `upper-edge` | Upper edge in the same coordinate, with $b>a$. |
| `i` | `bin-index` | Dimensionless bin index. |
| `N` | `number-concentration` | Number per air volume (m⁻³). Name the interval or cumulative threshold. |
| `n` | `number-spectrum` | Number concentration per unit coordinate. Subscript the coordinate. An overbar denotes a bin mean. |
| `q` | `size-coordinate` | Chosen size coordinate. State the units of its width. |
| `u` | `natural-log-size` | Natural logarithm of a size ratio. Report density per unit natural log. |
| `x` | `decade-size` | Base-ten logarithm of a size ratio. Report density per decade. |

This table is the build's shared registry. For each base symbol in display
math, put its key and defining paragraph address in the Markdown header.
Keep the definition itself in the prose. For example, the entry
`D: diameter@theory-3.1.1-p2` points to a paragraph about diameter. Keep
the same anchor after reordering. Use the template's full header as a model.

A symbol can mean something different in a different discipline. Give a
local meaning a descriptive key, for example `local-water-mixing-ratio`,
and explain the difference at its defining paragraph. Use the same rule
for a new symbol until its meaning is shared. Promote recurring meanings
to the table and revisit dependent pages. Map a source's alternate
notation explicitly when quoting a convention. Separate particle mass
(kg), mass per air volume (kg m⁻³) and mass fraction (kg kg⁻¹).

## Equations and evidence

Give each result one permanent address. Use `theory-3.1.1-eq2` for
Equation 3.1.1.2, `-fig2` for the second figure and `-p2` for the second
paragraph. Allocate the next unused number of each type and preserve
prior links. Keep assumptions, symbols, units and the governing result
visible. Inside **Show full derivation**, start with the premise and show
each substitution, change of limits, approximation and final check.

When a display completes a sentence, leave the lead-in in the preceding
paragraph and put the punctuation at the end of the formula. Give the
anchor and linked equation label their own paragraph immediately before
the display. For a standalone group of equations, you can add a short
caption after the link. The site places the linked number in parentheses
at the right margin, beside the formula where space permits and just below
it on narrow screens. Use `&=` in `aligned` for related steps. The site
centers a shared equals sign when it fits and otherwise centers the formula
as a whole. Tables are centered as a unit. Align numeric columns to the right.

Number the section and its scientific subsections, such as §3.1 and
§3.1.3. Use unnumbered third-level headings for shorter questions within
a subsection. Link to their heading anchors or to a numbered paragraph.

Cite a premise where it enters the reasoning. Give each source one number
in first-use order, a short note with the exact locator at each use, and
a full entry with a return link to every supported passage. Check the
original equation and any correction. Trace a Particula comparison both
from equation to implementation and back through the relevant tests,
example and citation records. Distinguish a model's origin, fitted
parameters and observations used to test it.

## Figures that work together

| Illustration | Design | Check |
| --- | --- | --- |
| Graphical abstract | Use the square 3 × 3 inch `particula.toc` canvas, paper background and 1.6 pt lines. Give the comparison room beside the title. | At 230 CSS pixels, can a reader name the comparison in three seconds? |
| Knowledge graph | Group a few pictograms around the main relationship. Use a ring to track one object, shared boundaries for a common interval, and equal areas only when an integral is conserved. Label a directional link with a verb. | Ask someone to explain two connections without the prose. If all they can do is recite a sequence, redraw the map. |
| Quantitative figure | Use `particula.default` with 3 × 3 or 5 × 3.5 inch data axes. Use 2 pt lines, 12 pt ticks and legends, 13 pt axis labels and 14 pt titles. | Recalculate a plotted point or area and compare it with the caption. |

Use the [figure presets](../guide/getting-started/figure-styles.md) and
DejaVu Sans for plots. Pair teal, rust, indigo and berry with different
strokes or shapes. A dot can represent a particle, a surrounding boundary
a phase, and repeated positions displacement. Distinguish a transfer across
a boundary from a change of scale. Give each glyph a stable meaning within
the chapter and explain it in text. Allow several paths through a GRINDE
map. Keep a process diagram separate.

Center each knowledge graph and plot in its column, including figures
narrower than the text. The opening illustration sits beside the abstract
on wide screens and is centered above it on phones.

Save editable originals and plotting code. Export self-contained SVG or a
300 dpi raster. Use a separate caption for what to notice and alt text
that conveys the comparison without color. Check grayscale, narrow and
wide layouts, light and dark themes, and print. Dark screens dim images
to 80% once. Text and print retain full contrast.

## Reproduce the example

Identify synthetic inputs, measurements and fitted values separately.
Record inputs, coordinate, units, exclusions, software revision, precision,
device and any seed. Predict a value independently before running the
implementation. Compare unrounded results with justified relative and
absolute tolerances, including an absolute tolerance near zero. Round only
for display and avoid implying more precision than the inputs support.

For example, a density of 100 cm⁻³ per decade over two decades gives
200 cm⁻³. Start with that product, convert to SI and compare with the
[bin calculation](../theory/properties/size-distributions.md#theory-3.1.3-p8).
Move an edge to test a different case. Explain what would fail if the
width were applied twice. Numerical agreement checks the calculation.
Physical validation needs independent observations or reference evidence.

## What the build checks

Run `npm --prefix website run build`, then `npm --prefix website run test:theory`
with Chromium available. The build checks the numbered structure, equation
and figure targets, disclosures, source links, selected private markers
and symbol declarations. The browser check exercises the built sections
at 360 and 1280 pixels. A reviewer still checks the scientific meaning of
definitions, nonstandard notation, citation support, legibility, originality,
privacy and the result of the independent calculation.
