# Figure styles for papers and the web

Use Particula's Matplotlib style to give a size distribution, time series, or
contour map the same type sizes and color conventions. The
[executable gallery](../../studies/tutorials/figure_styles.py) includes
five rendered examples and a downloadable Python script. The curves and fields
in that gallery are illustrative.

For examples with scientific data, compare the [neutralizer and chamber measurements](../../studies/literature/nacl-scavenging/nacl_scavenging.py), the [GPU convergence panels](../../studies/validation/material-properties/process-references/qualification.md), and the [CCN retrieval contour maps](../processes/ccn-retrieval.md).

## Start with a paper-sized panel

In a [Python 3.12 or newer virtual environment](installation/index.md), install
the plotting extra. Particula 0.4.0 includes the paper preset and the SVG
export helper used for the study card below.

```bash
python -m pip install "particula[plot]>=0.4.0"
python -c "from matplotlib import style; style.use('particula.default'); style.use('particula.toc'); print('Both styles loaded')"
```

When the check prints `Both styles loaded`, run the example with the same
Python interpreter. The style context applies the paper preset to this figure
and restores your previous settings afterward. To use the preset throughout a
script, call `plt.style.use("particula.default")` once.

```python
import matplotlib.pyplot as plt
from particula import plotting

with plt.style.context("particula.default"):
    fig, ax = plotting.subplots(size="square")
    ax.plot([0, 1, 2], [100, 122, 138], label="Model")
    ax.set(xlabel="Time (min)", ylabel="Particle diameter (nm)")
    plotting.legend(ax)
    plotting.fit(fig)
    print("Finished width and height (inches)", fig.get_size_inches())
    fig.savefig("growth.png", dpi=300)
    fig.savefig("growth.pdf")
```

| Preset | Data axes | Typical use |
| --- | --- | --- |
| `square` (default) | 3 × 3 in | Compact comparisons, spectra and image panels |
| `wide` | 5 × 3.5 in | Time series, broad distributions and multiple curves |

Both sizes describe the rectangle inside the axes. For a grid,
`plotting.subplots(2, 2)` gives each panel the chosen dimensions. Call
`plotting.fit(fig)` after adding labels, legends and colorbars, and again after
changing them. The canvas expands to fit. Read its finished width before
selecting a journal column. Scaling the entire figure in a manuscript scales
the printed type as well. Use full-canvas export to preserve the dimensions.

## Lines, legends and fields

The line cycle pairs teal, rust, indigo and berry with solid, dashed,
dash-dot and dotted strokes. Use `plotting.COLORS["teal"]` to match a marker or
uncertainty band to a curve. Explicit line colors and dashes work as usual.
Ticks and legends use 12 pt, axis and colorbar labels 13 pt, and titles 14 pt.

`plotting.legend(ax)` measures the label block. A legend that fits within 40%
of panel width and 35% of panel height stays inside. A larger legend moves to
the right, with extra columns for a tall list. Use `placement="inside"` or
`placement="right"` to choose explicitly, for instance when points occupy the
default legend position.

| Quantity | Matplotlib recipe |
| --- | --- |
| Nonnegative amount | Pass `cmap=plotting.colormap("magnitude")` to `imshow`, `pcolormesh` or `contourf`. Light mint represents small values and deep teal represents large ones. Use `LogNorm` when equal ratios should span equal color intervals. |
| Signed deviation | Use `cmap=plotting.colormap("difference")` with `TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)`. The two sides progress from rust through neutral to teal. For a ratio, use a reference of one and choose meaningful bounds on both sides. |

Turn off the grid with `ax.grid(False)` for filled fields, label the colorbar
with the physical units, and set `aspect="auto"` on images when the panel
shape and the data aspect are independent. An equal data aspect imposes an
additional geometric constraint and must agree with the requested panel shape.

The gallery's full-brightness PNGs double as publication downloads. On the
website, switch between light and dark mode to compare the same file at full
and 80% opacity. The PDF recipe above retains vector lines and text.

![The square size-distribution plot in the light and dark website themes.](../../images/plotting/website-themes.webp)

## Square table-of-contents figures

Use `particula.toc` for study cards. The full canvas measures 3 × 3 inches
and exports as a self-contained SVG. The style sets the paper-yellow background,
dark lettering, teal and rust color cycle, and line and marker sizes.
Use a distinct shape, line pattern or direct label for each comparison.

```python
import matplotlib.pyplot as plt
from particula.plotting.toc import add_toc_logo, save_toc_svg

with plt.style.context("particula.toc"):
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [1, 3, 2], marker="o")
    ax.set(xlabel="Time (h)", ylabel="Particle count (cm⁻³)")
    add_toc_logo(fig, corner="top left")
    save_toc_svg(fig, "study-toc.svg", title="Particle count over time",
                 description="The count rises to a peak at one hour and falls by two hours.")
```

Place the Particula dots in an open `top left`, `top right`, `bottom left`, or
`bottom right` corner. The helper draws the official SVG dots as vector paths. Export the
full canvas and check the figure beside its title at two inches across.

### Regenerate a literature card

Each literature entry in `website/topics.json` records its editable `tocSource`
and the published `tocFigure`. Python renderers read the archived study data.
Vector templates keep the editable diagram beside the study and embed the
Particula dots at export. From the checkout root, render a single card or the
whole literature gallery with the plotting environment and pandas installed.

```bash
python -m scripts.render_literature_tocs manchester-soa
python -m scripts.render_literature_tocs
```
