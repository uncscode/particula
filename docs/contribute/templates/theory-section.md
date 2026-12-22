---
theorySection: true
theorySymbols:
  a: lower-edge@theory-0.0.1-p1
  b: upper-edge@theory-0.0.1-p1
  N: number-concentration@theory-0.0.1-p1
  i: bin-index@theory-0.0.1-p1
  n: number-spectrum@theory-0.0.1-p1
  x: decade-size@theory-0.0.1-p2
description: Compare two views of the same particles and use bin widths to recover the concentration between two diameters.
---

# 0.0 Why does the peak move?

<!-- Copy into docs/theory/<topic>/<slug>.md. Keep theorySection: true.
Replace 0.0 throughout, including IDs and links. Update theorySymbols with
the keys and definition anchors for your display math (see theory-style.md).
Choose what readers should explain, calculate and predict before drafting. Replace the description,
title, example, artwork, source locators and return links. The image paths
assume one topic folder. Keep the opening image's filename toc.svg, toc.png
or toc.webp. Give each illustration alt text that explains the comparison. -->

<a id="theory-0.0"></a>
<a id="theory-0.0-fig1"></a>
![The same sample peaks at 10 nm per unit diameter and 50 nm per decade. Both views show 300 particles per cubic centimetre between 20 and 80 nm.](../../images/size-measure/toc.svg)

<a id="theory-0.0-p1"></a>
How can a peak move from 10 to 50 nm while every particle stays the same size?
One curve shows concentration per nanometre of diameter. The other shows
concentration per decade, a tenfold increase in diameter. A fixed step in
decades covers more nanometres at larger diameters, so the larger sizes
gain height relative to the smaller ones. Between 20 and 80 nm, both curves
give 300 particles per cubic centimetre of the same synthetic air sample.

<!-- Pair the abstract above with a different visual below. Draw a GRINDE map
of relationships. Read one connection aloud and lead into the first question. -->

## Knowledge graph

<a id="theory-0.0-fig2"></a>
![Five particles on two rulers. The ringed particle stays in its bin when the ruler changes and switches bins when a boundary moves.](../../images/size-measure/graph.svg)

<a id="theory-0.0-p2"></a>
Find the ringed particle at 50 nm in this separate five-particle sample.
It stays between 40 and 80 nm on either ruler. Move the dividing edge from
40 to 60 nm and it crosses into the first bin. How can we tell from a plot
whether the population of a bin has changed?

<!-- Keep the result, units and assumptions visible with the proof shut.
Use a unique source ID and a short locator at each numbered citation. -->

<a id="theory-0.0.1"></a>
## 0.0.1 Read the area of a bin

<!-- When the equation completes a sentence, leave the lead-in in the
paragraph. Put only the anchor and self-link between the prose and math.
The site places the number at the right margin or just below a wide formula. -->

<a id="theory-0.0.1-p1"></a>
For bin $i$ with positive diameter edges
$a<b$ in the same units, multiply the **mean** density $\bar n_x$ in cm⁻³
per decade by the width in decades to recover the bin concentration $N_i$
in cm⁻³ [[1]](#bin-mean "Topping & Bane (2022) · pp. 23–24 · Bin integrals and finite widths.").
For a width of $\log_{10}(b/a)$ decades, this gives

<a id="theory-0.0.1-eq1"></a>
[Equation 0.0.1.1](#theory-0.0.1-eq1)

$$
N_i=\bar n_x\log_{10}(b/a).
$$

<!-- Preserve blank lines inside details. Give intermediate steps stable IDs.
A standalone group may have a short caption after the link, as below.
Use &= in aligned to center a shared equals column when it fits. The site
centers the whole display for independent columns or when space is tight. -->

<details class="theory-proof">
<summary>Show full derivation · From a mean to a concentration</summary>

<a id="theory-0.0.1-p2"></a>
Let $x(D)=\log_{10}(D/D_0)$ for diameter $D$ and a fixed positive reference
diameter $D_0$. The bin width is $\Delta x=x(b)-x(a)$. Subtract the two
logarithms and the reference cancels.

<a id="theory-0.0.1-eq2" tabindex="-1"></a>
[Equation 0.0.1.2](#theory-0.0.1-eq2) · Bin width and mean density

$$
\begin{aligned}
\Delta x &= \log_{10}(b/a), \\
\bar n_x &= \frac{1}{\Delta x}\int_{x(a)}^{x(b)} n_x(x)\,dx .
\end{aligned}
$$

<a id="theory-0.0.1-p3"></a>
Here $n_x$ is concentration per decade. Its integral is $N_i$.
Multiply the second line by $\Delta x$ and substitute the first line
to recover [Equation 0.0.1.1](#theory-0.0.1-eq1). If the edges coincide,
the width vanishes and the mean is undefined.

</details>

<a id="theory-0.0.1-p4"></a>
At the same mean density per decade, doubling the width in decades
doubles the bin concentration. What happens when we change the horizontal scale of a whole curve?

<!-- Carry the opening question into a quantitative figure. Explain its
axes, data and limitations. Link to the reproducible case and test a change. -->

<a id="theory-0.0.2"></a>
## 0.0.2 Compare the same interval on both scales

<!-- Give each figure its own paragraph. The site centers maps and plots,
including narrower images. Keep the caption separate. -->

<a id="theory-0.0.2-fig1"></a>
![The shaded area from 20 to 80 nm is 300 per cubic centimetre on each scale, although the two peaks occur at different diameters.](../../images/size-measure/spectrum.svg)

**Figure 0.0.2.1.** The shaded areas in the opening sample agree. Near 80 nm
a small logarithmic interval spans more nanometres than it does near 20 nm.
This change in width can shift the peak.

<!-- Stop numbering at the subsection. Use ### for a question within it. -->

### Which bin holds more particles?

<a id="theory-0.0.2-p1"></a>
Check the width factor separately with a flat density of 100 cm⁻³ per decade.
[Particula’s diameter spectra](../../guide/data-model/index.md#diameter-spectra)
use metres and m⁻³. Pass edges of $10^{-8},10^{-7},10^{-5}$ m and two
means of $10^8$ m⁻³ per decade to `get_bin_number_density`.

<!-- The site centers the table as a unit. Right-align numeric columns
with a trailing colon in the Markdown separator row. -->

| Diameter (nm) | Width (decades) | Bin concentration (cm⁻³) |
| --- | ---: | ---: |
| 10–100 | 1 | 100 |
| 100–10,000 | 2 | 200 |

The two outputs, $10^8$ and $2\times10^8$ m⁻³, already include the widths.
Applying the widths again gives 500 cm⁻³ instead of 300 cm⁻³.
[Try moving the dividing edge](../../theory/properties/size-distributions.md#theory-3.1.3-p12).

<!-- Close with the answer, its limit and the next question. Give each
source a destination and a descriptive return to every supported passage. -->

> Compare areas over matching physical intervals. A change in peak position
> alone cannot establish that particles grew.

How much of the total would we assign to each bin if we weighted particles
by their surface area?

## Sources

<a id="bin-mean"></a>
[1] David Topping and Michael Bane, eds. (2022). *Introduction to Aerosol
Modelling*. [ISBN 9781119625667](https://books.google.com/books?vid=ISBN9781119625667).
§1.3.2, pp. 23–24, Eqs. 1.13–16.
[Return to the bin mean](#theory-0.0.1-p1).
