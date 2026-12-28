# Which EC labels would change the size comparison?

The larger particles more often carried an elemental carbon (EC) label on [all six flights](observations.md). Would that still hold for a more specific soot marker? **Two changed labels on RF21 could reverse the result.** In one reconstruction, 3 of 74 large particles and 2 of 135 small ones carry EC. If two of the three large particles fail a soot test, 1/74 falls below 2/135.

A prospective check would need to look for missed soot in small particles as well. Across the six collections, a design that requires complete agreement calls for **17 large EC-positive and 227 small EC-negative particles** under the count assumptions below. These are proposed measurements. We could not link individual spectra to the 2,865 particle records.

## How specific is the EC signal?

[Sharpe et al.](https://doi.org/10.1039/D5EA00127G) rapidly mapped particles at four X-ray energies. The signal at 285.4 eV responds to carbon double bonds. They compared its strength relative to carbon absorption with that of highly oriented pyrolytic graphite (HOPG). Regions above 0.35 of the graphite ratio count as EC. Spatial averaging can dilute small soot domains below threshold. Pattern noise at 285.4 eV can add apparent domains. [Supplementary Figure S4](https://www.rsc.org/suppdata/d5/ea/d5ea00127g/d5ea00127g1.pdf) shows the effect of the authors’ noise filter.

A [later study by Sharpe and colleagues](https://doi.org/10.1021/acs.analchem.6c04225) addresses another problem. Brown carbon can also absorb at 285.4 eV. They identify additional spectral information near 307 eV, outside the four mapping energies. We tested the overlap using their [fitted spectra, Figures S1–S37](https://doi.org/10.1021/acs.analchem.6c04225.s001). The specimens come from other sources. They cannot supply a DCOTSS error rate.

![Ten brown-carbon examples exceed the graphite-normalized cutoff. One also exceeds a second threshold near 307 eV. Five of six flights need at least five times as many checks of small negatives as of large positives.](../../../images/sharpe-stratosphere/labels.webp)

*Figure 6. A shows the three soot and 18 brown-carbon examples set aside from the first reading. Dashed lines show the 0.35 cutoff and a simple 307 eV prominence of 0.05. B shows a separate calculation on the DCOTSS counts. The bars give the allocation by original size and EC label for a test requiring no disagreements.*

Write $a,p,b$ for optical density at 278, 285.4 and 320 eV, respectively. For the fitted curves we used $(p-a)/(b-a)$ divided by the same ratio for HOPG (2.438). We also divided the excess at 307 eV above a straight line from 301 to 315 eV by $b-a$. This second score is a diagnostic of the plotted curves. The authors’ spectral fit already includes a 307 eV component. The score uses the same fitted curves, so it cannot independently validate the authors’ Soot Index.

We inspected Figures S1–6 and S25–30 first. The 285.4 eV test selected all five soot examples apart from the graphite standard, and five of six brown-carbon examples. A 307 eV score above 0.05 separated these groups. We then fixed the two cutoffs and read the remaining 25 panels.

- All three held soot examples and **10 of 18 brown-carbon examples** exceeded 0.35. Nine brown examples remained above it throughout a one-pixel reading perturbation.
- All three soot examples and **one brown example** exceeded both cutoffs. That exception, southern yellow pine burned under flaming conditions (BL-4), scored 0.564 and 0.093. Its prominence exceeded that of diesel soot (SL-7, 0.073).
- The three mixed examples exceeded both cutoffs. We kept them separate. We matched the tar-ball spectra by source description where the plot and Table S1 identifiers disagree. We excluded the Tivanski example (S37) because the table labels its source BC. Excluding all seven held tar balls counted as brown leaves 9 of 11 above 0.35.

## A background check on the flight spectra

Figure S5B of the DCOTSS supplement shows six mean spectra for 94 organic–inorganic particles without the potassium feature. The figure labels the population OCIN, a class without EC. We checked three possible readings of the EC rule against these curves, using the separate HOPG example for scale. The original calibration, image masks and processing code were unavailable.

| Flight | Raw peak / carbon step | Raw peak / post-edge | Corrected peak / carbon step |
| --- | ---: | ---: | ---: |
| RF15 | 0.776 | 0.310 | 0.160 |
| RF17 | 1.278 | 0.372 | 0.278 |
| RF18 | 1.519 | 0.353 | 0.162 |
| RF19 | 2.165 | 0.378 | 0.224 |
| RF21 | 1.401 | 0.350 | 0.170 |
| RF23 | 1.949 | 0.372 | 0.213 |

*Each column divides by the graphite ratio. The three numerators and denominators before normalization are $p/(b-a)$, $p/b$ and $(p-a)/(b-a)$. The [earlier mapping method](https://doi.org/10.5194/acp-16-14515-2016) describes the middle ratio. DCOTSS supplementary Equation 4 names total carbon absorption in the denominator. We used 285.4 eV from that equation and the mapping protocol. The adjacent prose also gives 288.5 eV, assigned to carboxyl groups in the protocol.*

Why examine means when the rule applies to pixels? If every contributing spectrum satisfies $p \leq 0.35\,H(b-a)$ for the same HOPG ratio $H$, the inequality survives averaging with common nonnegative weights. The first interpretation fails this check on all six means. Even the lowest perturbed score is 0.64. RF19 alone would need $H$ of at least 15.1 for that interpretation at the central readings. Subtracting the pre-edge from the peak brings every central reading below 0.35. Two can cross back under perturbation. The middle column sits near the threshold.

A segmented particle can contain rejected pixels, and a full spectral stack can differ from a rapid map. Either breaks the link to the means. These differences show why the pre-edge correction, graphite reference, masks and minimum domain size matter to replay. They do not establish an error in the original classifications. Figure S5A shows 21 other spectra with potassium. Neither panel links soot, potassium and size particle by particle.

## A test on the original records

Fix a laboratory reference rule on standards before reading the flight labels. It should distinguish soot from absorbing organic material across the relevant sizes, substrate backgrounds and X-ray doses. Give a blinded reader the spectra with particle identifiers, withholding original class and flight. Require registration to the original hosts and an explicit outcome for unreadable spectra. Full, independently calibrated spectral stacks are preferable to choosing a new threshold on the four map channels.

For each flight let $S,L$ count all sampled hosts in the 100–316 and 316–866 nm ranges. Let $e,t$ count their respective EC positives. Test the null that the reference-positive fraction in the large group is at most that in the small group. Only two kinds of disagreement help the null. Let $i$ be the number of large positives lost and $j$ the number of small negatives gained. Keeping the other two groups unchanged gives the null its best chance. At each $i$ it requires at least

$$
j_i=\max\left(0,\left\lceil\frac{(t-i)S}{L}\right\rceil-e\right).
$$

For the RF21 example above, a missed soot signal among small particles can matter even if every large label holds up. Keeping all three large positives requires six small positives to reach or exceed 3/74, since 5/135 falls short. That means finding four more among the 133 small negatives. If one large label fails, 4/135 already exceeds 2/74, so two missed signals suffice. These are the first two cases the sampling calculation must cover.

Draw $x$ of the $t$ large positives and $y$ of the $S-e$ small negatives independently and uniformly without replacement. The greatest probability under the null of finding **zero disagreements** is

$$
\max_{0\le i\le t}
\frac{\binom{t-i}{x}}{\binom{t}{x}}
\frac{\binom{S-e-j_i}{y}}{\binom{S-e}{y}}.
$$

Minimize $x+y$ subject to this probability being at most 0.05. Break ties toward smaller $x$. To conclude that all six samples show the ordering, require all six to pass. Under the global null at least one flight lacks the ordering, so the chance of passing all six is at most 0.05. This argument needs no independence between flights. It does require random sampling within each specified group. It provides no guarantee for selecting a subset of flights after a failed test.

### Budget before the original counts are known

We allowed three pixels at the class boundaries, eight at the organic volume fraction boundaries and no hidden EC in bars without a visible EC stripe. We required [integer counts consistent with both histograms](observations.md#what-happened-below-100-nm). For each flight we enclosed the feasible counts in the following ranges. Their endpoints need not occur together.

| Flight | Small hosts | Large hosts | Large positives | Check large positives | Check small negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF15 | 245–261 | 110–121 | 5 | 3 | 67 |
| RF17 | 656–750 | 112–169 | 20–33 | 4 | 34 |
| RF18 | 183–187 | 38–42 | 7 | 2 | 18 |
| RF19 | 428–476 | 71–100 | 23–36 | 3 | 16 |
| RF21 | 131–149 | 62–80 | 3 | 3 | 83 |
| RF23 | 242–252 | 49–54 | 19–20 | 2 | 9 |

At fixed $S$ and total positives $e+t$, the hardest case combines the largest $L$ with the smallest $t$. Increasing $L$ reduces the required $j_i$. At a fixed number of retained large positives, reducing $t$ decreases the fraction of disputed large positives. It increases $e$, leaving fewer adverse additions needed among fewer small negatives. We enumerated all $S$ and independently checked all $t$ values. The largest null probability across the six allocations is 0.0487. Dropping the organic volume constraint raises the budget from 244 to 258. Allowing four pixels as well raises it to 317.

Use the exact counts once available. In two feasible reconstructions that minimize and maximize the shaded counts, targeting the two groups costs **191 and 197** checks, respectively. Sampling uniformly within each flight with the same zero-disagreement criterion costs 570 and 628. These two examples illustrate the savings. They do not bound every possible allocation.

### When to decline this test

If the only decision is whether to retain a mass-weighted diameter for compact soot, the [alternative size allocations](optics.md#does-the-size-allocation-change-the-modeling-decision) lead to the same answer. The audit is more useful for testing whether the size ordering holds for a more specific chemical marker.

The zero-disagreement rule fails if just one of the three large positives on RF21 is disputed. Preselecting a rule that allows one disagreement per flight costs 360 checks in the conservative ranges. Allowing one in **each** audited group per flight costs 434. We summed the corresponding hypergeometric probabilities and repeated the optimization. With exactly one adverse label in each group of every flight, and independent sampling across flights, the one-per-flight rule passes all six with probability only 0.22 or 0.15 in the two exact examples. The one-per-group rule always passes that scenario. A failed test leaves the ordering unresolved.

These budgets count particles, while a microscope collects fields. If only preselected stacks survive or missing particles depend on the signal, the stated error control cannot be assumed. If the objective is absorption, neither a passing test nor a successful reclassification establishes the mass of a soot domain. Measure refractory black carbon mass and absorption on a matched population before applying the [compact optical comparison](optics.md).
