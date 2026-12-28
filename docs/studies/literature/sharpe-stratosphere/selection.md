# Could larger footprints explain the EC pattern?

In the [six imaged collections](observations.md), larger particles more often carry an elemental carbon (EC) label. Per unit of estimated deposited area that ordering disappears. Depending on the flight and reconstruction, large particles have between **0.36 and 3.37 times** as many labels per unit area as small ones. The sign alone gives little evidence about where soot formed or how it mixed.

Could the extra area simply give a detector more chances to find a signal? A constant event rate per unit area comes close to the pooled size counts. A very specific version of this explanation, isolated marks placed uniformly on disks, predicts too many centroids near the edge. **Where detection is possible within the footprint changes the conclusion.** The [optical test](optics.md#does-the-size-allocation-change-the-modeling-decision) shows what changes if we use area to predict label counts.

## Count particles or count opportunities?

We used two possible reconstructions of whole particles in the published size bins. Both reproduce the class counts and organic volume fractions to the [specified tolerances](audit.md#budget-before-the-original-counts-are-known). One minimizes and the other maximizes the number assigned to shaded bins. We restricted the comparison to diameters from 100 to 866 nm. The same 135 EC labels remain in both reconstructions.

Imagine independent signals arriving at rate $\lambda$ per unit of exposure $A$. A host is positive if it has at least one signal, with probability $1-\exp(-\lambda A)$. We chose one rate in each flight so that expected positives sum to its reported total. We then predicted how many would fall at or above 316 nm. All flight data had been examined before this check.

| Exposure per host | Minimum shaded count | Maximum shaded count |
| --- | ---: | ---: |
| One opportunity per particle | 24.1 | 22.9 |
| Disk area proportional to $D^2$ | 63.9 | 60.0 |
| Volume proportional to $D^3$ | 84.3 | 79.5 |
| Deposited area from the dome model | 87.2 | 82.5 |
| Reconstructed large EC positives | 94 | 85 |

*The first four rows are expected counts. The last row uses Figure 3A and the supplement. The two columns are examples, not confidence limits on the plotted counts.*

The disk calculation treats the plotted diameter as a footprint width. The paper labels it a spherical-equivalent diameter $D$. Inverting [Supplementary Note 3](https://www.rsc.org/suppdata/d5/ea/d5ea00127g/d5ea00127g1.pdf) gives a footprint area of $\pi(D^3-h^3)/(3h)$ with dome height $h=100$ nm. We divided by the nominal 35 nm pixel area of 1,225 nm². This calculation assumes that model applies to each bin center. Actual masks and particle heights can differ.

Dividing the number of positives in each size group by the sum of its estimated footprint areas gives a second comparison. Large divided by small gives 0.99, 0.61, 3.24, 1.21, 0.49 and 1.76 in flight order in the first reconstruction. The second gives 1.03, 0.44, 3.37, 1.14, 0.36 and 1.87. These ratios describe labeled hosts per unit area. They can fall below one even at a common event rate because a host with multiple hits counts only once.

The close total in Figure 7A hides errors in opposite directions. In the maximum-shaded reconstruction the dome model predicts 27.8 large positives on RF17, about seven more than the reconstructed 21. On RF19 it predicts 25.3, nearly five fewer than the reconstructed 30. The errors partly cancel when we pool the flights.

To check the total in [`opportunities.csv`](data.md#download-the-tables), select `side=maximum` and `kind=cap`. Sum `expected` across the six flights to recover 82.5 against 85 reconstructed large positives. The row with `flight=0` already contains that total. The counts cannot distinguish real deposits arriving at a constant rate per area from a detection artifact with the same rate.

![Giving each particle the same chance of detection underpredicts the number of large positives. Weighting by footprint area brings the counts closer. Either set of example masks permits at least 69 isolated errors after excluding a 35 nm border.](../../../images/sharpe-stratosphere/footprint.webp)

*Figure 7. A shows the maximum-shaded reconstruction. Count and Area give predictions with one rate per particle or per unit of deposited area, respectively. Diamonds give counts inferred from the size bars. B compares limits from two collections of outlines with the minimum of 69 needed to erase the pattern on every flight. Lines connect tested border widths.*

## Use positions as a second check

Consider the hypothesis that **none of the six collections** retains a higher positive fraction at large sizes after removing spurious labels. For now suppose no small positives were missed. Leave all small positives intact and attribute every disputed label to the large group. This gives the hypothesis its best chance.

If $t$ of $L$ large and $e$ of $S$ small hosts are originally positive, at least $t-\lfloor eL/S\rfloor$ large positives must be spurious to eliminate the ordering. Over the feasible whole-particle counts we found minima of **5, 16, 7, 20, 2 and 19** in flight order, or **69** in total. We fixed each possible integer $t$ and checked feasibility of $(t-i)S\le eL$ for increasing losses $i$. Dropping the organic volume constraint gives 62, and also widening the class tolerances to four pixels gives 55.

Now give each spurious large positive one isolated patch. Place it independently and uniformly on a circular footprint. The expected fraction at normalized radii at or above $s$ is $1-s^2$. In [Figure 6 of the article](https://www.osti.gov/servlets/purl/3017296) only **one** of 136 marks reaches 0.8. If 69 came from this process, we would expect almost 25 in that tail alone.

Let $O_s$ be the observed tail count and $p_s$ the probability that a spurious patch exceeds that edge. We keep all 136 marks, assuming all 135 carriers appear plus one extra. For $m$ spurious large positives, the chance of seeing so few marks is at most

$$
\Pr\{\operatorname{Binomial}(m,p_s)\le O_s\}.
$$

Other carriers can only add marks. We retain $m$ when this probability exceeds $0.05/9$ at all nine interior edges. The factor of nine allows for examining all edges. It leaves the choice of the rival after seeing the data unaccounted for. Each large carrier missing from the histogram could hide one more disputed label. Moving one mark across 0.8 raises the circular limit from 16 to 21.

| Assumed location of one isolated spurious patch | Largest retained $m$ |
| --- | ---: |
| Whole circular footprint | 16 |
| Inner 90% of radius | 31 |
| Inner 85% | 55 |
| Inner 80% | 73 |
| Whole disk, groups of four sharing a radius | 45 |
| Whole disk, groups of eight sharing a radius | 81 |

*For usable radius fraction $\alpha$, $p_s=\max(0,1-(s/\alpha)^2)$. The grouped calculations use independent groups and one final partial group. Their members share a radial position, illustrating a loss of independence.*

Uniform, independent, isolated marks across whole disks admit too few disputed labels to erase all six signs. The 16 allowed fall short of both the main requirement of 69 and the looser requirement of 55. The conclusion need not survive edge censoring or dependence between particles. It cannot show that each sign is real. RF21 needs only two changes. Missed small positives weaken the argument further. With only 16 disputed large labels available, eliminating all six signs would require at least 180 missed small positives even using the broad, separately optimized count ranges. That is roughly one in eleven small hosts. The detection efficiency for small domains is unknown. We minimized the number of missed labels over allocations of the 16 disputed large labels across flights using the [count inequality](audit.md#a-test-on-the-original-records).

## What changes on actual outlines?

We estimated the masks of larger deposits in [Figure 3B](https://www.osti.gov/servlets/purl/3017296) and [Supplementary Figure S4B](https://www.rsc.org/suppdata/d5/ea/d5ea00127g/d5ea00127g1.pdf). For each outline we divided the distance of each colored pixel from the geometric center by the maximum such distance. A long projection or irregular edge can increase the denominator for the whole particle. We selected a mask with equal probability on each draw, then a uniform usable pixel within it.

| Source of example outlines | Masks | Whole mask | Exclude 35 nm at edge | Exclude 70 nm |
| --- | ---: | ---: | ---: | ---: |
| Figure 3B | 15 | 40 | 73 | 101 |
| Figure S4B after noise filtering | 20 | 47 | 87 | 131 |

*The last three columns give the largest retained number of isolated false labels. Edge exclusion leaves the original center and outer radius fixed. At 35 nm, weighting outlines by their full area changes 73 to 57 and 87 to 86.*

These illustrative outlines come from selected images and a collage. They do not give the distribution of shapes among the 135 carriers. Choosing only shapes with little area near the maximum radius could remove the conflict even without edge exclusion. Multiple patches can also bring the centroid toward the center. We checked whether multiple marks alone suffice on circular hosts. At mean arrival count $v=\lambda A$, the probability of exactly one mark given at least one is $v/(\exp(v)-1)$. Give every host with multiple marks a centered centroid. If **all** large labels came from the fitted dome-area process, the two reconstructions would still expect 76.7 and 68.8 single marks. Summing the independent, unequal tail probabilities by convolution gives a smallest lower-tail probability below $10^{-10}$ in both examples. This plug-in calculation uses the fitted rates. It does not cover arbitrary multiplicity or mask shape.

A signal that follows carbon thickness will favor the interior. For a shallow cap with signal density proportional to $1-r^2$ at fractional radius $r$, the tail probability is $(1-s^2)^2$. That raises the single-patch limit from 16 to 53. Weighting by the square of that thickness raises it to 128. Neither rule has been measured. Optical-density weighting can pull the centroid of an extended region inward as well. These tests distinguish particular spatial distributions of a signal. Its chemical origin remains unresolved.

A useful control would carry soot-free inorganic and brown-carbon standards through the same deposition, noise filtering and segmentation. Record the original mask, the distance to its edge, every accepted EC domain and the full spectra on a random subset. Compare both positive frequency per unit area and the offset tail on independent fields. If the controls reproduce both, the flight images alone would give little basis for assigning soot to the large hosts.

[Which labels would need remeasurement?](audit.md) · [What would a confirmed soot label tell us about absorption?](optics.md)
