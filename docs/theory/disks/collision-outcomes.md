---
theorySection: true
theorySymbols:
  m: local-starting-body-mass@theory-23.2-p1
  w: local-approach-speed@theory-23.2.1-p2
  n: local-bodies-per-volume@theory-23.2.1-p9
  σ: local-collision-cross-section@theory-23.2.1-p9
  R: local-encounter-rate-per-volume@theory-23.2.1-p9
  j: local-speed-group-index@theory-23.2.1-p10
  g: local-fraction-of-candidate-pairs@theory-23.2.1-p10
  p: local-sticking-probability-at-one-speed@theory-23.2.1-p10
  P: local-share-of-encounters@theory-23.2.1-p10
  E: local-encounter-count@theory-23.2.2-p2
  k: local-pieces-per-broken-pair@theory-23.2.2-p1
  N: local-body-count@theory-23.2.2-p2
  M: local-total-solid-mass@theory-23.2.2-p2
  a: local-aggregate-radius@theory-23.2.2-p14
  f: local-solid-filling-fraction@theory-23.2.1-p4
  ρ: local-solid-density@theory-23.2.2-p14
  π: local-circle-constant@theory-23.2.2-p14
description: Follow the solid mass through 100 collisions and see why the same number of bodies can remain whether nothing grew or most of the mass moved into larger bodies.
---

# 23.2 Sticking, bouncing and fragmentation

<a id="theory-23.2"></a>
<a id="theory-23.2-fig1"></a>
![Schematic of two porous dust aggregates of 14 equal constituent grains moving toward each other, with three possible outcomes. Sticking leaves one body, bouncing leaves two and breaking leaves seven unequal pieces. Dark and pale grains show which parent each grain came from. The same 28 grains appear each time. The piece sizes are one illustration, and the drawing gives no likelihoods.](../../images/collision-outcomes/toc.svg)

<a id="theory-23.2-p1"></a>
A dust *aggregate* is a clump of many small *constituent grains*, held together where they touch. Count each separate aggregate or loose grain as one *body*. Two batches each start with 200 bodies of the same mass $m$, so anything heavier than $m$ at the end has gained material. In each batch the bodies meet in 100 separate pairs, once per pair. Afterward both batches still hold 200 bodies and the same solid mass. In one batch nothing has grown. In the other, 60% of the mass now sits in bodies twice as heavy as before. How can the number of bodies be the same?

<a id="theory-23.2-p2"></a>
In the first batch every pair bounces. In the second, 60 pairs stick, 30 bounce and 10 break. Sticking removes 60 bodies. Each broken pair makes eight equal pieces, so the 10 breakups turn 20 bodies into 80 and add back exactly the 60 that sticking removed. We invented these outcomes to show what the final number of bodies can hide. (The sketch shows a less tidy breakup, into seven uneven pieces.) Only the mixed batch puts mass into heavier bodies.

## Knowledge graph

<a id="theory-23.2-fig2"></a>
<img src="../../images/collision-outcomes/map.svg" width="400" alt="Map of influences on dust growth. Aggregate structure sets the target area for encounters, changes gas drag and so impact speed, and may shift the outcomes, a dashed link that this section does not isolate. Impact speed affects how often pairs meet and how hard they hit. The encounters in a cloud have a rate and a mix of speeds, and outcomes say where the mass goes. Below, two invented batches are fixed at 100 encounters each and end with 200 bodies and equal total mass. After 100 bounces none of the mass is in larger bodies. After 60 sticking, 30 bouncing and 10 breaking encounters, 60% of it is. A return arrow from outcomes to structure applies only when products meet again in the cloud. Neither batch includes a second meeting.">

<a id="theory-23.2-p3"></a>
Aggregate structure includes how loosely the grains are packed and which grains touch. Start with packing. At the same mass, a looser body offers a wider target. It also responds differently to the gas, which can change its impact speed. The dashed arrow asks whether structure also changes the outcome of a collision. The experiments below leave that effect unresolved. Impact speed has two arrows of its own. At fixed abundance and target area, faster pairs meet more often, so they make up more of the mix. At fixed masses they also hit harder, which can change how an encounter ends.

<a id="theory-23.2-p4"></a>
The upper part describes a cloud, where the encounter rate and the mix of speeds can vary. The two bars at the bottom are the opening batches. There we fix the number of encounters at 100 and start from one structure, so only the outcomes differ. Bar width shows mass, and each label gives the number of bodies times the mass of one. The return arrow matters when products collide again, because their structure may have changed. Here each body meets just one partner.

<a id="theory-23.2-p5"></a>
The disk poses a harder case. Section 23.1 left us with a [pair 30 astronomical units (au) from the star](coupling-to-orbiting-gas.md#theory-23.1.2-p20), two solid spheres with radii of 1 mm and 1 cm. Their modeled inward drift speeds differ by 5.8 m s⁻¹. What happens if they touch? None of the experiments below tests this pair, but they show what we would need to know.

<a id="theory-23.2.1"></a>
## 23.2.1 Laboratory outcome maps

### Why does one pair stick and another break?

<a id="theory-23.2.1-p1"></a>
When two aggregates meet, attraction between their surfaces forms new contacts. They stick if the collision loses enough of its energy for those contacts to hold [[1]](#kothe "Kothe et al. (2013) · preprint p. 1, §1 · Inelastic collisions and van der Waals attraction let aggregates stick at low speed."). Grains can roll and contacts can part, and both use up energy [[2]](#birnstiel "Birnstiel (2024) · preprint p. 19, §3.4.1 · Contact breaking and rolling as the dominant low-energy processes, credited there to Dominik and Tielens (1997)."). If enough energy returns as rebound to part the few contacts where the two bodies touch, the pair bounces.

<a id="theory-23.2.1-p2"></a>
Breaking a strong aggregate can take much more energy than a rebound does, because contacts must fail *through* it, along every surface that separates one piece from another. Let two bodies of our starting mass $m$, in kg, approach at relative speed $w$, in m s⁻¹. In the frame of the pair’s center of mass, each approaches at $w/2$. Their combined kinetic energy is $mw^2/4$ joules. Doubling $w$ quadruples the available translational energy. How much reaches a particular contact depends on the impact geometry. The strength, number and arrangement of the contacts decide where one outcome gives way to the next.

<a id="theory-23.2.1-p3"></a>
Real collisions blur these three classes. A bounce can compact the region that was hit. When the masses are very unequal, the small body can erode the large one, or shatter and leave some of its material behind [[2]](#birnstiel "Birnstiel (2024) · preprint pp. 20–21, §§3.4.3–3.4.4 and Fig. 6 · Bouncing with compaction, erosion, and fragmentation with mass transfer."). We return to that case at the end.

### When did the silica aggregates stick or bounce?

<a id="theory-23.2.1-p4"></a>
Kothe and coauthors filmed collisions during four drop-tower runs of about nine seconds each. They shook the evacuated chamber during free fall, reducing or stopping the shaking partway through each run. They analyzed 42 collisions between individual aggregates [[1]](#kothe "Kothe et al. (2013) · preprint pp. 3–6, §§2.1–3.1 · Drop-tower setup, aggregate size, filling factor, collision count, speeds, masses and mass ratios."). The table includes the *filling factor* $f$, the fraction of an aggregate’s volume that is solid. The remaining fraction, $1-f$, is its *porosity*. This is the [void fraction of a collected grain](../grains/cosmic-dust.md#theory-22.1.2-p1) if we use the same outer boundary. Estimated masses here are in grams, as in the paper, and 1 g is $10^{-3}$ kg.

| What was tested | Range or value |
| --- | --- |
| Constituent grains | silica spheres 1.5 µm across or irregular silica grains 0.5–10 µm across |
| Aggregates | about 150 µm across |
| Mass of one aggregate | $3.0\times10^{-7}$ to $9.3\times10^{-6}$ g |
| Mass ratio within a pair | below 5 in more than 85% of cases |
| Projected relative speed | 2.3 to 16.6 cm s⁻¹ |
| Filling factor $f$ | 0.37, measured on one aggregate and assumed for the others |

<a id="theory-23.2.1-p5"></a>
Some pairs stuck and others bounced, and the two outcomes overlapped in speed. Sticking became less likely as speed rose [[1]](#kothe "Kothe et al. (2013) · preprint p. 9, Fig. 7, and p. 11, Fig. 9 · Overlapping outcomes and a gradual fall in sticking."). The camera recorded a two-dimensional projection of each track. Motion along the line of sight is missing, so apart from measurement error the projected speed is a lower bound on the full relative speed $w$. The researchers estimated masses from projected areas, assuming spheres and applying the same filling factor to each aggregate [[1]](#kothe "Kothe et al. (2013) · preprint pp. 5–6, §2.4 and Eq. 2 · Projected velocities and mass estimates from area."). The one scanned aggregate gave $f=0.37$, with a reported range of +0.06/−0.05 [[1]](#kothe "Kothe et al. (2013) · preprint p. 5, §2.2 · Filling factor from a scan of one aggregate."). A shift in that shared value moves every estimated mass together. It cancels in a ratio of two masses estimated with the same $f$. It need not cancel against an independently measured mass.

<a id="theory-23.2.1-p15"></a>
The authors then combined these results with earlier data for heavier aggregates and fitted a midpoint. By our count, about three quarters of the points in their Figure 7 come from that earlier work. At a given speed the midpoint is the mass of the smaller partner at which the fit puts sticking at 50%. In their preferred fit, this *fitted midpoint mass* scales approximately as the projected speed to the power −1.37 [[1]](#kothe "Kothe et al. (2013) · preprint pp. 9–11, Fig. 7, Eq. 3 and Table 2 · Fitted 50% line, pooled with earlier data."). Doubling the speed then moves the midpoint down to about 39% of its former mass. This is a shift in the midpoint, not a loss of material. Across the fitting methods they tried on the full sample, the exponent runs from −1.37 to −0.94, which puts the new midpoint at 39–52% of the old one. That spread reflects the choice of method and is not a statistical interval. The paper gives no uncertainties for the exponents.

<a id="theory-23.2.1-p16"></a>
How well does the fitted midpoint describe the observations? Read the same fitted line in reverse. For a given mass it gives a speed at which the fit predicts 50% sticking. The authors grouped collisions by the logarithm of the ratio of projected speed to this midpoint speed. We count about two dozen collisions in the two bins nearest the line, one on each side. Only about one third stuck [[1]](#kothe "Kothe et al. (2013) · preprint p. 11, Fig. 9 · Binned sticking near one third beside the fitted midpoint, in data pooled with earlier work."). So the line gives a trend, not measured even odds, and it marks no speed at which sticking stops.

<a id="theory-23.2.1-p6"></a>
The cameras caught only a small fraction of all collisions [[1]](#kothe "Kothe et al. (2013) · preprint p. 5, §2.4 · Only a small fraction of collisions observed, treated by the authors as a random but incomplete sample."). The 42 events describe what happened *when* an identified pair met. They cannot tell us how often pairs met. Nor was any of these collisions reported to break an aggregate. The line marked “fragmentation” on the authors' map comes from other experiments, near 1 m s⁻¹ [[1]](#kothe "Kothe et al. (2013) · preprint p. 2, §1, and p. 9, Fig. 7 · Fragmentation limit near 1 m/s taken from earlier work.").

<a id="theory-23.2.1-p7"></a>
A quoted “threshold speed” may mark the change from sticking to bouncing, or the change from net growth to net loss. The value also depends on the material, the size of the constituent grains and the structure. For ice it can depend on temperature too, so a silica result cannot stand in for ice [[2]](#birnstiel "Birnstiel (2024) · preprint p. 19, §§3.4–3.4.1 and Eq. 31 · Growth-to-loss speed that varies with material and grain size, and cold-ice contact forces comparable to silicate.").

### Why do fast pairs account for more encounters?

<a id="theory-23.2.1-p8"></a>
Suppose we knew the chance of sticking at each speed. Could we average it over all the pairs in a cloud? In our opening batches every pair met once. In a cloud, fast pairs meet more often.

<a id="theory-23.2.1-p9"></a>
Consider a dilute, well-mixed cloud of many equal bodies with uncorrelated positions. Let $n$ be their number per volume, in m⁻³. Each pair has a collision cross section $\sigma$, in m². It is the target area that the center of one body must hit to touch the other. Moving in a straight line at relative speed $w$, a body sweeps out a volume $\sigma w$ each second. This is the *encounter kernel*, in m³ s⁻¹. It describes one pair, however crowded the cloud. Multiply it by $n$, and one body meets partners at the rate $n\sigma w$, in s⁻¹. Let $R$ be the total encounter rate per volume, in m⁻³ s⁻¹, over all pairs and speeds. If all pairs have the same speed, $R=\tfrac12n^2\sigma w$. The half stops us from [counting each pair twice](../dynamics/coagulation-statistics.md#theory-5.2.1-p10). Here an encounter can end in a bounce as well as a merger or breakup. Double $n$ and the kernel stays the same, each body meets partners twice as often, and $R$ rises fourfold.

<a id="theory-23.2.1-p10"></a>
Now sort the *candidate pairs*, all those that could meet, into speed groups labelled $j$. A fraction $g_j$ of them approach at speed $w_j$, and a meeting at that speed sticks with probability $p_j$. If target areas differ, weight each group by abundance times cross section times speed. With a common cross section, each group supplies encounters in proportion to $g_jw_j$, its abundance times its speed. Let $P_\text{stick}$ be the expected share of *encounters* that stick, which is also the probability that an encounter picked at random sticks. Define $P_\text{bounce}$ and $P_\text{break}$ the same way, so the three add to one. Provided some pairs meet, we can find $P_\text{stick}$ by weighting each group that way [[2]](#birnstiel "Birnstiel (2024) · preprint p. 15, Eqs. 27–28 · Rate factor for one outcome as cross section times speed times probability, averaged over the speed distribution. Our sum over groups is the discrete form, divided by the total.").

<a id="theory-23.2.1-eq1"></a>
[Equation 23.2.1.1](#theory-23.2.1-eq1) · Share of encounters that stick

$$
P_\text{stick}=\frac{\sum_j g_j\,w_j\,p_j}{\sum_j g_j\,w_j}.
$$

<details class="theory-proof">
<summary>Show full derivation · Why faster pairs count for more</summary>

<a id="theory-23.2.1-p11"></a>
Let $R_j$ be the encounter rate per volume from group $j$. The group holds a fraction $g_j$ of the candidate pairs, so it contributes that fraction of $\tfrac12n^2$, multiplied by its kernel $\sigma w_j$. Multiply again by $p_j$ to keep only the encounters that stick.

<a id="theory-23.2.1-eq2" tabindex="-1"></a>
[Equation 23.2.1.2](#theory-23.2.1-eq2)

$$
\begin{aligned}
R_j &= \tfrac12\,n^2\sigma\,g_j\,w_j,\\
P_\text{stick} &= \frac{\sum_j R_j\,p_j}{\sum_j R_j}
=\frac{\tfrac12\,n^2\sigma\sum_j g_j\,w_j\,p_j}{\tfrac12\,n^2\sigma\sum_j g_j\,w_j}.
\end{aligned}
$$

<a id="theory-23.2.1-p12"></a>
The denominator is the total rate, $R=\sum_jR_j$. The common factor $\tfrac12n^2\sigma$ cancels, which leaves [Equation 23.2.1.1](#theory-23.2.1-eq1). If no pairs meet, $R$ is zero and the share is undefined. If the bodies differ in size, $\sigma$ differs between pairs and must stay inside both sums. Count each size pair once. For different sizes use the product of their number densities, and for like sizes use half the squared density. Within each size pair, use its own speed fractions.

</details>

<a id="theory-23.2.1-p13"></a>
Try an invented case. All pairs have the same target area. Half the candidate pairs approach at 2 cm s⁻¹ and always stick. Half approach at 10 cm s⁻¹ and always bounce. In the cloud the fast pairs meet five times as often, so only $1/(1+5)$, or 17%, of the encounters are expected to stick. Now set up 50 slow pairs and 50 fast pairs instead, and wait until each has met once. Exactly 50% stick. The pairs behave the same way in both cases, but the encounters were chosen differently.

<a id="theory-23.2.1-p14"></a>
The straight-line calculation counts one pass per pair. If the gas randomizes the paths, a bouncing pair can [wander back and touch again](../dynamics/coagulation-statistics.md#theory-5.2.6-p2). We can still weight by encounter rate, but must distinguish a single contact from the whole encounter. Where does the mass go once we know the outcome?

<a id="theory-23.2.2"></a>
## 23.2.2 Aggregate structure and fragment redistribution

### Where does the mass go?

<a id="theory-23.2.2-p1"></a>
Whatever a body’s structure, its solid has to go somewhere. So we follow the mass first and change the structure afterward. Return to the 200 bodies of mass $m$ in 100 prescribed pairs. Each pair meets once, whatever its speed, and the products do not meet again. A bounce leaves both masses unchanged. A broken pair makes $k>2$ equal pieces, counting the debris of both bodies. Every encounter begins with two bodies and a mass $2m$, so every outcome must return $2m$.

| Outcome | Bodies before → after | Change in count | Mass of each product |
| --- | ---: | ---: | ---: |
| Stick | 2 → 1 | −1 | $2m$ |
| Bounce | 2 → 2 | 0 | $m$ |
| Break into $k$ equal pieces | 2 → $k$ | $k-2$ | $2m/k$ |

<a id="theory-23.2.2-p2"></a>
Let $E_\text{stick}$, $E_\text{bounce}$ and $E_\text{break}$ be the actual numbers of encounters with each outcome in a batch. The same [rule for pair breakup](../dynamics/breakup-fragments.md#theory-5.5.1-p9) applies to raindrops, where two parents go and the pieces arrive. Add up the rows to find the final body count $N$ and total solid mass $M$.

<a id="theory-23.2.2-eq1"></a>
[Equation 23.2.2.1](#theory-23.2.2-eq1) · Bodies and mass after one encounter each

$$
\begin{aligned}
N &= E_\text{stick}+2E_\text{bounce}+k\,E_\text{break},\\
M &= 2m\left(E_\text{stick}+E_\text{bounce}+E_\text{break}\right).
\end{aligned}
$$

<a id="theory-23.2.2-p3"></a>
The second line closes for any mixture of outcomes. It checks our arithmetic and says nothing about growth. The first can mislead. Put in 60, 30 and 10 with $k=8$ and it gives $60+60+80=200$, the number we started with. The average mass per body is $200m/200=m$, also unchanged.

<a id="theory-23.2.2-p4"></a>
So sort the products by mass. In the mixed batch the 60 joined bodies hold $120m$, which is 60% of the total. The 60 survivors of bounces hold $60m$, or 30%. The 80 fragments make up 40% of the bodies but hold only $20m$, the last 10%. After 100 bounces, all of the mass is still in bodies of mass $m$.

<a id="theory-23.2.2-fig1"></a>
<img src="../../images/collision-outcomes/census.svg" width="400" alt="Paired bars compare share of bodies with share of mass after two invented batches of 100 encounters. Each batch ends with 200 bodies and total mass 200m. After 100 bounces, all bodies and all mass are at m. After 60 sticking, 30 bouncing and 10 breaking encounters, 60 bodies of 2m are 30% of the bodies and 60% of the mass, 60 of m are 30% of both, and 80 of m/4 are 40% of the bodies and 10% of the mass.">

<a id="theory-23.2.2-p5"></a>
**Figure 23.2.2.1.** Two constructed batches with the same final count and the same total mass. Here the colors distinguish shares of bodies and of mass. Compare the $2m$ rows. All bounces leave that row empty, while the mixed batch puts 30% of its bodies and 60% of its mass there. The gray dots label each mass class, one dot for each $m/4$, and appear even where the class is empty. The outcome counts are assumed, not measured.

<a id="theory-23.2.2-p23"></a>
In the mixed batch, 60% of the encounters stick and 60% of the mass ends above $m$. With these starting masses and single meetings, the two shares match exactly when no broken piece is heavier than $m$. Equal pieces always pass this test, because each has mass $2m/k$ and $k>2$. Uneven pieces such as $0.8m$, $0.7m$ and $0.5m$ pass it too.

<a id="theory-23.2.2-p24"></a>
A heavy remnant breaks the match. Let each of the 10 broken pairs leave one piece of $1.3m$ and seven of $0.1m$. The count depends on how many pieces there are, not on their sizes, so eight per breakup still gives 200 bodies. But the remnants add $13m$ to the $120m$ in joined bodies, so 66.5% of the mass lies above $m$ while only 60% of the encounters stuck. Mass above $m$ shows that material moved into heavier bodies, not how many pairs stuck.

### What changes in a cloud?

<a id="theory-23.2.2-p26"></a>
The two batches prescribe the outcome counts. In a cloud we would know, at best, the encounter-weighted probabilities, which give averages. Sample 100 disjoint first encounters from the two-speed cloud in Section 23.2.1 while its speed distribution stays steady, and we expect 17% of the mass in those encounters to end above $m$. Bodies that have not yet met anyone are outside this tally. For the 50 slow and 50 fast prescribed pairs, the share is exactly 50%.

<a id="theory-23.2.2-p8"></a>
We can average the count too. Suppose every breakup makes the same $k$ pieces, whatever the speed. Each merger removes one body and each breakup adds $k-2$, so the average change per encounter is $(k-2)P_\text{break}-P_\text{stick}$. With the mixed batch’s fractions and $k=8$, the expected change is zero. Even then, in 100 independent encounters the final count has a standard deviation of about 20 bodies around 200, as the derivation below shows.

<a id="theory-23.2.2-p27"></a>
Consider the instant the cloud starts to collide, when every body still has mass $m$. Multiply the mean change per encounter by the initial encounter rate per volume $R$. The expected rate of change of the number density $n$, counting all products, is $R\,[(k-2)P_\text{break}-P_\text{stick}]$ in m⁻³ s⁻¹. If faster breakups make more pieces, use the mean $k$ over the breakups that occur.

<a id="theory-23.2.2-p28"></a>
At that same instant, how fast does mass move above $m$? If no broken piece exceeds $m$, each merger moves $2m$ across the threshold and nothing else does. The transfer rate per volume is $2mR P_\text{stick}$ in kg m⁻³ s⁻¹. With the mixed batch’s probabilities and eight equal pieces this gives $1.2mR$ even as the expected count stays level. Once products collide again, we must include their encounters too. Even a rare breakup can add many bodies.

<details class="theory-proof">
<summary>Show full derivation · When sticking and breakup cancel in the count (Equation 23.2.2.2)</summary>

<a id="theory-23.2.2-p6"></a>
The batch starts with two bodies per encounter. Subtract that number from the first line of [Equation 23.2.2.1](#theory-23.2.2-eq1). The bounces cancel.

<a id="theory-23.2.2-eq2" tabindex="-1"></a>
[Equation 23.2.2.2](#theory-23.2.2-eq2)

$$
\begin{aligned}
\Delta N &= N-2\left(E_\text{stick}+E_\text{bounce}+E_\text{break}\right)\\
&= -E_\text{stick}+(k-2)\,E_\text{break}.
\end{aligned}
$$

<a id="theory-23.2.2-p7"></a>
The count is unchanged when $E_\text{stick}=(k-2)E_\text{break}$. For $k=8$ that means six sticking encounters for each breakup, as in our mixed batch. This holds for uneven pieces too, provided every breakup makes the same number $k$. The mass above $m$ follows a different rule. It is $2mE_\text{stick}$ plus the mass of any broken pieces heavier than $m$. If there are none, dividing by $M$ gives the share of encounters that stick.

<a id="theory-23.2.2-p25"></a>
Now let chance decide each outcome, with the mixed batch’s fractions as probabilities and $k=8$. For one first encounter the count changes by $-1$, $0$ or $+6$, and the mean change is $6\times0.10-0.60=0$. With zero mean the variance is the mean squared change, $0.60(1)+0.30(0)+0.10(36)=4.2$. For 100 independent first encounters the standard deviation is $\sqrt{100\times4.2}$, about 20 bodies. Ending with 185 would be no surprise. If $k$ varied from one breakup to the next around the same mean, the scatter would be larger. Our prescribed batch has none, because its totals are exactly 60, 30 and 10. Even so, its count can wander along the way. If all 60 mergers happen first, it falls to 140 before the breakups restore it to 200.

</details>

### What do the count and mean mass miss?

<a id="theory-23.2.2-p9"></a>
At fixed total mass, the mean mass per body falls only if the count rises. Try changing 20 bounces in the mixed batch to mergers. The same 80 light fragments remain, but now there are only 180 bodies. The mean *rises* to $200m/180\approx1.11m$. The share of mass above $m$ tells us how much of the *material* moved up.

<a id="theory-23.2.2-p22"></a>
Run this census to compare the two measures. Enter the numbers of mergers, bounces and breakups in that order, then the piece count or a tuple of piece masses in units of $m$. Each row must describe 100 encounters, with at least three pieces per broken pair. Use positive Python `Fraction` values that sum to two for a tuple, such as `(Fraction(4, 5), Fraction(7, 10), Fraction(1, 2))`. Each breakup in a row uses the same pieces. The last two columns count only bodies heavier than $0.3m$. The code uses only the standard library.

```python
from collections import Counter
from fractions import Fraction

detection_cutoff = Fraction(3, 10)  # bodies this light or lighter are missed

uneven = (Fraction(13, 10),) + (Fraction(1, 10),) * 7
batches = {
    "all bounce": (0, 100, 0, 8),
    "A, 8 pieces": (60, 30, 10, 8),
    "A, uneven": (60, 30, 10, uneven),
    "A, 4 pieces": (60, 30, 10, 4),
    "B, 8 pieces": (20, 50, 30, 8),
    "B, 4 pieces": (20, 50, 30, 4),
}

print("batch         bodies  mean  above m  seen  seen mass")
for name, (stick, bounce, break_up, pieces) in batches.items():
    events = (stick, bounce, break_up)
    if any(type(x) is not int or x < 0 for x in events) or sum(events) != 100:
        raise ValueError("Use nonnegative integer counts totaling 100 encounters")
    if type(pieces) is int and pieces >= 3:
        fragments = (Fraction(2, pieces),) * pieces
    elif isinstance(pieces, tuple) and len(pieces) >= 3:
        fragments = pieces
    else:
        raise ValueError("Supply a count or tuple of at least three pieces")
    if any(not isinstance(x, Fraction) or x <= 0 for x in fragments):
        raise ValueError("Use positive fractions for the fragment masses")
    if sum(fragments) != 2:
        raise ValueError("Fragments must contain both parents' mass")

    bodies = Counter()  # mass of one body -> number of bodies
    bodies[Fraction(2)] += stick
    bodies[Fraction(1)] += 2 * bounce
    for mass in fragments:
        bodies[mass] += break_up

    count = sum(bodies.values())
    total_mass = sum(mass * number for mass, number in bodies.items())
    if total_mass != 200:
        raise ArithmeticError("Products must conserve the initial 200 mass units")

    mass_above = sum(mass * number for mass, number in bodies.items() if mass > 1)
    seen = {mass: number for mass, number in bodies.items() if mass > detection_cutoff}
    seen_mass = sum(mass * number for mass, number in seen.items())
    print(
        f"{name:12s}  {count:6d}  {float(total_mass / count):4.2f}"
        f"  {float(mass_above / total_mass):7.1%}"
        f"  {sum(seen.values()):4d}  {float(seen_mass):9.1f}"
    )
```

<a id="theory-23.2.2-p10"></a>
The table rounds the printed values. An integer in the last input position gives the number of equal pieces. The tuple in “A, uneven” gives each piece’s mass in units of $m$. Mix A has 60 sticking, 30 bouncing and 10 breaking encounters. Mix B has 20, 50 and 30.

| Batch | Bodies | Mean mass ($m$) | Mass above $m$ | Bodies seen | Mass seen ($m$) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All bounce | 200 | 1.00 | 0% | 200 | 200 |
| A, 8 pieces | 200 | 1.00 | 60% | 120 | 180 |
| A, uneven | 200 | 1.00 | 66.5% | 130 | 193 |
| A, 4 pieces | 160 | 1.25 | 60% | 160 | 200 |
| B, 8 pieces | 360 | 0.56 | 20% | 120 | 140 |
| B, 4 pieces | 240 | 0.83 | 20% | 240 | 200 |

<a id="theory-23.2.2-p11"></a>
Compare mix A with four and eight equal pieces. Four per breakup lower the count to 160 and eight restore it to 200, yet the mass above $m$ stays at 60%. In mix B the mean mass falls while a fifth of the material has moved into larger bodies. With eight equal pieces, 240 of the 360 bodies are fragments of $m/4$, which pull the mean down to $0.56m$. Neither measure is wrong. State which one you mean by growth.

<a id="theory-23.2.2-p29"></a>
We count products directly because the particle-resolved coagulation step in Particula 0.5.0 merges selected pairs. It does not record physical rebounds or create fragments.

### What if the smallest pieces go unseen?

<a id="theory-23.2.2-p12"></a>
The last two columns imagine a camera that sees only bodies heavier than $0.3m$. With eight equal pieces, the camera misses every fragment of $m/4$ and reports 120 bodies for both mixes. From that count alone, sticking seems to have reduced both batches from 200. In mix B the true count *rose* to 360. The visible masses already argue against sticking alone, which would need 80 bodies of $2m$ to leave 120. The camera sees 60 of them in A and 20 in B. In these closed batches the mass deficits reveal the problem. The camera misses $20m$ in A and $60m$ in B. In the uneven A case it sees the ten heavy remnants as well, so it records 130 bodies and misses just $7m$. Report a count with its cutoff, and compare the seen mass with the mass that went in.

<a id="theory-23.2.2-p13"></a>
Laboratory fragments raise the same problem. Bukhari Syed and coauthors broke dust aggregates of 65% porosity, or $f=0.35$, at 1.5 to 8.7 m s⁻¹. They measured projected areas in images, so the pixels set the smallest piece they could detect [[3]](#bukhari "Bukhari Syed et al. (2017) · preprint abstract and pp. 30–31 · Speed range, porosity, fragment areas from images and a lower detection scale set by pixels."). They also treated the largest remnant separately from the other pieces, and normalization assigned the remaining mass to those pieces [[3]](#bukhari "Bukhari Syed et al. (2017) · preprint pp. 37 and 45–46 · Spherical conversion from area to mass and largest remnant separated, with the remaining mass assigned by normalization."). A pixel limit sets an area cutoff. Turning it into a mass cutoff requires assumptions about shape and density. Our equal pieces keep the arithmetic visible and are not a fit to that experiment.

### Does a denser body change the ledger?

<a id="theory-23.2.2-p14"></a>
Now change only the geometry. Keep the mass of a body at $m$, in kg, and vary its filling factor $f$. Treat it as a sphere with outer radius $a$, in metres, made of constituent grains with solid density $\rho$, in kg m⁻³. With $\pi$ the circle constant, its radius follows from its mass.

<a id="theory-23.2.2-eq3"></a>
[Equation 23.2.2.3](#theory-23.2.2-eq3)

$$
a=\left(\frac{3m}{4\pi\rho f}\right)^{1/3}.
$$

<a id="theory-23.2.2-p15"></a>
Double $f$ from 0.15 to 0.30 at fixed mass. The radius falls to $2^{-1/3}=0.79$ of its value and the projected area $\pi a^2$ to $2^{-2/3}=0.63$. Hold the 100 encounters and their outcomes fixed, and every count and mass in the batch table stays the same.

<a id="theory-23.2.2-p16"></a>
They stay the same because we *fixed* them. This control on geometry is not evidence that porosity has no effect on sticking. It also leaves out the pace. For two of these spheres the collision cross section is $\sigma=\pi(2a)^2$, four times the projected area of one sphere. In a cloud held at the same number density and approach speed, the denser bodies would meet at 0.63 times the rate, so 100 encounters in the same volume would take 1.59 times as long on average. In a gas disk they would also respond differently to drag, so the approach speeds themselves can change.

<a id="theory-23.2.2-p17"></a>
Could structure change the outcomes too? In the silica experiment, clusters of aggregates often stuck at speeds where single aggregates would be expected to bounce. The authors credit their looser structure [[1]](#kothe "Kothe et al. (2013) · preprint p. 10, §3.3 and Fig. 8 · More sticking among clusters, attributed to looser structure and better energy dissipation, with masses of the more compact clusters likely overestimated."). But the filling factor of those clusters was not controlled and their masses were uncertain. In simulations the result depends on how the aggregate was prepared, including how many neighbors each constituent grain touches [[2]](#birnstiel "Birnstiel (2024) · preprint p. 20, §3.4.3 · Bouncing in simulations depends on preparation, coordination number and filling factor."). A direct test would prepare aggregates of one material and mass in two structures with different filling factors. It would collide both sets at matched speeds and impact geometry, record every encounter and weigh every product. Even then the result would compare two prepared structures. Crediting filling factor alone would also require comparable contacts between grains. We found no such experiment among the sources we read.

### What happens to the pair at 30 au?

<a id="theory-23.2.2-p18"></a>
Return to the two solid bodies from [Section 23.1](coupling-to-orbiting-gas.md#theory-23.1.2-p20). Can the silica experiment tell us what happens if they touch?

| | 42 individual silica pairs | Pair from Section 23.1 |
| --- | ---: | ---: |
| Structure | porous, $f=0.37$ measured on one, assumed for the others | solid, $f=1$ |
| Lighter body (g) | at most $9.3\times10^{-6}$ | $6.3\times10^{-3}$ |
| Mass ratio | mostly below 5, at most 31 from the reported mass range | 1000 |
| Relative speed (m s⁻¹) | 0.023 to 0.166, projected | 5.8, modeled radial difference |

<a id="theory-23.2.2-p19"></a>
No. Even pairing the extremes of the reported mass range gives a ratio of only $9.3\times10^{-6}/(3.0\times10^{-7})=31$. The modeled difference in radial speed alone is about 35 times the highest reported speed in the silica sample. At the solid density of 1500 kg m⁻³ [assumed in Section 23.1](coupling-to-orbiting-gas.md#theory-23.1.1-p10), the sphere of radius 1 mm has nearly 700 times the upper mass estimated for those individual encounters. The breakup experiment spans 5.8 m s⁻¹, but used porous bodies with target-to-projectile mass ratios at most 125 [[3]](#bukhari "Bukhari Syed et al. (2017) · preprint abstract · Mass ratios, speeds and porosity."). The radial component alone cannot tell us whether the full impact speed falls in that range.

<a id="theory-23.2.2-p20"></a>
Our equal-mass ledger cannot settle it either. When one body is 1000 times as heavy, the small one may shatter while the large one loses a little mass or gains a little. That calls for a separate entry for each partner and for the transferred mass. The solid must still add up, but we cannot yet say whether this pair sticks, bounces or breaks.

> Collisions set the pace, and their outcomes decide where the mass goes. An unchanged count can hide 60% of the mass moving into larger bodies. To claim growth, count the encounters, sort the products by mass, and account for all the solid, including pieces too small to see.

<a id="theory-23.2.2-p21"></a>
The 60% in the opening puzzle comes from our equal-piece census. It covers equal starting masses, one encounter per body, equal fragments and outcome counts that we chose, so it predicts nothing about a real disk. Later collisions would mix the products, and unequal pairs would need their own probabilities. Growth also takes time. In the [disk of Section 23.1](coupling-to-orbiting-gas.md#theory-23.1.1-p15), where pressure falls outward, drag makes solids drift inward even without radial gas flow. Can they [grow before they drift away](growth-barriers-and-drift.md#theory-23.3.2-p1)?

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="kothe"></a>
[1] Stefan Kothe, Jürgen Blum, René Weidling and Carsten Güttler (2013). “Free Collisions in a Microgravity Many-Particle Experiment. III. The Collision Behavior of Sub-millimeter-sized Dust Aggregates.” *Icarus* 225, 75–85. [doi:10.1016/j.icarus.2013.02.034](https://doi.org/10.1016/j.icarus.2013.02.034). Pages, figures and equations are those of the [preprint, arXiv 1302.5532v2](https://arxiv.org/abs/1302.5532v2). pp. 1–6 and 9–11, Figs. 7–9, Eqs. 2–3 and Table 2. Return to [why aggregates stick](#theory-23.2.1-p1), [the experiment](#theory-23.2.1-p4), [the measurements and overlap](#theory-23.2.1-p5), [the fitted midpoint](#theory-23.2.1-p15), [sticking near the midpoint](#theory-23.2.1-p16), [what the cameras missed](#theory-23.2.1-p6) or [the clusters](#theory-23.2.2-p17).

<a id="birnstiel"></a>
[2] Tilman Birnstiel (2024). “Dust Growth and Evolution in Protoplanetary Disks.” *Annual Review of Astronomy and Astrophysics* 62, 157–202. [doi:10.1146/annurev-astro-071221-052705](https://doi.org/10.1146/annurev-astro-071221-052705). Pages and equations are those of the [preprint, arXiv 2312.13287v1](https://arxiv.org/abs/2312.13287v1). pp. 15 and 19–21, Eqs. 27–28 and 31 and Fig. 6. Return to [contacts and energy](#theory-23.2.1-p1), [the other outcomes](#theory-23.2.1-p3), [threshold speeds](#theory-23.2.1-p7), [the speed weighting](#theory-23.2.1-p10) or [preparation and structure](#theory-23.2.2-p17).

<a id="bukhari"></a>
[3] M. Bukhari Syed, J. Blum, K. Wahlberg Jansson and A. Johansen (2017). “The Role of Pebble Fragmentation in Planetesimal Formation. I. Experimental Study.” *The Astrophysical Journal* 834, 145. [doi:10.3847/1538-4357/834/2/145](https://doi.org/10.3847/1538-4357/834/2/145). Pages are those of the [preprint, arXiv 1609.06914v1](https://arxiv.org/abs/1609.06914v1). Abstract and pp. 30–31, 37 and 45–46. Return to [the measured fragments](#theory-23.2.2-p13) or [the disk pair](#theory-23.2.2-p19).
