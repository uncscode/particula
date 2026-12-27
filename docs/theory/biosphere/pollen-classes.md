---
theorySection: true
theorySymbols:
  N: number-concentration@theory-16.1.1-p6
  R: local-recall@theory-16.1.1-p7
  ε: local-false-label-chance@theory-16.1.1-p7
  w: local-false-label-share@theory-16.1.1-p7
  p: local-label-chance@theory-16.1.1-p9
  j: local-true-class-index@theory-16.1.1-p9
  y: local-particle-count@theory-16.1.2-p2
  f: local-read-fraction@theory-16.1.2-p2
  V: local-sampled-air-volume@theory-16.1.2-p2
  Q: local-air-flow@theory-16.1.2-p2
  t: local-sampling-time@theory-16.1.2-p2
  λ: local-expected-count@theory-16.1.2-p4
  u: local-standard-uncertainty@theory-16.1.2-p4
  n: local-grains-on-slide@theory-16.1.2-p6
  k: local-count-of-shed-units@theory-16.1.2-p13
  m: local-grains-per-unit@theory-16.1.2-p13
  D: diameter@theory-16.1.2-p15
  d: local-fragment-diameter@theory-16.1.2-p15
  X: local-fragments-per-grain@theory-16.1.2-p15
  π: local-circle-constant@theory-16.1.2-p15
description: How can 26 grains on a slide give 50 grains per cubic meter? Convert the count, interpret a zero and see why rare pollen is easy to overcount.
---

# 16.1 Pollen, fragments and environmental particle classes

<a id="theory-16.1"></a>
<a id="theory-16.1-fig1"></a>
![A microscope view with two whole pollen grains, six broken pieces and one object marked with a question mark. The tally reads 2 grains, 6 fragments and 1 unsure.](../../images/pollen-classes/toc.svg)

<a id="theory-16.1-p1"></a>
How can a reader see 26 grains on a slide and report **50 grains per cubic meter**? How can a machine miss some of the grains and report even more? Imagine air with 50 grains of one pollen type per cubic meter. That type is our *target*. The machine uses a *classifier*, a rule for naming each particle it detects. Only particles that get the target name enter its report.

## Knowledge graph

<a id="theory-16.1-fig2"></a>
![Visible features help a reader name grains by eye and a classifier assign labels. Stripes show the expected false share of target labels, 20 of 24.5 at 5 target grains per m³ and 20 of 470 at 500. Separately, 26 target grains assumed correctly named on a slide give 50 or 129 per m³ for 3.6% or 1.4% of a representative daily deposit.](../../images/pollen-classes/graph.svg)

<a id="theory-16.1-p2"></a>
The classifier recognizes 90% of the target grains, or 45 per cubic meter on average. It also gives the target name to 1% of 2,000 other detections per cubic meter. Those 20 mistakes bring the expected total to **65 labels per cubic meter**. The striped bars in the map show what happens on two other days. At 5 target grains per cubic meter, 20 of the expected 24.5 labels are false, a share of 82%. At 500 target grains, the same 20 account for just 4% of 470 labels.

<a id="theory-16.1-p3"></a>
In the [polar layer](../chemistry/polar-ozone-particles.md#theory-15.4.1-p4) we started with a number of drops per cubic meter. Here we have a count on a slide. How much air does it represent? The pollen record from Basel, Switzerland, lists 3.6% and 1.4% of the slide surface for different years [[1]](#basel "Gehrig & Clot (2021) · p. 3 · Historical slide fractions of 3.6% and 1.4%."). For our example, assume those percentages apply to the daily deposit and that the part read is typical. At 10 liters per minute, the day accounts for 14.4 m³ of air. A 3.6% share represents just over half a cubic meter. Dividing 26 by that volume gives about 50 grains per cubic meter. Finding the same 26 in a 1.4% share would give 129 grains per cubic meter. Reading more improves precision, but it cannot correct a wrong name.

<a id="theory-16.1.1"></a>
## 16.1.1 Morphological descriptors

<a id="theory-16.1.1-p1"></a>
A pollen grain is identified by its *morphology*, meaning its visible form. Observers describe how the grains are joined, how large they are, their outline, the openings in the wall and the pattern on its surface [[2]](#halb "Halbritter et al. (2018) · p. 38 · Symmetry, shape, size, aperture number and location, and ornamentation as the general features of a grain."). Each descriptor narrows the choice, and each can mislead.

| Descriptor | What it records | What can mislead |
| --- | --- | --- |
| Unit | Single grain, or a group shed together, such as a *tetrad* of four | A group counted as one, or as four |
| Size | Largest diameter, from below 10 to above 100 µm | Water content and slide preparation |
| Outline | Shape seen from a stated direction | A different viewing angle changes the outline |
| Apertures | Number, form and position of thin places or openings | Hidden on the far side or in a fold |
| Surface | Spines, nets, grains or a smooth surface | Changes with magnification |

<a id="theory-16.1.1-p2"></a>
Size shows the difficulty. The convention is to quote the largest diameter, yet that depends on how much water the grain holds and how it was prepared, so a range is safer than one number [[2]](#halb "Halbritter et al. (2018) · p. 57 · Range from below 10 µm to above 100 µm, largest diameter as the convention, and dependence on hydration and preparation."). Surface pattern depends on the microscope. Walnut pollen shows a fine texture under a light microscope. At higher resolution, an electron microscope reveals tiny spines [[2]](#halb "Halbritter et al. (2018) · pp. 54 and 56, Fig. 25A–B · Juglans appears scabrate in light microscopy and nanoechinate at higher resolution.").

### How specific is the name?

<a id="theory-16.1.1-p3"></a>
A *pollen type* is a set of grains that share a combination of features. It takes the name of a plant, but it need not be one species. All *Polygonum* pollen with the features of *Polygonum aviculare* belongs to the “*Polygonum aviculare* type” [[2]](#halb "Halbritter et al. (2018) · pp. 9–10, Fig. 5 · Definitions of pollen type and pollen class, with the Polygonum aviculare type."). A *pollen class* is broader still. It groups grains by one or a few features, such as three furrows with pores, and may join unrelated plants.

<a id="theory-16.1.1-p4"></a>
A record can also change its level of naming. In the 50-year record from Basel, yew and the cypress family were one category until they were separated in 2009 [[1]](#basel "Gehrig & Clot (2021) · p. 3 · Taxus/Cupressaceae counted as separate taxa since 2009."). A new “yew” series that starts in 2009 does not mean that yew arrived in 2009. To compare the whole record, add the two later series together.

<a id="theory-16.1.1-p5"></a>
Some objects lack the features needed for a name. In one comparison of four traps, the readers listed pollen of unrecognized type under “Varia” [[3]](#trivino "Triviño et al. (2023) · PDF p. 4 · Unrecognized pollen counted as Varia."). Suppose we identify 26 grains as the target type and leave 4 others unassigned. If the 26 names are right, between 26 and 30 of the 30 belong to our type. Dropping the four without a word hides that range. A name also leaves questions open. It does not tell us which plant shed the grain, how far it traveled or what state it is in now.

### How many of the labels are false?

<a id="theory-16.1.1-p6"></a>
An *event* is one particle detection. Suppose every target grain falls within the instrument’s size range and produces one event. The map groups every other particle that registers under “other detections”. Particles outside the range never reach the classifier. Let $N_{\text{true}}$ count detected target grains per cubic meter and $N_{\text{other}}$ count all other detections per cubic meter.

<a id="theory-16.1.1-p7"></a>
The *recall* $R$ is the fraction of detected target grains that get the label. The *false-label chance* $\varepsilon$ is the fraction of other events that get it too. It averages over the kinds of particles in those other detections. The expected concentration of labels is $N_{\text{label}}$, and $w$ is the share of them that are false.

<a id="theory-16.1.1-eq1"></a>
[Equation 16.1.1.1](#theory-16.1.1-eq1) · What the label counts

$$
\begin{aligned}
N_{\text{label}}&=R\,N_{\text{true}}+\varepsilon\,N_{\text{other}},\\
w&=\frac{\varepsilon\,N_{\text{other}}}{R\,N_{\text{true}}+\varepsilon\,N_{\text{other}}}.
\end{aligned}
$$

<a id="theory-16.1.1-p8"></a>
Take $R=0.90$, $\varepsilon=0.01$ and $N_{\text{other}}=2000$ m⁻³. These are our choices, not the scores of any instrument. At 50 true grains per cubic meter, we expect $0.90\times50=45$ correct labels and $0.01\times2000=20$ false labels. The total is 65, and $w=20/65$, or 31%. We expect five missed grains as well, but the 20 false labels more than hide them.

<details class="theory-proof">
<summary>Show full derivation · From one particle to a share of false labels</summary>

<a id="theory-16.1.1-p9"></a>
Sort the events in a volume of air by what they truly are, and let $j$ number the classes. Class $j$ has $N_j$ events per cubic meter, and each has the chance $p_j$ of getting our label. The expected number of labels from a class is its number of events times that chance. This holds even if the errors are linked, because expected values always add. Sum over the classes, then split the sum into our type and all the rest.

<a id="theory-16.1.1-eq2" tabindex="-1"></a>
[Equation 16.1.1.2](#theory-16.1.1-eq2) · Adding the classes

$$
\begin{aligned}
N_{\text{label}}&=\sum_j p_jN_j
=p_{\text{true}}N_{\text{true}}+\sum_{j\ne\text{true}}p_jN_j,\\
R&=p_{\text{true}},\qquad
\varepsilon=\frac{\sum_{j\ne\text{true}}p_jN_j}{\sum_{j\ne\text{true}}N_j},\qquad
N_{\text{other}}=\sum_{j\ne\text{true}}N_j .
\end{aligned}
$$

<a id="theory-16.1.1-p10"></a>
The second line turns the first into [Equation 16.1.1.1](#theory-16.1.1-eq1). It also shows that $\varepsilon$ is an average over the *mixture* of other particles. If birch grains earn our label more often than dust does, $\varepsilon$ rises in birch season though no $p_j$ has changed. The false share $w$ is the second term over the total. This ratio of expected values describes the share we approach with many independent observations of a stable mixture.

<a id="theory-16.1.1-p11"></a>
If there are no other events, skip the weighted average and set their contribution to zero. With no other particles and a positive expected number of true labels, $w=0$. If no labels are expected, the share is undefined. With no true grains every label is false, so $w=1$ as long as $\varepsilon N_{\text{other}}>0$. Half the labels are false when the two terms are positive and equal, at $N_{\text{true}}=\varepsilon N_{\text{other}}/R=20/0.90\approx22.2$ m⁻³.

</details>

<a id="theory-16.1.1-fig1"></a>
![Three bars show the expected false share of labels for one target pollen type in synthetic air. At 5, 50 and 500 target grains per m³, an average of 20 false labels joins 4.5, 45 and 450 true ones. The shares are 20 of 24.5, 20 of 65 and 20 of 470, or 82%, 31% and 4%.](../../images/pollen-classes/labels.svg)

[Figure 16.1.1.1](#theory-16.1.1-fig1) · Each bar represents 100% of the expected labels for the target type. The striped part represents an average of 20 false labels per cubic meter in all three cases. Its share falls as more true grains earn the label. These are synthetic averages. Individual counts fluctuate.

| True grains (m⁻³) | True labels (m⁻³) | False labels (m⁻³) | Mean reported (m⁻³) | Share false |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 20 | 20 | 100% |
| 5 | 4.5 | 20 | 24.5 | 82% |
| 50 | 45 | 20 | 65 | 31% |
| 200 | 180 | 20 | 200 | 10% |
| 500 | 450 | 20 | 470 | 4% |

<a id="theory-16.1.1-p12"></a>
When do the false labels exactly offset the misses? At **200 target grains per cubic meter**, the classifier misses 10% of 200, exactly balancing the 20 false labels. In general the two contributions balance when $(1-R)N_{\text{true}}=\varepsilon N_{\text{other}}$. For these rates and this mixture the mean report is too high below 200 and too low above it. Even at 200, one label in ten is wrong.

<a id="theory-16.1.1-p13"></a>
Compare that with the point where **half the labels are false**. Now the 20 false labels equal the number of *correct* labels. That takes only $20/0.90\approx22.2$ target grains per cubic meter. At 50 grains per cubic meter the mean report is already 30% high, even though most labels are correct.

### Why does a good test score not settle it?

<a id="theory-16.1.1-p14"></a>
Give the classifier 1,000 target grains and 1,000 other particles. Keep the mix *within the other particles* the same as in the air example. In the air, other particles outnumbered targets 40 to 1. In this test the two groups are equally common. The classifier still recognizes 90% of targets and mislabels 1% of the others. It now gives 900 correct labels and 10 false ones on average. Only 10 of 910 labels are false, or 1.1%, compared with 31% in the air.

<a id="theory-16.1.1-p15"></a>
Return to 50 target grains and 2,000 other detections per cubic meter. Keep the original mix in 1,000 of the other detections and let the remaining 1,000 belong to a different class. If that class also has a 1% chance of receiving the target label, we still expect 20 false labels. If its chance is 3%, we expect $10+30=40$. The pooled false-label chance $\varepsilon$ doubles to 2% even though the classifier treats each class just as it did before.

<a id="theory-16.1.1-p16"></a>
Birch pollen in Switzerland regularly passes 1,000 grains per cubic meter in spring. If 2% were taken for ragweed, a record would show 20 ragweed grains per cubic meter that were not there [[4]](#sauliene "Šaulienė et al. (2019) · p. 3440, §2.2.4 · Illustration that 2% of 1000 birch grains per cubic meter would give 20 false ragweed grains. The 2% is not a measured rate."). That 2% is the authors’ illustration.

<a id="theory-16.1.1-p17"></a>
A real case comes from outdoor air in Munich in 2021, where automatic systems ran beside manual traps. On 12 July one combination of instrument and algorithm reported a peak of more than 1,250 *grass* pollen grains per cubic meter. The authors call it a false positive, because the pollen in the air was largely from the nettle family [[5]](#maya "Maya-Manzano et al. (2023) · p. 10, §3.5.3 · Rapid-E FMI peak above 1250 Poaceae grains per cubic meter on 12 July, when largely Urticaceae were present."). Were nettle grains given the wrong name? The timing suggests it but cannot prove it. The comparison published no table of true against assigned classes, and it takes the manual traps as correct [[5]](#maya "Maya-Manzano et al. (2023) · p. 8, §3.5.1 · False positives identified assuming that the Hirst results are correct."). A large peak with a pollen name is evidence of many labels. It needs a second look before it becomes evidence of many grains.

### Can we correct the reported count?

<a id="theory-16.1.1-p18"></a>
Suppose an independent assessment gives us the other-event concentration $N_{\text{other}}$, the false-label chance and a recall $R>0$ for this mixture. Substitute the observed label concentration $N_{\text{obs}}$ for the expected value in [Equation 16.1.1.1](#theory-16.1.1-eq1) and solve for the true concentration. The hat marks an estimate.

<a id="theory-16.1.1-eq3"></a>
[Equation 16.1.1.3](#theory-16.1.1-eq3) · Correcting a labeled count

$$
\hat N_{\text{true}}=\frac{N_{\text{obs}}-\varepsilon\,N_{\text{other}}}{R}.
$$

<a id="theory-16.1.1-p19"></a>
For 65 labels per cubic meter this gives $(65-20)/0.90=50$. But the correction recovers only the target grains that registered. Suppose 10 of the 50 grains were too large to register. With the same other detections, we now expect $0.90\times40+20=56$ labels per cubic meter. Correcting that mean gives 40. Recovering the other ten would require independent information about detection losses.

<a id="theory-16.1.1-p20"></a>
How sure is a corrected count? Suppose 65 labels were counted in exactly one cubic meter. If the label count is Poisson and the rates and other-event concentration are known, its estimated standard uncertainty is $\sqrt{65}$. Subtracting a fixed 20 leaves that uncertainty unchanged. Dividing by recall gives $\sqrt{65}/0.90\approx9$ grains per cubic meter. Even with no targets, a random count of 18 instead of the expected 20 would give a negative estimate.

<a id="theory-16.1.1-p21"></a>
More air reduces relative counting scatter for independent observations of a stable mixture. It cannot tell us which error rate to use. For 65 labels and 2,000 other detections per cubic meter, changing $\varepsilon$ from 0.5% to 2% moves the corrected estimate from 61 down to 28 grains per cubic meter.

<a id="theory-16.1.1-p22"></a>
Now double the other events to 4,000 per cubic meter while keeping the same error rates and 50 target grains. The expected report rises from 65 to 85. Subtracting the old estimate of 20 false labels per cubic meter gives $(85-20)/0.90\approx72$ grains per cubic meter. The apparent rise comes entirely from the other particles.

This short Python calculation gives the expected labels and shows how the correction changes with the assumed error rate.

```python
recall = 0.90  # fraction of true grains that get the label
false_label_chance = 0.01  # fraction of other events that get it
other_events = 2000.0  # per cubic meter


def labeled_concentration(true_grains, false_chance=false_label_chance):
    """Return true and false labels per cubic meter."""
    return recall * true_grains, false_chance * other_events


for true_grains in (0, 5, 50, 200, 500):
    true_labels, false_labels = labeled_concentration(true_grains)
    reported = true_labels + false_labels
    print(
        f"{true_grains:3d} true: {reported:5.1f} reported, "
        f"{false_labels / reported:4.0%} false"
    )

for assumed_chance in (0.005, 0.01, 0.02):
    estimate = (65 - assumed_chance * other_events) / recall
    print(f"If {assumed_chance:.1%} are mislabeled: {estimate:.1f} true")
```

```text
  0 true:  20.0 reported, 100% false
  5 true:  24.5 reported,  82% false
 50 true:  65.0 reported,  31% false
200 true: 200.0 reported,  10% false
500 true: 470.0 reported,   4% false
If 0.5% are mislabeled: 61.1 true
If 1.0% are mislabeled: 50.0 true
If 2.0% are mislabeled: 27.8 true
```

<a id="theory-16.1.1-p23"></a>
So far we have worked with averages per cubic meter. A person at a microscope sees something more modest, a few grains on part of a slide. How much air does each of them stand for?

<a id="theory-16.1.2"></a>
## 16.1.2 Grain, fragment and event counts

<a id="theory-16.1.2-p1"></a>
The Basel record comes from a *Hirst-type trap*. The nominal flow in European networks is 10 L min⁻¹ [[6]](#galan "Galán et al. (2014) · p. 389, §3.1 · Flow of 10 L/min and at least 10% of the deposition area examined."). From 1994 to 2015 Basel read 3.6% of the slide, and from 2016 it read 5.1% [[1]](#basel "Gehrig & Clot (2021) · p. 3 · Two longitudinal strips, 3.6% of the slide in 1994–2015 and 5.1% since 2016. One or five strips, 1.4% or 7.1%, in 1969–1993."). We use these reported slide fractions as illustrative shares of the deposit. The calculation needs the fraction of deposited material represented by the area read, excluding any blank border.

<a id="theory-16.1.2-p2"></a>
Return to the case where every target grain registers. For the manual count, write $N$ for $N_{\text{true}}$. Assume complete capture, perfect recognition and no false labels, so $R=1$ and $\varepsilon=0$. Let $y$ be the number of grains counted and $f$ the fraction of the deposit that was read. The trap drew the volume $V=Qt$ at a flow $Q$ for a time $t$. If the strips are typical of the whole deposit, the estimated concentration is as follows.

<a id="theory-16.1.2-eq1"></a>
[Equation 16.1.2.1](#theory-16.1.2-eq1) · From a count to a concentration

$$
\hat N=\frac{y}{fV}=\frac{y}{fQt}.
$$

<a id="theory-16.1.2-p3"></a>
At the nominal flow, 0.010 m³ per minute for 1,440 minutes gives 14.4 m³ of air. Reading 3.6% of the daily deposit examines the equivalent of 0.5184 m³. One grain therefore stands for $1/0.5184\approx1.93$ grains per cubic meter. Our imaginary analyst counted 26, so the report says 50. Nobody saw 50 grains.

### How sure is a count of 26, or of zero?

<a id="theory-16.1.2-p4"></a>
Suppose grains arrive independently and at a steady average rate. Assume also that each grain independently has the same chance $f$ of falling in the part read. Then the count follows a [Poisson distribution](../measurements/inlet-sampling.md#theory-10.1.2-p5). Its mean is the expected count $\lambda=fVN$, where $N$ is the true concentration, and its standard deviation is $\sqrt\lambda$. We write $u$ for a standard uncertainty. For a count that is not too small we may use $y$ in place of $\lambda$.

<a id="theory-16.1.2-p5"></a>
At zero, putting $y$ in place of $\lambda$ would give zero uncertainty, as if we were certain. So we ask a different question. How large could the concentration be before zero became a surprise? Call it a surprise if its chance is below 5%.

<a id="theory-16.1.2-eq2"></a>
[Equation 16.1.2.2](#theory-16.1.2-eq2) · Counting uncertainty, and the limit from zero

$$
\begin{aligned}
\frac{u(\hat N)}{\hat N}&\approx\frac1{\sqrt y},\\
N_{\text{up}}&=\frac{-\ln0.05}{fV}\approx\frac{3.0}{fV}\qquad(y=0).
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Reading part of a slide and finding nothing</summary>

<a id="theory-16.1.2-p6"></a>
Let $n$ be the number of grains on the whole slide, with the Poisson mean $NV$. Each lies in the strips we read with the same chance $f$, independently of the others. To count $y$ we need at least $y$ on the slide, and then $y$ of them inside the strips. Sum over every possible $n$.

<a id="theory-16.1.2-eq3" tabindex="-1"></a>
[Equation 16.1.2.3](#theory-16.1.2-eq3) · Part of a Poisson count is also Poisson

$$
\begin{aligned}
\Pr(y)&=\sum_{n=y}^{\infty}\frac{(NV)^n\exp(-NV)}{n!}\,
\frac{n!}{y!\,(n-y)!}\,f^y(1-f)^{n-y}\\
&=\frac{(fNV)^y\exp(-NV)}{y!}\sum_{n=y}^{\infty}\frac{[(1-f)NV]^{n-y}}{(n-y)!}\\
&=\frac{\lambda^y\exp(-\lambda)}{y!},\qquad\lambda=fNV .
\end{aligned}
$$

<a id="theory-16.1.2-p7"></a>
The last sum is the series for $\exp[(1-f)NV]$, which leaves $\exp(-fNV)$. A Poisson count has a variance equal to its mean, so $u(y)\approx\sqrt y$. Dividing by the fixed $fV$ does not change the relative value. For the second result set $y=0$, so that $\Pr(0)=\exp(-\lambda)$. This equals 0.05 at $\lambda=-\ln0.05=2.996$. Divide by $fV$ to get $N_{\text{up}}$.

</details>

<a id="theory-16.1.2-p8"></a>
For 26 grains the estimated relative standard uncertainty is $1/\sqrt{26}\approx20\%$. We report 50 ± 10 m⁻³ with one standard uncertainty from counting alone. A central 95% confidence interval is wider. To reproduce the exact interval, find the Poisson mean for which the chance of 26 or more counts is 2.5%. That gives the lower limit, 16.98. For the upper limit, find the mean for which the chance of 26 or fewer is 2.5%. That gives 38.10. Dividing both by 0.5184 m³ gives about 33 to 73 grains per cubic meter. With very few grains, the two limits can lie quite different distances from the estimate.

<a id="theory-16.1.2-p9"></a>
For zero grains the **one-sided 95% upper confidence limit** is $2.996/0.5184=5.8$ m⁻³. At that concentration, one such count in twenty would be zero. Higher concentrations make zero even less likely. The limit assumes Poisson arrivals, a representative part of the slide and complete capture and recognition. Missed grains would raise the limit.

<a id="theory-16.1.2-p10"></a>
The map held the observed count at 26 and varied the area read. Here we hold the air at 50 target grains per cubic meter. Reading more of the deposit now raises the expected count and lowers its relative uncertainty. The table takes the fractions used at Basel, and the last row is the minimum in the 2014 recommendations [[1]](#basel "Gehrig & Clot (2021) · p. 3 · Fractions of the slide read in 1969–1993, 1994–2015 and since 2016.") [[6]](#galan "Galán et al. (2014) · p. 389, §3.1 · Minimum surface examined, 10% of the deposition area."). The other columns are our calculation.

| Deposit read | One grain stands for (m⁻³) | Expected count at 50 m⁻³ | Relative uncertainty | 95% upper limit from zero (m⁻³) |
| ---: | ---: | ---: | ---: | ---: |
| 1.4% | 4.96 | 10.1 | 31% | 14.9 |
| 3.6% | 1.93 | 25.9 | 20% | 5.8 |
| 5.1% | 1.36 | 36.7 | 17% | 4.1 |
| 7.1% | 0.98 | 51.1 | 14% | 2.9 |
| 10% | 0.69 | 72.0 | 12% | 2.1 |

<a id="theory-16.1.2-p11"></a>
A rare type can seem to appear in a record when the analysts start to read more of the slide. The air need not have changed.

<a id="theory-16.1.2-p12"></a>
In a pilot test, the coefficient of variation across readers of the same slides averaged 16.5% across six samples [[6]](#galan "Galán et al. (2014) · p. 390 and Table 1 · Average coefficient of variation of 16.5% between analysts for the same slides."). This spread can include counting variability because readers may have examined different parts of a slide. Adding it to our 20% as an independent error could count the same variation twice. Flow matters too, because $V$ divides the count. In a comparison of four traps, the authors reported daily concentrations 21% higher before correcting for flow than afterward [[3]](#trivino "Triviño et al. (2023) · PDF pp. 1 and 5 · Uncorrected daily concentrations 21.0% higher than corrected ones."). Reading more of the slide cannot mend an error in the flow.

### What if grains travel together?

<a id="theory-16.1.2-p13"></a>
Pollen is shed in *dispersal units*. For many plants the unit is a single grain. For others it is a tetrad, or a larger group called a polyad [[2]](#halb "Halbritter et al. (2018) · p. 38 · Dispersal units: monad, dyad, tetrad and polyad."). Grains in a tetrad arrive together, so they are not independent. Let $k$ be the number of units counted and $m$ the number of grains in each, so that $y=mk$. Assume that units arrive independently with a Poisson count and that every unit contains the same number of grains. Dividing by a fixed air volume leaves relative uncertainty unchanged, so we can work with the count itself. For $k>0$, the estimated relative uncertainty is

<a id="theory-16.1.2-eq4"></a>
[Equation 16.1.2.4](#theory-16.1.2-eq4) · Counting uncertainty for grouped grains

$$
\frac{u(y)}{y}\approx\frac{m\sqrt k}{mk}=\frac1{\sqrt k}=\sqrt{\frac my}.
$$

<a id="theory-16.1.2-p14"></a>
Twenty-four single grains have a relative uncertainty of 20%. Twenty-four grains in six tetrads have 41%. The concentration is the same if we report grains, and four times lower if we report units. We found no rule for this in the monitoring papers cited here, so ask which one a record uses. For intact tetrads even the limit from zero changes. The one-sided 95% upper limit of 5.8 units per cubic meter now corresponds to about 23 grains per cubic meter. Variable group sizes need a different calculation.

### What happens when a grain breaks?

<a id="theory-16.1.2-p15"></a>
A fragment may lack the features that identify a whole grain. How many could there be? [Volume](../properties/modes-moments.md#theory-3.2.1-p2) sets a limit. Take a sphere of diameter $D$ whose material includes $X$ equal spheres of diameter $d$, with no change in density and no loss or gain of water. With $\pi$ the usual constant, a sphere has the volume $\pi D^3/6$. Other pieces may lie outside the size class we count. Equality requires all the original volume to be in the counted pieces.

<a id="theory-16.1.2-eq5"></a>
[Equation 16.1.2.5](#theory-16.1.2-eq5) · The most fragments one grain can make

$$
X\,\frac{\pi d^3}{6}\le\frac{\pi D^3}{6}
\quad\Longrightarrow\quad
X\le\left(\frac Dd\right)^3 .
$$

<a id="theory-16.1.2-p16"></a>
A 20 µm grain could make at most 8,000 pieces of 1 µm, or 64,000 of 0.5 µm. These are limits set by geometry. They do not predict how many fragments real grains make. Take the limit for one of our 50 grains. We now have 49 whole grains and 8,000 fragments. A microscope count of whole grains falls by 2%, while a count of particles from the target type rises to 8,049. At an assumed density of 1000 kg m⁻³ each grain weighs 4.19 ng, so the mass of the target type is 0.21 µg m⁻³ before and after.

<a id="theory-16.1.2-p17"></a>
In Iowa City, the authors reported seven rainy days in April and May when intact pollen counts fell while submicron fluorescent particle counts rose. On five of those seven days, the fine fraction (PM₂.₅) held more fructose than on background days [[7]](#mampage "Mampage et al. (2022) · author manuscript pp. 8–10 · April 17, 22 and 27–29 and May 28–29. PM2.5 fructose was elevated on five of these days."). The authors saw indirect evidence for pollen fragments. Rain could also have splashed material from the surface. A sugar measurement gives a mass and a flash gives an event. Neither tells us how many fragments were present.

### Does a glowing particle count as pollen?

<a id="theory-16.1.2-p18"></a>
Let the label mean a flash of fluorescence bright enough to register. Return to the original 50 target grains and 2,000 other events per cubic meter. In [Equation 16.1.1.1](#theory-16.1.1-eq1), suppose 90% of target grains and 5% of other particles give a flash. We expect 45 + 100 = 145 flashes per cubic meter. That is nearly three times the target grain concentration, even though five of the 50 registered target grains per cubic meter give no qualifying flash on average. With only 0.1% of the other particles glowing, we expect 45 + 2 = 47. A fluorescent count alone gives no guaranteed upper or lower bound on the target count.

<a id="theory-16.1.2-p19"></a>
In Mainz, how much of the aerosol fluoresced? For particles from 1 to 20 µm, the fluorescent fraction averaged **3.90%** across five-minute observations. Dividing the mean fluorescent concentration (0.027 cm⁻³) by the mean total (1.05 cm⁻³) gives a different answer, $0.027/1.05\approx2.6\%$ [[8]](#huffman "Huffman et al. (2010) · p. 3221, Table 1 · Campaign means of the fraction and of the two concentrations in cm⁻³."). Those means correspond to 27,000 fluorescent particles and 1,050,000 total particles per cubic meter. The first calculation gives each observation equal weight. The second gives more weight to observations with more particles. The stripes on the map also compare totals. They show the expected number of false labels divided by the expected number of all target labels.

<a id="theory-16.1.2-p20"></a>
The definition of a fluorescent event also mattered. The instrument sorted each particle’s fluorescence by intensity into 64 channels. The authors counted channels 3–64. Including the weaker signals in channel 2 raised the mean coarse fluorescent count by a factor of 1.5. Some nonbiological particles can register there [[8]](#huffman "Huffman et al. (2010) · p. 3218, §2.3 · Comparison of fluorescence channels 2–64 and 3–64 and the concern about background interference."). Even with the stricter threshold, a flash does not identify pollen. Many large pollen grains fall outside the instrument’s size range [[8]](#huffman "Huffman et al. (2010) · p. 3226 · Upper size limit restricts detection of pollen."). The authors interpreted their count as an approximate lower limit for biological particles as a group [[8]](#huffman "Huffman et al. (2010) · p. 3215, abstract · Approximate lower limit for primary biological aerosol particles."). That interpretation cannot establish a lower limit for pollen because other biological particles fluoresce too.

### What changes when we count a different unit?

<a id="theory-16.1.2-p21"></a>
This calculation returns the slide estimate and its zero-count limit, then compares expected labels, flashes and the geometric ceiling on the number of pieces.

```python
from math import log, sqrt

read_fraction = 0.036  # share of the daily deposit examined
sampled_air = 0.010 * 1440  # m³ in one day at 10 L/min
air_examined = read_fraction * sampled_air  # m³

counted_grains = 26
concentration = counted_grains / air_examined
uncertainty = sqrt(counted_grains) / air_examined
zero_limit = -log(0.05) / air_examined
print(f"One grain stands for {1 / air_examined:.2f} per m³")
print(f"26 grains: {concentration:.0f} ± {uncertainty:.0f} per m³")
print(f"Zero count, 95% upper limit: {zero_limit:.1f} per m³")

grain_diameter, fragment_diameter = 20.0, 1.0  # µm
most_fragments = (grain_diameter / fragment_diameter) ** 3
true_grains, other_events = 50, 2000  # per m³
recall, false_label_chance = 0.90, 0.01
target_flash, other_flash = 0.90, 0.05
labels = recall * true_grains + false_label_chance * other_events
flashes = target_flash * true_grains + other_flash * other_events
print(f"Mean target labels per m³: {labels:.0f}")
print(f"Mean flashes per m³: {flashes:.0f}")
print(f"Target particles per m³, at most: {true_grains - 1 + most_fragments:.0f}")
```

```text
One grain stands for 1.93 per m³
26 grains: 50 ± 10 per m³
Zero count, 95% upper limit: 5.8 per m³
Mean target labels per m³: 65
Mean flashes per m³: 145
Target particles per m³, at most: 8049
```

The table compares the slide estimate with alternative counts for air containing 50 target grains per cubic meter. The label and flash examples assume all 50 register. If a detector registers an intact tetrad as one event, apply the classifier rates for that unit before converting units to grains.

| What the record counts | Result per m³ | What it assumes |
| --- | ---: | --- |
| Target grains, by eye | 50 ± 10 | Representative area, complete capture, correct names and flow, single grains |
| Target tetrads | Mean 12.5 | Four grains per unit, so the expected number of units is one quarter as large |
| Target labels from the classifier | Mean 65 | 90% recall, 1% of 2,000 other events per m³ get the label |
| Fluorescent events | Mean 145 | 90% of target grains and 5% of others glow |
| Particles from the target type | Up to 8,049 | 49 whole grains plus 1 µm pieces from one grain, with volume conserved |
| Mass of the target type, broken or not | 0.21 µg | 20 µm spheres at 1000 kg m⁻³ |

<a id="theory-16.1.2-p22"></a>
Return to the day with just 5 target grains per cubic meter. The classifier averages 24.5 labels per cubic meter. Could the reader find none? At 3.6% coverage the expected slide count is $0.5184\times5=2.592$. The chance of zero is $\exp(-2.592)\approx7.5\%$. Even with perfect recognition, a blank reading is plausible. Testing agreement between two actual reports would also require the uncertainty in the classifier result.

### What should you look for in a record?

<a id="theory-16.1.2-p23"></a>
Ask six questions before comparing records.

| Ask | Because |
| --- | --- |
| What counts as one object? | A tetrad can contribute one unit or four grains |
| How specific is the name? | A type may hold several species, and categories split or merge |
| Which sizes are included? | Small particles can add false labels and large grains can fall outside the range |
| How much air was examined? | It sets the uncertainty and the meaning of zero |
| What became of doubtful objects? | They were dropped, listed apart or forced into a class |
| Which other particles could earn the label? | Check their abundance, the recall and error rates for this mixture, and the uncertainty in those rates |

> The reader found 26 target grains in just over half a cubic meter of air. The estimate is **50 ± 10 grains per cubic meter** from counting uncertainty alone. If the air really holds 50, the classifier averages 45 correct labels and 20 false ones per cubic meter. Only 1% of other detections get the target name, yet they account for **31% of the labels**.

<a id="theory-16.1.2-p24"></a>
To get 0.21 µg per cubic meter we assumed spherical grains 20 µm across. What if the same pollen looks larger on a humid day? How much of [the apparent size change](pollen-hydration.md#theory-16.2-p1) belongs to the grain and how much to the measurement?

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="basel"></a>
[1] Regula Gehrig and Bernard Clot (2021). “50 Years of Pollen Monitoring in Basel (Switzerland) Demonstrate the Influence of Climate Change on Airborne Pollen.” *Frontiers in Allergy* 2, 677159. [doi:10.3389/falgy.2021.677159](https://doi.org/10.3389/falgy.2021.677159). P. 3. Return to [the map](#theory-16.1-p3), [the split category](#theory-16.1.1-p4), [the slide](#theory-16.1.2-p1) or [the fractions read](#theory-16.1.2-p10).

<a id="halb"></a>
[2] Heidemarie Halbritter et al. (2018). *Illustrated Pollen Terminology*, 2nd ed. Springer. [doi:10.1007/978-3-319-71365-6](https://doi.org/10.1007/978-3-319-71365-6). Pp. 9–10, 38, 54, 56 and 57. Return to [the descriptors](#theory-16.1.1-p1), [size and surface](#theory-16.1.1-p2), [type and class](#theory-16.1.1-p3) or [dispersal units](#theory-16.1.2-p13).

<a id="trivino"></a>
[3] M. M. Triviño et al. (2023). “Variability between Hirst-type pollen traps is reduced by resistance-free flow adjustment.” *Aerobiologia*. [doi:10.1007/s10453-023-09790-x](https://doi.org/10.1007/s10453-023-09790-x). PDF pp. 1, 4 and 5 of the online version. Return to [unrecognized grains](#theory-16.1.1-p5) or [the flow error](#theory-16.1.2-p12).

<a id="sauliene"></a>
[4] Ingrida Šaulienė et al. (2019). “Automatic pollen recognition with the Rapid-E particle counter: the first-level procedure, experience and next steps.” *Atmospheric Measurement Techniques* 12, 3435–3452. [doi:10.5194/amt-12-3435-2019](https://doi.org/10.5194/amt-12-3435-2019). P. 3440, §2.2.4. Return to [birch taken for ragweed](#theory-16.1.1-p16).

<a id="maya"></a>
[5] José M. Maya-Manzano et al. (2023). “Towards European automatic bioaerosol monitoring: Comparison of 9 automatic pollen observational instruments with classic Hirst-type traps.” *Science of the Total Environment* 866, 161220. [doi:10.1016/j.scitotenv.2022.161220](https://doi.org/10.1016/j.scitotenv.2022.161220). Pp. 8 and 10, §3.5. Return to [the July peak](#theory-16.1.1-p17).

<a id="galan"></a>
[6] Carmen Galán et al. (2014). “Pollen monitoring: minimum requirements and reproducibility of analysis.” *Aerobiologia* 30, 385–395. [doi:10.1007/s10453-014-9335-5](https://doi.org/10.1007/s10453-014-9335-5). Pp. 389–390, §3.1 and Table 1. Return to [the trap](#theory-16.1.2-p1), [the recommended fraction](#theory-16.1.2-p10) or [differences between analysts](#theory-16.1.2-p12).

<a id="mampage"></a>
[7] Chamari B. A. Mampage et al. (2022). “Characterization of sub-pollen particles in size-resolved atmospheric aerosol using chemical tracers.” *Atmospheric Environment: X* 15, 100177. [doi:10.1016/j.aeaoa.2022.100177](https://doi.org/10.1016/j.aeaoa.2022.100177). Author manuscript, abstract and pp. 8–10. Return to [rain and fragments](#theory-16.1.2-p17).

<a id="huffman"></a>
[8] J. A. Huffman, B. Treutlein and U. Pöschl (2010). “Fluorescent biological aerosol particle concentrations and size distributions measured with an Ultraviolet Aerodynamic Particle Sizer (UV-APS) in Central Europe.” *Atmospheric Chemistry and Physics* 10, 3215–3233. [doi:10.5194/acp-10-3215-2010](https://doi.org/10.5194/acp-10-3215-2010). Pp. 3215, 3218, 3221 and 3226, Table 1. Return to [the Mainz averages](#theory-16.1.2-p19) or [the fluorescence threshold](#theory-16.1.2-p20).
