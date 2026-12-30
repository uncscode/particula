---
theorySection: true
theorySymbols:
  N: local-arriving-number@theory-10.16.1-p7
  S: local-sized-number@theory-10.16.1-p7
  n: local-spectrum-number@theory-10.16.1-p7
  d: local-sizing-probability@theory-10.16.1-p8
  h: local-spectrum-probability@theory-10.16.1-p8
  j: local-particle-class@theory-10.16.1-p7
  m: local-species-mass-in-particle@theory-10.16.3-p5
  p: local-mass-fraction@theory-10.16.3-p5
  i: local-particle-index@theory-10.16.3-p5
  a: local-species-index@theory-10.16.3-p5
  H: local-mean-surprise@theory-10.16.3-p6
  D: local-effective-number-of-species@theory-10.16.3-p7
  α: local-average-particle-label@theory-10.16.3-p7
  γ: local-bulk-label@theory-10.16.3-p7
  χ: local-mixing-state-index@theory-10.16.3-p7
description: Take the spectra of single particles, correct their numbers for the particles that the instrument misses, and calculate how far the species of one day share the same particles.
---

# 10.16 Single-particle mass spectra and mixing state

<a id="theory-10.16"></a>
<a id="theory-10.16-fig1"></a>
![One bar of three equal parts, A, B and C, labelled same bulk, stands above two groups of three particles. In the group labelled separate, each particle holds one material. In the group labelled shared, each particle holds all three.](../../images/single-particle-mass-spectra/toc.svg)

<a id="theory-10.16-p1"></a>
Does the bulk composition tell us which materials share a particle? No. *Bulk* means the whole sample added together. The sample of one day in the [previous section](aerosol-mass-spectrometry.md#theory-10.15-p1) held 392 µg, and 347 µg of it were ammonium sulfate, ammonium nitrate and organic matter. Each particle can hold one material, or all particles can hold the same mixture. An index of mixing, $\chi$, is 0 in the first case and 1 in the second, and the bulk of these three materials fits every value between them. A mass spectrum shows the ions of a sample, sorted by mass. An instrument that takes one from each particle can show which materials occur together. But it misses many particles, and some kinds more than others. In our example, the particles that hold both sulfate and organic matter give 40% of the spectra, but they are 60% of the arriving particles. Laboratory tests let us correct the counts. But corrected counts still do not give $\chi$, which also needs the masses inside each particle. The day and the particle numbers are invented, and we choose the probabilities of seeing a particle. Measured values carry a citation.

## Knowledge graph

<a id="theory-10.16-fig2"></a>
<img src="../../images/single-particle-mass-spectra/graph.svg" width="510" alt="Map titled What shares a particle, and what do spectra miss? From top to bottom: 10,010 particles arrive, 4,405 are sized and 1,504 give spectra. Two branches show the losses on the way: 5,605 are not sized and 2,901 give no spectrum. The largest box, classes of spectra, says that the class with sulfate and organic matter is 40% of the spectra but was 60% of the arriving particles, which is known only in this example. Each class is divided by its d times h, which come from the laboratory. The corrected number and the mass in each particle enter the mixing state χ. A filter gives D gamma, the effective number of species in the bulk, but it cannot give χ alone." />

<a id="theory-10.16-p2"></a>
Read the map from the top. *Arriving particles* pass a lens and two lasers. Those that scatter enough light are *Sized*. A pulse of a third laser makes ions from some of them and gives the *Spectra*. Similar spectra form *Classes*. The class that holds both sulfate and organic matter is 40% of the spectra, but it was 60% of the arriving particles. At this point we know the 60% only because we invented the example. We then divide by two probabilities, measured in the laboratory for each class. The first, $d$, is the probability that an arriving particle is sized. The second, $h$, is the probability that a sized particle gives a spectrum. The result is the *Corrected number*. The *Mixing state* $\chi$ also needs the mass of each material in each particle. A *Filter* gives only the bulk. How does the instrument take a spectrum of one particle?

<a id="theory-10.16.1"></a>
## 10.16.1 Triggering and laser ablation

<a id="theory-10.16.1-p1"></a>
A **single-particle mass spectrometer** records one mass spectrum for one particle: the signal of its ions at each [mass-to-charge ratio](aerosol-mass-spectrometry.md#theory-10.15.2-p5). A short, strong laser pulse removes material from the particle, which is called **laser ablation**, and makes ions from it. We follow one instrument, called ALABAMA, as modified in 2020.

<a id="theory-10.16.1-fig1"></a>
<img src="../../images/single-particle-mass-spectra/instrument.svg" width="510" alt="Side view. Particles pass an inlet and a lens, then two sizing lasers with light detectors. A timing line leads from the detectors to an ultraviolet pulse, which hits the particle. Positive and negative ions fly through two tubes in opposite directions and give two small spectra. Three losses are marked: in the lens, particles that scatter too little light at the sizing lasers, and no ions at the pulse." />

**Figure 10.16.1.1.** A particle can be lost in three places: in the lens, at the two sizing lasers and at the ultraviolet pulse. The two spectra belong to one ammonium nitrate particle. The drawing and the peak heights are not to scale.

### What happens to one particle?

<a id="theory-10.16.1-p2"></a>
The particle passes an [aerodynamic lens](aerosol-mass-spectrometry.md#theory-10.15.1-p2), which forms a narrow beam. It then crosses two continuous lasers with a wavelength of 405 nm. If it scatters enough light at both, it is called a **sized particle**. The time between the two flashes gives its speed. The speed gives its [vacuum aerodynamic diameter](aerosol-mass-spectrometry.md#theory-10.15.1-p3), and also the moment at which it will reach the third laser [[1]](#clemen-2020 "Clemen et al. (2020) · §2, p. 5925 · Two detection lasers, sized particles and the trigger.").

<a id="theory-10.16.1-p3"></a>
At that moment the third laser fires a pulse of 266 nm that lasts a few nanoseconds. The particle can be removed completely, partly or not at all. Positive and negative ions are pulled in opposite directions, so one particle gives two spectra, one of each sign [[1]](#clemen-2020 "Clemen et al. (2020) · §2, pp. 5925–5926 · Ablation at 266 nm and extraction of both ion signs."). We count the two together as one spectrum. The [flight time of the ions](aerosol-mass-spectrometry.md#theory-10.15.2-p5) gives their mass-to-charge ratio, m/z.

### Where can a particle be missed?

<a id="theory-10.16.1-p4"></a>
A particle can be missed in three places. In the *lens*, a particle can leave the beam because of its size or shape. At the *sizing lasers*, it can scatter too little light. In both cases it is not sized. At the *pulse*, the laser can miss it, or it can absorb too little light to give ions. Then it is sized but gives no spectrum. So we count two steps: sizing, which includes the lens, and the pulse.

<a id="theory-10.16.1-p5"></a>
Size and shape have a large effect on the first step. In ALABAMA, 90 to 100% of the arriving latex spheres from 350 to 1800 nm were sized. For sodium chloride the best value was 25.5%, near 1150 nm. The authors name two possible reasons. Salt particles are cubes, which the lens focuses less well, and they scatter light differently [[1]](#clemen-2020 "Clemen et al. (2020) · §4.3.1, pp. 5935–5936, and Fig. 13 · Sized fraction of latex and sodium chloride particles."). So a value for latex must not be used for salt.

<a id="theory-10.16.1-p6"></a>
One property can act in opposite ways at the two steps. Fresh soot is black and made of very small spheres. It scatters little light, so it is hard to size. It absorbs light well, so it is easy to ablate once it is sized [[2]](#shen-2018 "Shen et al. (2018) · §3.1.2, p. 2331 · Scattering and absorption of fresh soot.").

### Which two probabilities do we need?

<a id="theory-10.16.1-p7"></a>
We need one for each step, and a separate pair for each class of particles. On this page, *arriving* always means arriving at the instrument while the laser is ready. The laser needs time between two pulses, and ALABAMA can fire at most 20 pulses per second [[1]](#clemen-2020 "Clemen et al. (2020) · §2, p. 5925 · Maximum repetition rate of 20 Hz."). A particle that passes while the laser recharges is not in our count at all. Let $N_j$ be the number of particles of class $j$ that arrive, $S_j$ the number of them that are sized, and $n_j$ the number that give a spectrum. For the same question about a different sample, compare [particles arriving at a grid with those that stay](microscopy-morphology-and-particle-images.md#theory-10.11.1-p2).

<a id="theory-10.16.1-p8"></a>
The **sizing probability** $d_j$ is the share of arriving particles that are sized. The **spectrum probability** $h_j$ is the share of sized particles that give a spectrum. For large numbers they are simple ratios.

<a id="theory-10.16.1-eq1"></a>
[Equation 10.16.1.1](#theory-10.16.1-eq1)

$$
d_j=\frac{S_j}{N_j},\qquad h_j=\frac{n_j}{S_j},\qquad d_jh_j=\frac{n_j}{N_j}.
$$

<a id="theory-10.16.1-p9"></a>
Check the definitions in published work. The literature calls $h$ the **hit rate**. Some authors divide by the sized particles, as we do, and others by the number of laser pulses [[3]](#shen-2024 "Shen et al. (2024) · p. 10872 · Two definitions of the hit rate."). “Detection efficiency” can mean $d$ alone or the product $dh$ [[2]](#shen-2018 "Shen et al. (2018) · §2.4, p. 2329, Eqs. 1–4 · Two definitions of detection efficiency."). What does a peak in a spectrum tell us?

<a id="theory-10.16.2"></a>
## 10.16.2 Matrix effects and classification

<a id="theory-10.16.2-p1"></a>
The area of a peak is not a mass. In the previous section, heat first made a vapour, and electrons then made the ions. Here one pulse does both at once, and it turns an unknown fraction of the particle into ions. The signal of a species also depends on what else is in the same particle. This is called the **matrix effect** [[4]](#healy-2013 "Healy et al. (2013) · p. 9480 · Matrix effects and shot-to-shot variation."). Here “matrix” means the material around the species.

### Can we compare two peaks as amounts?

<a id="theory-10.16.2-p2"></a>
No. Ammonium nitrate holds one ammonium for each nitrate. But in an instrument with a 193 nm pulse, pure ammonium nitrate particles gave about 48 times as much signal at NO⁺ as at NH₄⁺. Some of the NO⁺ even comes from the ammonium [[2]](#shen-2018 "Shen et al. (2018) · §3.2.1, p. 2332 · Ratio of NO+ to NH4+ and the origin of NO+.").

<a id="theory-10.16.2-p3"></a>
The matrix can also hide a species. In the same instrument, pure ammonium sulfate gave only one weak peak. Mixed with ammonium nitrate in the same particles, the sulfate was ablated and ionized much more easily. The authors explain this by the light that nitrate absorbs [[2]](#shen-2018 "Shen et al. (2018) · §3.1.2, p. 2331 · Pure ammonium sulfate, and its mixture with ammonium nitrate at 193 nm."). This result is for 193 nm. We have no measured value for 266 nm.

<a id="theory-10.16.2-p4"></a>
Spectra of similar particles also differ, because the pulse does not hit every particle with the same strength. For laboratory particles of one type, the standard deviation of a main peak was 15 to 186% of its mean, with a median of 77% [[2]](#shen-2018 "Shen et al. (2018) · §3.2, p. 2332 · Relative standard deviation of the characteristic peaks."). Averaging many spectra reduces the spread, but it does not remove the matrix effect, because similar particles all have it.

### What may we read from a peak?

<a id="theory-10.16.2-p5"></a>
A peak can show that a species is present, if no other species makes the same peak. The one weak peak of pure ammonium sulfate was NO⁺ at m/z 30 [[2]](#shen-2018 "Shen et al. (2018) · §3.1.2, p. 2331 · The weak peak of pure ammonium sulfate at m/z 30."), which we would usually read as nitrate. A missing peak shows less. The species can be absent, or its signal can be too small. If one pulse hits two different particles, they look like one mixed particle. This happens more often when the air holds many particles. To test it, dilute the sample with clean air. If the particles are really mixed, the share of mixed spectra stays the same.

| Observation | What it supports | What it does not show |
| --- | --- | --- |
| A peak that only one species makes | The particle holds this species | How much of it |
| Two such peaks, of two species, in one spectrum | Both share this particle, if the pulse hit only one | Their mass ratio, or which one is outside |
| No peak of a species | Its signal was below the limit | That the species is absent |
| Sized, but no spectrum | A particle of this size passed | Its class |

<a id="theory-10.16.2-p6"></a>
Some studies do convert peak areas to mass fractions. They multiply the peak-area share of each species by a sensitivity factor and divide by the sum of these products. The factors were found by comparing the spectra with bulk measurements of the same air [[4]](#healy-2013 "Healy et al. (2013) · p. 9482, Eq. 1 · Relative sensitivity factors from concurrent bulk data."). The bulk composition then cannot test the result, because it was an input.

### Who decides what a class is?

<a id="theory-10.16.2-p7"></a>
The analyst does. A program groups similar spectra, but a person chooses the method and its settings. One study treated the spectra of one day in two ways. One method made six classes, and a comparison mainly with laboratory spectra gave 13 types [[2]](#shen-2018 "Shen et al. (2018) · p. 2338, and §2.5, pp. 2329–2330 · Six classes and 13 types from one day."). The particles were the same, so report the method together with the classes.

<a id="theory-10.16.2-p8"></a>
A class name describes the signal. “Nitrate-rich” means a strong nitrate peak, and it does not mean a large mass fraction of nitrate [[5]](#shen-2019 "Shen et al. (2019) · p. 2228 · Meaning of rich in a class name."). Until the final list of steps we assume that every spectrum is in the right class. How do we now describe which materials share a particle?

<a id="theory-10.16.3"></a>
## 10.16.3 Mixing state and selection bias

<a id="theory-10.16.3-p1"></a>
The **mixing state** of a sample says how its species are divided among its particles. The two limits are the external and the fully internal mixture of [section 3.2.4](../properties/modes-moments.md#theory-3.2.4-p2). We do this in three parts. First we describe a known sample with one number. Then we correct the count of spectra. Last, we ask what the missed particles change, and test the result.

### How can three particles show the mixing state?

<a id="theory-10.16.3-p2"></a>
Take three particles of equal mass and three species A, B and C. In every row of the figure, the bulk is one third of each.

<a id="theory-10.16.3-fig1"></a>
<img src="../../images/single-particle-mass-spectra/populations.svg" width="510" alt="Three rows, each with three equal particles drawn as divided discs and the same bulk bar of one third A, B and C at the end. First row: one particle of A, one of B, one of C. D alpha is 1 and χ is 0. Second row: particles AB, BC and CA, each half and half. D alpha is 2 and χ is one half. Third row: three particles ABC. D alpha is 3 and χ is 1." />

**Figure 10.16.3.1.** Three samples with the same bulk and different particles. The bulk bar cannot tell them apart.

<a id="theory-10.16.3-p3"></a>
Each particle holds one species in the first row, two in the second and three in the third. Call this number $D_\alpha$. The bulk holds three species in every row, so $D_\gamma=3$. The index compares how far each number is above 1, the value of a single pure species: $\chi=(D_\alpha-1)/(D_\gamma-1)$. The three rows give 0/2 = 0, 1/2 and 2/2 = 1.

### What if the shares are not equal?

<a id="theory-10.16.3-p4"></a>
Then we need an **effective number of species**. A particle with 99% A and 1% B is almost pure, so its effective number should be near 1.

<a id="theory-10.16.3-p5"></a>
Let $m_{i,a}$ be the dry mass of species $a$ in particle $i$, and $m_i$ the dry mass of the whole particle, both in kg. The mass share of species $a$ inside particle $i$ is $p_{i,a}$. The share of particle $i$ in the mass of all particles is $p_i$. The mass share of species $a$ in the bulk is $p_a$.

<a id="theory-10.16.3-p6"></a>
Now pick a tiny piece of mass from particle $i$ at random. If the particle is pure, the result is no surprise. A rare species is a large surprise. We measure it by $-\ln p_{i,a}$, which is 0 for a pure particle and grows as the species becomes rarer. Its mean over many picks is $H_i$. This mean is also called entropy. A species with a share of zero adds nothing.

<a id="theory-10.16.3-p7"></a>
If a particle holds $k$ species in equal shares, the mean surprise is $\ln k$. So $e^{H_i}$ gives back $k$, and for unequal shares it gives the effective number. The index $\alpha$ marks the average particle and $\gamma$ the bulk. The **mixing-state index** $\chi$ of Riemer and West compares their effective numbers $D_\alpha$ and $D_\gamma$ [[6]](#riemer-west-2013 "Riemer & West (2013) · Tables 1 and 2, pp. 11425–11426 · Mass fractions, entropies, diversities and the index.").

<a id="theory-10.16.3-eq1"></a>
[Equation 10.16.3.1](#theory-10.16.3-eq1)

$$
\begin{aligned}
p_{i,a}&=\frac{m_{i,a}}{m_i},\qquad
p_i=\frac{m_i}{\sum_i m_i},\qquad
p_a=\frac{\sum_i m_{i,a}}{\sum_i m_i},\\
H_i&=-\sum_a p_{i,a}\ln p_{i,a},\qquad
H_\alpha=\sum_i p_iH_i,\qquad
H_\gamma=-\sum_a p_a\ln p_a,\\
D_\alpha&=e^{H_\alpha},\qquad D_\gamma=e^{H_\gamma},\qquad
\chi=\frac{D_\alpha-1}{D_\gamma-1}.
\end{aligned}
$$

<a id="theory-10.16.3-p8"></a>
The average is taken over $H_i$, and each particle is weighted by its mass. One large particle can therefore set $\chi$. If the whole sample is a single species, $D_\gamma=1$ and $\chi$ is not defined. Always $1\le D_\alpha\le D_\gamma$, as the derivation shows.

<details class="theory-proof">
<summary>Show full derivation · Why the index lies between 0 and 1</summary>

<a id="theory-10.16.3-p9"></a>
Each term $-p\ln p$ is zero or positive for a share between 0 and 1. So $H_i\ge0$, $H_\alpha\ge0$ and $D_\alpha\ge1$. The bulk share is the mass-weighted mean of the shares in the particles. The curve $-p\ln p$ bends downward everywhere, so its value at a mean is at least the mean of its values.

<a id="theory-10.16.3-eq2" tabindex="-1"></a>
[Equation 10.16.3.2](#theory-10.16.3-eq2) · Mixing the particles together cannot lower the surprise

$$
\begin{aligned}
p_a&=\sum_i p_i\,p_{i,a},\\
-p_a\ln p_a&\ge-\sum_i p_i\,p_{i,a}\ln p_{i,a},\\
H_\gamma&\ge\sum_i p_iH_i=H_\alpha .
\end{aligned}
$$

<a id="theory-10.16.3-p10"></a>
The last line is the sum of the second over all species. It follows that $1\le D_\alpha\le D_\gamma$. If $D_\gamma>1$, subtract 1 and divide by $D_\gamma-1$ to get $0\le\chi\le1$. The value 0 needs every particle to be pure. The value 1 needs every particle to have the bulk composition.

</details>

### How mixed is our day?

<a id="theory-10.16.3-p11"></a>
We use the case of [separate nitrate particles](aerosol-mass-spectrometry.md#theory-10.15.3-p20) from the previous section. The nonrefractory mass, the part that evaporates at about 600 °C, is 120 µg of ammonium sulfate, 92 µg of ammonium nitrate and 135 µg of organic matter. The ammonium nitrate is in its own particles. The ammonium sulfate and the organic matter share all the others, in the same proportions in every particle. Soot and dust are left out, so this is 347 of the 392 µg of dry mass. All particles of one kind have the same composition, so we can treat each kind as one large particle.

1. The nitrate particles are pure, so their mean surprise is 0. They hold 92/347 = 0.265 of the mass.
2. The other particles hold 120/255 = 0.471 ammonium sulfate and 0.529 organic matter. Their mean surprise is −0.471 ln 0.471 − 0.529 ln 0.529 = 0.691. They hold 0.735 of the mass.
3. The average is $H_\alpha$ = 0.265 × 0 + 0.735 × 0.691 = 0.508, so $D_\alpha$ = 1.66.
4. The bulk shares are 0.346, 0.265 and 0.389. They give $H_\gamma$ = 1.086 and $D_\gamma$ = 2.96.
5. The index is $\chi$ = 0.66/1.96 = 0.34.

<a id="theory-10.16.3-p12"></a>
The program repeats both examples and compares them with Particula's own function, `par.particles.get_mixing_state_index`. The last two rows add the soot and the dust of the day. We need them [later](#theory-10.16.3-p43).

```python
import numpy as np

import particula as par


def diversity(masses):
    """Return D_alpha, D_gamma and chi for rows of particles (one row each)."""
    masses = np.asarray(masses, dtype=float)
    entropy = lambda f: -np.sum(f * np.log(np.where(f > 0, f, 1.0)), axis=-1)
    share = masses.sum(axis=1) / masses.sum()  # p_i, share of all mass
    own = masses / masses.sum(axis=1, keepdims=True)  # p_i,a, inside particle i
    d_alpha = np.exp(np.sum(share * entropy(own)))
    d_gamma = np.exp(entropy(masses.sum(axis=0) / masses.sum()))
    return d_alpha, d_gamma, (d_alpha - 1) / (d_gamma - 1)


# Rows are particle kinds, columns are species; masses in micrograms.
cases = {
    "A, B, C": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "AB, BC, CA": [[1, 1, 0], [0, 1, 1], [1, 0, 1]],
    "ABC three times": [[1, 1, 1]] * 3,
    "day, salts": [[120, 0, 135], [0, 92, 0]],
    "day, ions": [[87.2, 0, 32.8, 135], [0, 71.3, 20.7, 0]],
    "day, two groups": [[120, 135], [92, 0]],
    "day, five": [[120, 0, 135, 0, 0], [0, 92, 0, 0, 0],
                  [0, 0, 0, 15, 0], [0, 0, 0, 0, 30]],
    "five, spectra": [[12, 0, 13.5, 0, 0], [0, 27.6, 0, 0, 0],
                      [0, 0, 0, 2.25, 0], [0, 0, 0, 0, 12]],  # times d h
}
for name, masses in cases.items():
    d_alpha, d_gamma, chi = diversity(masses)
    library = par.particles.get_mixing_state_index(np.array(masses, dtype=float))
    print(f"{name:16s} {d_alpha:.2f} {d_gamma:.2f} {chi:.2f} {library:.2f}")
```

<a id="theory-10.16.3-p13"></a>
It prints $D_\alpha$, $D_\gamma$, $\chi$ and Particula's $\chi$:

```text
A, B, C          1.00 3.00 0.00 0.00
AB, BC, CA       2.00 3.00 0.50 0.50
ABC three times  3.00 3.00 1.00 1.00
day, salts       1.66 2.96 0.34 0.34
day, ions        2.35 3.77 0.49 0.49
day, two groups  1.66 1.95 0.70 0.70
day, five        1.57 4.02 0.19 0.19
five, spectra    1.30 4.12 0.10 0.10
```

### Why does one day have three values?

<a id="theory-10.16.3-p14"></a>
We changed the list of species. The ions list splits each salt. The ammonium sulfate is 87.2 µg of sulfate and 32.8 µg of ammonium. The ammonium nitrate is 71.3 µg of nitrate and 20.7 µg of ammonium. The list with two groups puts both salts together as “inorganic”.

| Species list | All separate | Our day, 347 µg | All shared |
| --- | ---: | ---: | ---: |
| Salts: ammonium sulfate, ammonium nitrate, organic matter | 0 | 0.34 | 1 |
| Ions: sulfate, nitrate, ammonium, organic matter | 0.15 | 0.49 | 1 |
| Two groups: inorganic, organic matter | 0 | 0.70 | 1 |

<a id="theory-10.16.3-p15"></a>
With the ions list, even separate salts give 0.15, because each salt particle already holds two ions. A review also says that the result depends on how the species are defined [[7]](#riemer-2019 "Riemer et al. (2019) · p. 219 · Dependence of the index on the species definition."). So always report the species list with $\chi$.

<a id="theory-10.16.3-p16"></a>
The index is not the mixed share of the mass. Take four particles of equal mass, A, B, AB and AB. Half of the mass is in mixed particles, but $\chi$ is 0.41. The index also does not name the pairs. An [exploration of population metrics](../../studies/explorations/parcel-composition/population-metrics.md) compares descriptions that keep more of this information.

### What does the bulk fix?

<a id="theory-10.16.3-p17"></a>
One bulk sample of all sizes fixes $D_\gamma$. Because $D_\alpha$ cannot exceed it ([Equation 10.16.3.2](#theory-10.16.3-eq2)), the average particle of our day holds at most 2.96 effective species of the salts list. The sharing stays open. If a growing part of the mass is fully mixed and the rest stays separate, $\chi$ passes through every value from 0 to 1. Separate filters for several size ranges can narrow this, because material in one size range cannot share a particle with material in another.

### How many particles do the spectra stand for?

<a id="theory-10.16.3-p18"></a>
For the $\chi$ of a real sample we need two things: the number of particles of each kind, and the mass of each species in them. Corrected spectra can give the first. They do not give the second, because a peak area is not a mass. So we leave $\chi$ for now and correct the numbers.

<a id="theory-10.16.3-p19"></a>
The correction divides the number of spectra in each class by the probability that an arriving particle of this class gives one. We now include 15 µg of elemental carbon and 30 µg of dust as soot and dust particles, so four classes carry 392 µg. The instrument sees a small sample of this air with the same composition. We choose the arriving numbers and both probabilities, the same at all sizes, and calculate the rest.

| Class | Mass in the day (µg) | Arrive $N$ | $d$ | Sized $S$ | $h$ | Spectra $n$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sulfate–organic | 255 | 6,000 | 0.5 | 3,000 | 0.20 | 600 |
| Nitrate | 92 | 2,000 | 0.5 | 1,000 | 0.60 | 600 |
| Soot | 15 | 2,000 | 0.2 | 400 | 0.75 | 300 |
| Dust | 30 | 10 | 0.5 | 5 | 0.80 | 4 |
| Sum | 392 | 10,010 | | 4,405 | | 1,504 |

<a id="theory-10.16.3-p20"></a>
We chose a low $h$ for the sulfate–organic class because pure ammonium sulfate was hard to ablate at 193 nm (Section 10.16.2). A real study must measure the mixture (step 2 [below](#theory-10.16.3-p52)).

<a id="theory-10.16.3-p21"></a>
On average, $n_j=N_jd_jh_j$ spectra come from class $j$. We solve for the arriving number, and a hat marks an estimate.

<a id="theory-10.16.3-eq3"></a>
[Equation 10.16.3.3](#theory-10.16.3-eq3)

$$
\hat N_j=\frac{n_j}{d_jh_j},\qquad
\text{counting error of }\hat N_j=\frac{\sqrt{n_j}}{d_jh_j}.
$$

<a id="theory-10.16.3-p22"></a>
The counting error is one standard deviation. It is random, because particles arrive at random, and it becomes relatively smaller with more spectra. An error in $d_j$ or $h_j$ is shared by all spectra of the class, and more spectra do not reduce it.

<a id="theory-10.16.3-p23"></a>
For the sulfate–organic class, 600/(0.5 × 0.20) = 6,000 with a counting error of 245. For nitrate, 600/(0.5 × 0.60) = 2,000 with 82. So the particles in which sulfate and organic matter occur together are 40% of the spectra and 60% of the arriving particles. A class share is not yet the share of particles that hold a material. If some sulfate–organic particles also held nitrate, more than 20% of the particles would hold it.

<a id="theory-10.16.3-fig2"></a>
<img src="../../images/single-particle-mass-spectra/counts.svg" width="510" alt="Four stacked bars of class shares, in the order sulfate–organic, nitrate and soot. Arriving, 10,010 particles: 60, 20 and 20%. Sized, 4,405: 68, 23 and 9%. Spectra, 1,504: 40, 40 and 20%. Corrected, 10,010: as arriving. Dust is too thin to see, so its counts are written: 10, 5, 4 and 10." />

**Figure 10.16.3.2.** Each step changes the shares of the classes, and the correction restores them. Shares are of the number in each bar. The example is invented, and the correction uses the exact probabilities.

<a id="theory-10.16.3-p24"></a>
The second program makes this correction and then changes $h$ of the first class. In it, `hits` are spectra and `hit_rate` is $h$.

```python
import numpy as np

names = ["sulfate-organic", "nitrate", "soot", "dust"]
hits = np.array([600, 600, 300, 4])
sized_share = np.array([0.5, 0.5, 0.2, 0.5])  # d, sized / arriving
particle_mass = np.array([42.5, 46.0, 7.5, 3000.0])  # day's mass / N, relative
nitrate_in_salt, sulfate_in_mixed = 71.3 / 92, 87.2 / 255
sized_total = 4405


def correct(hit_rate):
    """Return arriving numbers and the sized particles that they require."""
    rate = np.array([hit_rate, 0.6, 0.75, 0.8])  # h, spectra / sized
    return hits / (sized_share * rate), np.sum(hits / rate)


number, _ = correct(0.2)
for name, n, total in zip(names, hits, number):
    print(f"{name:16s} {n:4d} {n / hits.sum():6.1%} {total:6.0f} "
          f"+- {total / np.sqrt(n):3.0f} {total / number.sum():6.1%}")
for hit_rate in (0.1, 0.2, 0.4):
    number, needed = correct(hit_rate)
    mass = number * particle_mass
    ratio = mass[1] * nitrate_in_salt / (mass[0] * sulfate_in_mixed)
    print(f"h = {hit_rate}: share {number[0] / number.sum():.1%}, "
          f"needs {needed:.0f} of {sized_total} sized, NO3/SO4 {ratio:.2f}")
```

<a id="theory-10.16.3-p25"></a>
It prints the spectra, their share, the corrected number with its counting error, and the corrected share. Three trial values of $h$ follow, each with the mass ratio of nitrate ion to sulfate ion.

```text
sulfate-organic   600  39.9%   6000 +- 245  59.9%
nitrate           600  39.9%   2000 +-  82  20.0%
soot              300  19.9%   2000 +- 115  20.0%
dust                4   0.3%     10 +-   5   0.1%
h = 0.1: share 75.0%, needs 7405 of 4405 sized, NO3/SO4 0.41
h = 0.2: share 59.9%, needs 4405 of 4405 sized, NO3/SO4 0.82
h = 0.4: share 42.8%, needs 2905 of 4405 sized, NO3/SO4 1.64
```

<a id="theory-10.16.3-p26"></a>
One average $h$ for all classes cannot repair the shares. If we divide every class by 1,504/4,405 = 0.34, nitrate stays at 40%, because a common factor cancels.

<a id="theory-10.16.3-p27"></a>
A rare class can matter for the mass. Dust is 0.1% of the arriving particles and 7.7% of their mass, because one dust particle weighs as much as 71 sulfate–organic ones. This mass rests on four spectra, so its counting error is 3.5 percentage points.

### What if the probability changes with size?

<a id="theory-10.16.3-p28"></a>
Then each spectrum needs the probability at its own size. Choose $h=0.5$ for two classes and one curve of $d$ for both. The curve is zero up to 0.14 µm, rises in a straight line against the logarithm of size to 0.50 at 0.40 µm, stays there to 1.5 µm and falls to zero at 3 µm in the same way. Of each class, 1,000 particles arrive. Their median diameters are 0.40 and 0.20 µm, and both have a geometric standard deviation of 1.5.

<a id="theory-10.16.3-p29"></a>
The two classes give 212 and 93 spectra, so the class of larger particles has 69% of the spectra and 50% of the arriving particles. Size is the only cause. A mean $d$ belongs to one size distribution. The value for the larger particles, 0.423, returns only 441 of the 1,000 smaller ones.

<a id="theory-10.16.3-p30"></a>
Give each spectrum its own weight. The instrument has measured the diameter $D_{\text{p},i}$ of each particle $i$ that gave a spectrum. The index p marks a diameter, so it is not confused with $D_\alpha$. Add the weights over the spectra of class $j$.

<a id="theory-10.16.3-eq4"></a>
[Equation 10.16.3.4](#theory-10.16.3-eq4)

$$
\hat N_j=\sum_{i\text{ in class }j}\frac{1}{d_j(D_{\text{p},i})\,h_j(D_{\text{p},i})} .
$$

<a id="theory-10.16.3-p31"></a>
Use the vacuum aerodynamic diameter for the curves and for the particles.

<a id="theory-10.16.3-p32"></a>
The weights fail where $d$ or $h$ is near zero. In our curve one spectrum at 0.16 µm stands for 31 particles, and one at 0.141 µm for 590. Below 0.14 µm nothing is seen and nothing can be restored. A corrected number is therefore valid only for a stated size range.

### What if we do not know the probability well?

<a id="theory-10.16.3-p33"></a>
Then we give a range. Suppose we know only that $h$ of the sulfate–organic class is between 0.1 and 0.4. In the program output, its share of the arriving particles is then between 43 and 75%.

<a id="theory-10.16.3-p34"></a>
The sized count makes this range smaller. Behind $n_j$ spectra there are about $n_j/h_j$ sized particles. Let $S$, without an index, be the number of all sized particles. On average, the sum over all classes cannot exceed it.

<a id="theory-10.16.3-eq5"></a>
[Equation 10.16.3.5](#theory-10.16.3-eq5)

$$
\sum_j\frac{n_j}{h_j}\le S .
$$

<a id="theory-10.16.3-p35"></a>
Here $S$ = 4,405. With $h=0.1$ the spectra would need 7,405 sized particles, which is far too many. Chance allows a small excess, and we accept two counting errors of the sum (step 6 [below](#theory-10.16.3-p52)). At $h=0.185$ the sum is 4,648 and its counting error is 123, so this is about the lowest $h$ that we can accept. The share is then between 43 and 62%.

<a id="theory-10.16.3-p36"></a>
This is a share of the classes that gave spectra. With $h=0.4$ only 2,905 sized particles are needed, and the other 1,500 could belong to a class that we never see. If half of its arriving particles are sized, 3,000 more arrived. The sulfate–organic share of all particles is then only 30%.

<a id="theory-10.16.3-p37"></a>
The sized count tests $h$ and never $d$. Suppose the true $d$ of soot is 0.10 and we use 0.20. Only 200 of the 2,000 soot particles are then sized, and 150 give spectra. The sized count agrees exactly, but we report 1,000 soot particles where 2,000 arrived. A particle counter at the inlet, for the same size range and laser-ready time, can find this error.

### What if a class gives no spectra at all?

<a id="theory-10.16.3-p38"></a>
Then no factor can restore it, because the correction is 0/0. We call this a **silent class**. Let 2,000 more particles arrive, let 1,000 of them be sized, and let none give a spectrum. The program gets the same 1,504 spectra and still reports 60% sulfate–organic particles, without a warning. The truth is 6,000 of 12,010, or 50%.

<a id="theory-10.16.3-p39"></a>
Agreement of the counts is no proof. The sized count finds a low $h$ and a silent class. The inlet counter finds these too, and also the wrong $d$. But neither finds the two errors in the last row of the table: the silent class, and $h=0.15$ where 0.20 is right.

| What is wrong | Sum of $1/h$ | Sized $S$ | Sum of $\hat N_j$ | Inlet counter | Sulfate–organic, reported | True |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nothing | 4,405 | 4,405 | 10,010 | 10,010 | 60% | 60% |
| $h$ of sulfate–organic taken as 0.1, not 0.2 | 7,405 | 4,405 | 16,010 | 10,010 | 75% | 60% |
| $d$ of soot taken as 0.2, not 0.1 | 4,205 | 4,205 | 9,010 | 10,010 | 67% | 60% |
| Silent class | 4,405 | 5,405 | 10,010 | 12,010 | 60% | 50% |
| Silent class, and $h$ taken as 0.15 | 5,405 | 5,405 | 12,010 | 12,010 | 67% | 50% |

<a id="theory-10.16.3-p40"></a>
A filter can still show the error of the last row. Let our sulfate–organic particles be spheres of 0.40 µm with a density of 1.55 g cm⁻³, and let the silent ones be pure ammonium sulfate (1.77 g cm⁻³) of the same size. The silent particles then add 255 × (2,000/6,000) × (1.77/1.55) = 97 µg of ammonium sulfate to our day, of which 71 µg is sulfate. On the filter, sulfate is (87 + 71)/(392 + 97) = 32% of the mass. With the known mass and composition of each class, the corrected spectra give 87/392 = 22% with the right $h$. With $h=0.15$ the sulfate–organic class counts 4/3 times, and they give 116/477 = 24%.

<a id="theory-10.16.3-p41"></a>
A low $h$ alone cannot explain the 32%. The spectra would then need more than 20,000 sized particles, and only 5,405 were counted.

### What do the missed particles do to the mixing state?

<a id="theory-10.16.3-p42"></a>
We return to $\chi$ and assume for now that we know the masses in every particle. The missed ones can change $\chi$ in either direction. Take [A, B, AB and AB](#theory-10.16.3-p16) again, with $\chi$ = 0.41. If the pure A is missed, the others give 0.66 and look more mixed. If one AB is missed, the others give 0.26 and look less mixed.

<a id="theory-10.16.3-p43"></a>
For our whole day the list has five materials: ammonium sulfate, ammonium nitrate, organic matter, elemental carbon and dust. The arriving particles have $\chi$ = 0.19. This is lower than the [0.34 of the 347 µg](#theory-10.16.3-p11) only because the soot and dust particles are included, and they share nothing. The particles that gave spectra have 0.10. This second fall is the bias: the shared particles are missed most often. The first program prints both values.

<a id="theory-10.16.3-p44"></a>
The correction enters $\chi$ as a weight. If we know the masses in every particle that gave a spectrum, we replace each $m_{i,a}$ in Equation 10.16.3.1 by $m_{i,a}/(dh)$, with the $d$ and $h$ of particle $i$. The biased 0.10 then becomes 0.19 again, if $d$ and $h$ are right and no kind of particle is silent.

<a id="theory-10.16.3-p45"></a>
We could do this only because we chose the composition of every particle. If every particle receives the mean composition of its class, real differences disappear and $\chi$ becomes too high, unless the particles of each class are all alike.

<a id="theory-10.16.3-p46"></a>
A class can also have the right number and the wrong composition. Let half of the sulfate–organic particles hold 74% ammonium sulfate with $h=0.05$, and the other half 20% with $h=0.35$. The mean $h$ is 0.20, so the number is right. But most spectra come from the second half, and the class seems to hold 27% ammonium sulfate instead of 47%. For mass or $\chi$, split such a class.

<a id="theory-10.16.3-p47"></a>
Field studies therefore need assumptions. In Paris in the winter of 2010, hourly values of $\chi$ ranged from 0.37 to 0.72, with a mean of 0.59. The list was organic matter, black carbon, ammonium, nitrate and sulfate, for particles of 150 to 1067 nm. Their mass fractions came from sensitivity factors fitted each hour to bulk instruments, and their masses from an assumed density [[8]](#healy-2014 "Healy et al. (2014) · pp. 6291 and 6293 · Species, size range, hourly sensitivity factors and range of the index."). Our 0.34 has another list and cannot be compared.

### Has the correction been tested?

<a id="theory-10.16.3-p48"></a>
It has been tested in a chamber, for number. Referees put in three kinds of particles and did not tell the instrument teams which. One team corrected its spectra, from an instrument called miniSPLAT, with efficiencies known from earlier work. It handed in the result before the contents were disclosed [[3]](#shen-2024 "Shen et al. (2024) · §2.3, pp. 10874–10875, Fig. 9e and f1, p. 10883, and p. 10884 · Blind mixture, spectra and calibrated shares."). The table gives shares of the number of particles or spectra.

| | Organic | Soil dust | Soot |
| --- | ---: | ---: | ---: |
| Added, as estimated in the paper | 24% | 41% | 35% |
| Spectra, not corrected | 68% | 25% | 7% |
| Corrected | 30% | 40% | 30% |

<a id="theory-10.16.3-p49"></a>
The correction brings every share to within 6 percentage points of the added value. The efficiencies were not fitted to this mixture, so the test is independent. The added shares are an estimate without a stated uncertainty. It assumes equal wall losses for all particles and no new kinds of particles. But some organic matter and dust did share particles, most likely because particles stuck together in the chamber [[3]](#shen-2024 "Shen et al. (2024) · pp. 10875 and 10884 · Assumptions behind the added fractions, and coagulation.").

### Which bulk measurement can test our own correction?

<a id="theory-10.16.3-p50"></a>
Our example is built from the filter masses, so agreement is no evidence. But it shows which comparison finds an error. On the filter, the mass ratio of nitrate to sulfate is 71.3/87.2 = 0.82. If we use $h=0.4$ where 0.20 is right, the spectra, with the known masses, give 1.64.

<a id="theory-10.16.3-p51"></a>
The reference can be wrong as well. The aerosol mass spectrometer of the previous section collects our separate nitrate particles twice as well as the others. With one collection efficiency for all species, it reports [too much nitrate](aerosol-mass-spectrometry.md#theory-10.15.3-p20). Its ratio of nitrate to sulfate for our day is 2 × 0.82 = 1.64, as with the wrong $h$. A filter can lose nitrate, so use [nylon behind a denuder](filter-gravimetry.md#theory-10.12.2-p21).

### How do we correct a class count?

<a id="theory-10.16.3-p52"></a>
Finish steps 1 to 3 before you look at the number of spectra in each class, so that the result cannot influence the choices. You may use the spectra themselves to define the classes.

1. Define the classes and the rule that puts a spectrum in one of them. Keep a class “unclassified” for the rest. Test the rule on laboratory spectra, and write down the share that it sorts correctly.
2. Measure $d$ and $h$ against size for each class, in the same instrument with the same settings and with a particle counter at the inlet. Use laboratory particles with the same mixture of materials as the class, because the mixture changes $h$. Do not take these values from the filter.
3. Choose the size range. Leave out sizes where $d$ or $h$ of a class that you want to correct is below a limit, for example 0.05. If a class is below the limit at almost all sizes, do not correct it. Say so, and count its spectra as unclassified.
4. Count all sized particles in this range while the laser is ready. This is $S$. Sort the spectra from the same time and range into the classes, and keep the size of each particle. Dilute the sample once, to test that a pulse hits only one particle (Section 10.16.2).
5. Correct. Give each spectrum the weight $1/(dh)$ at its own size, and add the weights of each class. The sum is $\hat N_j$, and its counting error is the square root of the sum of the squared weights. Unclassified spectra get no weight, so the class numbers are too low. Report how many there are.
6. Test $h$. Add $1/h$ over all spectra in the range. Count each unclassified spectrum as 1, because at least one sized particle stands behind it. Compare the sum with $S$ in the table below. The counting error of the sum is $\sqrt{\sum(1-h)/h^2}$ over the spectra. The sized particles are already counted, so only the pulse is random.
7. Test $d$. Compare the sum of all $\hat N_j$ with a particle counter at the inlet, for the same laser-ready time and size range. Scale its count to the air flow of the spectrometer. Its own counting error is small if it counts many more particles than give spectra. Convert the size limits first if the counter measures another diameter. The counting error of the sum is $\sqrt{\sum 1/(dh)^2}$ over the spectra, because arriving and sizing are random too. If the counter finds more by over two counting errors, a $d$ or an $h$ is too high, or some particles are silent or unclassified. If it finds fewer, a $d$ or an $h$ is too low. Spectra in the wrong class can cause both.
8. Give a range. Write down the lowest and the highest likely value of each uncertain $d$ and $h$. If they change with size, vary the height of the whole curve. With a short program, try many values from the lowest to the highest, in all combinations. Use more values until the range stays the same. Keep a set of values if it passes two limits: the sum of step 6 is at most $S$, and the sum of step 7 is at most the inlet count, each plus two counting errors of that set. Report the lowest and the highest share of each class among the sets that you kept. If no set passes, the classes or the likely values are wrong, so go back to steps 1 and 2.
9. Say what the range assumes. It covers only the classes that you corrected. For the lowest share of *all* arriving particles, divide the smallest $\hat N_j$ of the kept sets by the inlet count. If a kept set has a sum that is too small by more than two counting errors, it can be true only if some particles are silent or unclassified. If almost all spectra are classified, give a second range without such sets, for the case that nothing is silent. If no set is left, some particles must be silent or unclassified, or the likely values are wrong. Add the counting error of the share, which is large for a rare class, and the sorting error of step 1.
10. For mass or $\chi$, give the mass of each species in each particle the weight of step 5. Say where these masses come from, because the spectra do not give them. Split a class if its $h$ changes with composition.
11. Compare the mass ratios of all measured materials with a bulk measurement of the same time and size range that had no part in steps 2 to 10. One ratio is not enough, because a material without a peak can still be in the particles. If they differ, look for the cause and do not adjust $h$.

| Sum of $1/h$ in step 6 | Possible reasons |
| --- | --- |
| Larger than $S$ by more than two counting errors | An $h$ is too low, or spectra are in the wrong class |
| Smaller than $S$ by more than two counting errors | Some sized particles are silent or unclassified, an $h$ is too high, or spectra are in the wrong class |
| Equal within two counting errors | The values of $h$ are right, two errors cancel, or the effect of a silent class or of wrong sorting is too small to see here |

<a id="theory-10.16.3-p53"></a>
For our four classes, step 3 keeps all sizes, and step 5 gives the program output. Step 6 gives 3,000 + 1,000 + 400 + 5 = 4,405, which equals $S$, with a counting error of 113. In step 7, the sum 10,010 equals the inlet counter. The counting error of our sum is 283, so a counter reading of 10,400 would also agree.

<a id="theory-10.16.3-p54"></a>
For step 8, let $h$ of the sulfate–organic class be between 0.1 and 0.4. Alone, this gave [43 to 62%](#theory-10.16.3-p35). Now let $h$ of nitrate be uncertain as well, between 0.45 and 0.75. The table shows five of the many sets. Counting errors are in brackets, and the limits are 4,405 and 10,010, each plus two of these errors.

| $h$ sulfate–organic | $h$ nitrate | Sum of step 6 | Sum of step 7 | Keep? | Sulfate–organic share |
| ---: | ---: | ---: | ---: | --- | ---: |
| 0.242 | 0.45 | 4,218 (98) | 9,635 (257) | Yes, the lowest share if nothing is silent | 51% |
| 0.1 | 0.75 | 7,205 (233) | 15,610 (508) | No, too large | |
| 0.174 | 0.75 | 4,653 (130) | 10,507 (311) | Yes, the highest share | 66% |
| 0.20 | 0.60 | 4,405 (113) | 10,010 (283) | Yes | 60% |
| 0.4 | 0.45 | 3,238 (63) | 7,677 (201) | Yes, but both sums are too small | 39% |

<a id="theory-10.16.3-p55"></a>
All kept sets together give 39 to 66%. Without the sets whose sums are too small, the range is 51 to 66%. We can now report: “Sulfate–organic particles are 51 to 66% of the arriving particles, for the likely values of $h$ and if no kind of particle is silent. If one is silent, they can be only 39% of the particles in the classes that we saw, and 30% of all. One counting error of the share is about 1 percentage point. We took $d$ as exact and every spectrum as correctly sorted. All sizes are included, and no spectrum was unclassified.”

<a id="theory-10.16.3-p56"></a>
For the two classes of different size, $d$ is at least 0.05 from about 0.155 to 2.80 µm. Step 4 finds on average 608 sized particles, with 212 and 92 spectra. Step 5 gives 990 and 733. The rest lie outside this range.

### Check your understanding

1. Four particles of equal mass are AB, AB, CD and CD, each half and half. Find $D_\alpha$, $D_\gamma$ and $\chi$. Would AC, AC, BD and BD give another value?
2. Two classes give 200 spectra each. The product $dh$ is 0.1 for the first and 0.4 for the second. How many particles arrived, and what are the shares?
3. Among 300 spectra there is none of a certain class. What may you say about this class in the air?

<details>
<summary>Show the answers</summary>

1. $D_\alpha=2$, $D_\gamma=4$ and $\chi$ = 1/3. The other sample gives the same value, because the index does not name the pairs.
2. 200/0.1 = 2,000 and 200/0.4 = 500. The shares of the arriving particles are 80 and 20%, not 50% each.
3. If the class were 1% of the spectra, the chance of finding none in 300 would be 0.99³⁰⁰ = 0.05. So, with 95% confidence, it is less than 1% of the *spectra*. For its share in the air you need its $d$ and $h$. If it is silent, the 300 spectra say nothing.

</details>

### So does bulk composition identify what shares a particle?

> No. The bulk of our invented day, listed as three materials, allows every mixing state from 0, all separate, to 1, all shared. Spectra of single particles show which materials occur together, although a material without a peak may still be there. But the instrument misses some kinds more than others. In our example, the particles that hold both sulfate and organic matter are 40% of the spectra and 60% of the arriving particles. Two laboratory probabilities correct this within a stated size range. A class that gives no spectra stays missing. The mixing index also needs the mass of each material in each particle, and the spectra alone do not give it.

<a id="theory-10.16.3-p57"></a>
The step from number to mass is a weak point too. We must assume a density and a shape for each class. The next section, on [particle mass classifiers and effective density](particle-mass-classifiers.md#theory-10.17-p1), weighs particles instead. That gives the mass of the whole particle, and still not the masses of the materials in it.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="clemen-2020"></a>
[1] Hans-Christian Clemen and colleagues (2020). *Optimizing the detection, ablation, and ion extraction efficiency of a single-particle laser ablation mass spectrometer for application in environments with low aerosol particle concentrations*. Atmospheric Measurement Techniques 13, 5923–5953. [DOI 10.5194/amt-13-5923-2020](https://doi.org/10.5194/amt-13-5923-2020). Read in part: pp. 5925–5926 and 5935–5937. Return to [the two lasers](#theory-10.16.1-p2), [the pulse](#theory-10.16.1-p3), [latex and salt](#theory-10.16.1-p5) or [the pulse rate](#theory-10.16.1-p7).

<a id="shen-2018"></a>
[2] Xiaoli Shen and colleagues (2018). *Laser ablation aerosol particle time-of-flight mass spectrometer (LAAPTOF): performance, reference spectra and classification of atmospheric samples*. Atmospheric Measurement Techniques 11, 2325–2343. [DOI 10.5194/amt-11-2325-2018](https://doi.org/10.5194/amt-11-2325-2018). Read in part: pp. 2329–2332 and 2338. Return to [soot](#theory-10.16.1-p6), [definitions](#theory-10.16.1-p9), [ammonium nitrate](#theory-10.16.2-p2), [ammonium sulfate](#theory-10.16.2-p3), [the spread](#theory-10.16.2-p4), [the shared peak](#theory-10.16.2-p5) or [classes](#theory-10.16.2-p7).

<a id="shen-2024"></a>
[3] Xiaoli Shen and colleagues (2024). *Measurement report: The Fifth International Workshop on Ice Nucleation phase 1 (FIN-01): intercomparison of single-particle mass spectrometers*. Atmospheric Chemistry and Physics 24, 10869–10891. [DOI 10.5194/acp-24-10869-2024](https://doi.org/10.5194/acp-24-10869-2024). Read in part: pp. 10871–10875 and 10882–10884. The efficiencies come from an earlier paper that we have not read. Return to [definitions](#theory-10.16.1-p9), [the blind test](#theory-10.16.3-p48) or [its limits](#theory-10.16.3-p49).

<a id="healy-2013"></a>
[4] R. M. Healy and colleagues (2013). *Quantitative determination of carbonaceous particle mixing state in Paris using single-particle mass spectrometer and aerosol mass spectrometer measurements*. Atmospheric Chemistry and Physics 13, 9479–9496. [DOI 10.5194/acp-13-9479-2013](https://doi.org/10.5194/acp-13-9479-2013). Read in part: pp. 9480 and 9482. For the matrix effect it quotes earlier papers that we have not read. Return to [the matrix effect](#theory-10.16.2-p1) or [sensitivity factors](#theory-10.16.2-p6).

<a id="shen-2019"></a>
[5] Xiaoli Shen and colleagues (2019). *Understanding atmospheric aerosol particles with improved particle identification and quantification by single-particle mass spectrometry*. Atmospheric Measurement Techniques 12, 2219–2240. [DOI 10.5194/amt-12-2219-2019](https://doi.org/10.5194/amt-12-2219-2019). Read in part: pp. 2220 and 2228. Return to [class names](#theory-10.16.2-p8).

<a id="riemer-west-2013"></a>
[6] N. Riemer and M. West (2013). *Quantifying aerosol mixing state with entropy and diversity measures*. Atmospheric Chemistry and Physics 13, 11423–11439. [DOI 10.5194/acp-13-11423-2013](https://doi.org/10.5194/acp-13-11423-2013). Read in part: pp. 11425–11428 and 11436–11437. Return to [the index](#theory-10.16.3-p7).

<a id="riemer-2019"></a>
[7] N. Riemer and colleagues (2019). *Aerosol mixing state: measurements, modeling, and impacts*. Reviews of Geophysics 57, 187–249. [DOI 10.1029/2018RG000615](https://doi.org/10.1029/2018RG000615). Read in part: pp. 216–219. Return to [the species list](#theory-10.16.3-p15).

<a id="healy-2014"></a>
[8] R. M. Healy and colleagues (2014). *Single particle diversity and mixing state measurements*. Atmospheric Chemistry and Physics 14, 6289–6299. [DOI 10.5194/acp-14-6289-2014](https://doi.org/10.5194/acp-14-6289-2014). Read in part: pp. 6291, 6293 and 6295. Return to [Paris](#theory-10.16.3-p47).
