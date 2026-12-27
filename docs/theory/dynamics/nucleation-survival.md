---
theorySection: true
theorySymbols:
  S: local-saturation-ratio@theory-5.1.1-p1
  i: local-molecule-count@theory-5.1.1-p3
  r: radius@theory-5.1.1-p3
  v: local-molecular-volume@theory-5.1.1-p3
  σ: local-surface-tension@theory-5.1.1-p3
  T: local-temperature@theory-5.1.1-p3
  k: local-boltzmann-constant@theory-5.1.1-p3
  G: local-work-of-formation@theory-5.1.1-p3
  π: local-circle-constant@theory-5.1.1-p3
  n: local-cluster-concentration@theory-5.1.2-p1
  β: local-growth-frequency@theory-5.1.2-p1
  γ: local-evaporation-frequency@theory-5.1.2-p1
  J: local-cluster-flux@theory-5.1.2-p2
  L: local-scavenging-frequency@theory-5.1.2-p18
  D: diameter@theory-5.1.2-p3
  N: number-concentration@theory-5.1.3-p3
  t: local-time@theory-5.1.2-p2
  P: local-survival-probability@theory-5.1.3-p4
  m: local-sink-exponent@theory-5.1.3-p8
  f: local-evaporation-factor@theory-5.1.3-p28
  h: local-molecule-size-factor@theory-5.1.3-p28
  g: local-growth-size-factor@theory-5.1.3-p27
description: Follow a molecular cluster over its free-energy barrier, then calculate the fraction that grows to a countable size before larger particles sweep it up.
---

# 5.1 Nucleation and survival of molecular clusters

<a id="theory-5.1"></a>
<a id="theory-5.1-fig1"></a>
![Small water clusters climb a free-energy hill on the left, and most tend to fall back. A few cross the top. A gap separates the hill from another vapor’s race. There, two rows follow 40 clusters each from 1.5 nm toward a counting line at 3 nm, while large particles scavenge them. At 2 nm per hour 6 arrive, about 15%. At 1 nm per hour 1 arrives, about 2.4%.](../../images/nucleation-survival/toc.svg)

<a id="theory-5.1-p1"></a>
When does molecular clustering produce particles that an instrument can count? A new cluster, a few molecules to a few hundred held together, has to pass two gates. First it must cross a barrier in free energy: while a cluster is small, each added molecule costs more in new surface than it repays by condensing. Then it must grow to a size the counter detects before a larger particle sweeps it up. The example uses two vapors. Water shows the barrier. A second vapor, which hardly evaporates, runs the race with clusters that are already past their own barrier. Water will not do for the race, because its smallest clusters do not grow at a constant rate. The racing clusters start at 1.5 nm in diameter and are counted at 3 nm, among 2,000 larger particles per cm³. In a model with constant growth and no collisions among the clusters themselves, only **15%** arrive at 2 nm per hour and just **2.4%** at 1 nm per hour. Just as many clusters can pass 1.5 nm each second in both cases, yet the counter sees about 6.5 times fewer new particles in the second.

## Knowledge graph

<a id="theory-5.1-fig2"></a>
<img src="../../images/nucleation-survival/graph.svg" width="440" alt="Concept map of which clusters become counted particles. The Barrier panel uses water at 298 kelvin as its example. Vapor at a higher saturation ratio S lowers the barrier. A second arrow from the Vapor panel shows that more of any vapor means faster growth in the race. The barrier is 67 kBT with 122 molecules at S = 3, a solid curve, and 31 kBT with 39 molecules at S = 5, a dash-dotted curve. Surface tension raises the barrier. Smaller clusters tend to evaporate and larger ones to grow. A dashed teal arrow with an open head marks a condition: a vapor’s own barrier sets its J at D1 only if little is lost below D1. The central panel, Growth races the sink, is labeled another vapor, steady growth, past its barrier. Its clusters start at D1, 1.5 nanometers, where J at D1 is given, and race to D2, 3 nanometers. Of 40 clusters, about 15 percent arrive when growth is 2 nanometers per hour and about 2.4 percent when it is 1. Halving GR squares the surviving fraction P at the same coagulation sink, CoagS. Existing particles remove clusters through that sink. The surviving fraction sets the rate at the counter, where J at D2 equals J at D1 times P if formation is steady. A purple dashed arrow shows an existing particle that grows past D2. It adds a count but no new particle.">

<a id="theory-5.1-p2"></a>
The top of the barrier marks the critical size: smaller clusters tend to evaporate, larger ones to grow. More vapor raises the saturation ratio $S$, its pressure relative to that over a flat liquid, and so lowers the barrier. The heights, in units of the thermal energy $k_\text{B}T$, are water’s. The flux $J$, called the *formation rate* at a stated size, counts the clusters that pass that size per unit volume and time. A vapor’s own barrier sets $J$ at $D_1=1.5$ nm only if few clusters are lost on the way there: the open-headed arrow.

<a id="theory-5.1-p3"></a>
The race belongs to the second vapor and takes $J(D_1)$ as given; more of that vapor speeds growth. Existing particles remove clusters, each with a chance per second called the coagulation sink, CoagS. Halving the growth rate GR squares the surviving fraction $P$, which sets the rate at the counter, $D_2=3$ nm, when formation is steady. An existing particle that grows past $D_2$ adds a count although nothing new formed: the purple arrow. No race starts until clusters are past their barrier. How high is the barrier?

<a id="theory-5.1.1"></a>
## 5.1.1 Free-energy barrier and critical clusters

<a id="theory-5.1.1-p1"></a>
[Section 4.1](../thermodynamics/vapor-pressure.md#theory-4.1.3) showed that a small drop needs more vapor around it than a flat pool does. Let the *saturation ratio* $S$ be the partial pressure of the vapor divided by its equilibrium vapor pressure over a flat surface of the same liquid at the same temperature. If $S>1$, the vapor is supersaturated and the bulk liquid is the more stable state.

<a id="theory-5.1.1-p2"></a>
The vapor can still last a long time without condensing, because two effects compete in a tiny drop. *Free energy* is the quantity that falls in any change that happens by itself at fixed temperature and pressure. Each molecule that joins the liquid lowers it, and more so at higher $S$, while making a surface raises it. The gain grows with volume and the cost with area, so the cost wins while a cluster is small. The rise needed to build a cluster is its *work of formation*, $\Delta G$. This barrier is for starting a drop from vapor alone. Vapor condenses on larger particles at far lower supersaturation, which is how [cloud droplets](../thermodynamics/kappa-kohler-activation.md) form.

<a id="theory-5.1.1-p3"></a>
Take a spherical cluster of $i$ molecules with radius $r$ in m. Each molecule occupies a volume $v_1$ in m³ in the liquid, and the surface tension is $\sigma$ in N m⁻¹. With the Boltzmann constant $k_\text{B}$, the temperature $T$ in K and the circle constant $\pi$, the work of forming the cluster from the vapor, in J, is [[1]](#sp "Seinfeld & Pandis (2016) · §11.2, p. 458, Eq. 11.51 (radius form), and p. 459, Eq. 11.55 (molecule form) · Free energy of forming a cluster at saturation ratio S.")

<a id="theory-5.1.1-eq1"></a>
[Equation 5.1.1.1](#theory-5.1.1-eq1)

$$
\Delta G=4\pi r^2\sigma-i\,k_\text{B}T\ln S,\qquad
i=\frac{4\pi r^3}{3v_1} .
$$

<a id="theory-5.1.1-p4"></a>
For $S>1$ this work rises, passes through a maximum and falls. The cluster at the maximum is the *critical cluster*. An asterisk marks its properties, as in $r^*$. The work at the top is the *barrier* [[1]](#sp "Seinfeld & Pandis (2016) · p. 458, Eqs. 11.52–11.53, and p. 455, Eq. 11.35 · Critical radius, barrier height and critical number of molecules.").

<a id="theory-5.1.1-eq2"></a>
[Equation 5.1.1.2](#theory-5.1.1-eq2) · Critical cluster and barrier, for $S>1$

$$
\begin{aligned}
r^*&=\frac{2\sigma v_1}{k_\text{B}T\ln S}, \\[4pt]
\Delta G^*&=\frac{4\pi}{3}\,\sigma r^{*2}
=\frac{16\pi\,\sigma^3v_1^2}{3\,(k_\text{B}T\ln S)^2} .
\end{aligned}
$$

<a id="theory-5.1.1-p5"></a>
The critical radius is the [balance radius of §4.1](../thermodynamics/vapor-pressure.md#theory-4.1.3-eq4) for a pure liquid, written per molecule. Substitute $v_1=M/(\rho N_\text{A})$ and $k_\text{B}=R/N_\text{A}$, with the molar mass, density and constants of Section 4.1. The result is $r^*=r_\text{K}/\ln S$, where $r_\text{K}$ is the Kelvin radius. For water it is 1.05 nm, which gives 0.652 nm at $S=5$. The balance there is unstable. One molecule more and the cluster tends to grow, one fewer and it tends to evaporate.

<details class="theory-proof">
<summary>Show full derivation · From two competing terms to one barrier</summary>

<a id="theory-5.1.1-p6"></a>
At saturation, a molecule has the same chemical potential in the vapor and in the flat liquid. Raising the pressure of an ideal vapor by a factor $S$ raises its value by $k_\text{B}T\ln S$. Moving $i$ molecules into the liquid therefore changes the free energy by $-i\,k_\text{B}T\ln S$. The surface adds $\sigma$ times the area $4\pi r^2$. Write $i$ in terms of $r$, differentiate and set the slope to zero.

<a id="theory-5.1.1-eq3" tabindex="-1"></a>
[Equation 5.1.1.3](#theory-5.1.1-eq3) · The top of the hill

$$
\begin{aligned}
\frac{d\Delta G}{dr}&=8\pi r\sigma-\frac{4\pi r^2}{v_1}\,k_\text{B}T\ln S, \\[4pt]
0&=8\pi r^*\sigma-\frac{4\pi r^{*2}}{v_1}\,k_\text{B}T\ln S, \\[4pt]
\frac{k_\text{B}T\ln S}{v_1}&=\frac{2\sigma}{r^*} .
\end{aligned}
$$

<a id="theory-5.1.1-p7"></a>
The last line gives $r^*$. The second derivative there is $-8\pi\sigma$, which is negative, so this is a maximum. Put the last line back into [Equation 5.1.1.1](#theory-5.1.1-eq1) to find the height.

<a id="theory-5.1.1-eq4" tabindex="-1"></a>
[Equation 5.1.1.4](#theory-5.1.1-eq4) · Height of the hill

$$
\begin{aligned}
\Delta G^*&=4\pi r^{*2}\sigma-\frac{4\pi r^{*3}}{3}\,\frac{2\sigma}{r^*} \\[4pt]
&=\frac{4\pi}{3}\,\sigma r^{*2} .
\end{aligned}
$$

<a id="theory-5.1.1-p8"></a>
The barrier is one third of the surface energy of the critical cluster. The other two thirds have already been repaid by condensation.

</details>

### Put numbers on the hill

<a id="theory-5.1.1-p9"></a>
Use the bulk properties of water at 298.15 K, a surface tension of 0.072 N m⁻¹ and a liquid density of 997 kg m⁻³. A barrier many times larger than $k_\text{B}T$ is rarely crossed, so the code divides by that energy.

```python
import numpy as np

boltzmann_constant = 1.380649e-23  # J/K
avogadro_number = 6.02214076e23  # 1/mol
temperature = 298.15  # K
surface_tension = 0.072  # N/m, bulk water
molecular_volume = 0.018015 / 997.0 / avogadro_number  # m³

thermal_energy = boltzmann_constant * temperature  # J
print(" S  radius (nm)  molecules  barrier (kT)")
for saturation_ratio in (2, 3, 4, 5):
    energy_gain = thermal_energy * np.log(saturation_ratio)  # J/molecule
    critical_radius = 2 * surface_tension * molecular_volume / energy_gain
    critical_count = (
        4 * np.pi * critical_radius**3 / (3 * molecular_volume)
    )
    barrier = 4 * np.pi * surface_tension * critical_radius**2 / 3  # J
    print(
        f"{saturation_ratio:2d}  {critical_radius * 1e9:11.3f}"
        f"  {critical_count:9.1f}  {barrier / thermal_energy:12.1f}"
    )
```

```text
 S  radius (nm)  molecules  barrier (kT)
 2        1.514      484.8         168.0
 3        0.955      121.7          66.9
 4        0.757       60.6          42.0
 5        0.652       38.7          31.2
```

<a id="theory-5.1.1-p10"></a>
At $S=5$ the critical cluster holds about 39 molecules. Its radius is 0.652 nm, so it is 1.30 nm across, and the barrier is 31 $k_\text{B}T$. A textbook table agrees [[1]](#sp "Seinfeld & Pandis (2016) · Table 11.1, p. 458 · Critical radius and molecule number for water at 298 K, σ = 72 dyn/cm.").

<a id="theory-5.1.1-p11"></a>
At $S=3$ the critical cluster needs 122 molecules, its diameter $2r^*$ is 1.91 nm and the barrier rises to 67 $k_\text{B}T$ ([Figure 5.1.1.1](#theory-5.1.1-fig1)).

<a id="theory-5.1.1-fig1"></a>
![Work of formation in units of thermal energy against molecules in the cluster, from 0 to 250. For a saturation ratio of 3, a solid curve peaks at 67 for 122 molecules. For 4, a dashed curve peaks at 42 for 61 molecules. For 5, a dash-dotted curve peaks at 31 for 39 molecules. Each falls beyond its peak. A dotted curve for a saturation ratio of 1 climbs steeply off the plot and has no maximum.](../../images/nucleation-survival/barrier.svg)

[**Figure 5.1.1.1.**](#theory-5.1.1-fig1) Work of forming a water cluster at 298.15 K, from [Equation 5.1.1.1](#theory-5.1.1-eq1) with bulk surface tension and density. Markers show the critical clusters. More vapor lowers the peak and moves it to fewer molecules.

<a id="theory-5.1.1-p12"></a>
Use [Equation 5.1.1.2](#theory-5.1.1-eq2) only for $S>1$. At or below $S=1$ the work rises without a maximum, but the barrier formula squares $\ln S$, so for $S<1$ it still returns a positive, meaningless number.

### How far to trust a liquid drop of 39 molecules

<a id="theory-5.1.1-p13"></a>
Giving a cluster of a few dozen molecules the surface tension of a flat pool is the *capillarity approximation*, the main weakness of the classical theory [[1]](#sp "Seinfeld & Pandis (2016) · p. 454 and p. 467 · Bulk surface tension for small clusters, and its role as the principal limitation."). The barrier depends on $\sigma^3$ and enters the rate through an exponential, so treating clusters as liquid drops can put the rate wrong by up to several orders of magnitude [[2]](#tb "Olenius (2022), in Topping & Bane, eds. · ch. 6, p. 224 · Rate errors from liquid-drop free energies.").

<a id="theory-5.1.1-p14"></a>
In the lower atmosphere, new particles typically involve [sulfuric acid, which forms when sulfur dioxide is oxidized](../chemistry/oxidation-precursors.md#theory-2.4.3). At typical daytime concentrations, sulfuric acid and water alone cluster far too slowly to explain observed rates. Bases or organic vapors have to help, and ions can speed the process [[1]](#sp "Seinfeld & Pandis (2016) · ch. 11, pp. 481–482 · Sulfuric acid from SO₂ and OH, the need for other species, and enhancement by ions."). Where evaporation from the smallest clusters is negligible, which can happen at very high vapor concentrations, no barrier remains and collisions alone limit the rate [[2]](#tb "Olenius (2022), in Topping & Bane, eds. · ch. 6, p. 223 · Kinetically controlled, barrierless clustering."). Where there is a barrier, how many clusters cross it each second?

<a id="theory-5.1.2"></a>
## 5.1.2 Cluster population kinetics

<a id="theory-5.1.2-p1"></a>
The hill describes one cluster, but a gas holds many, all gaining and losing molecules. Let $n_i$ be the number concentration of clusters with $i$ molecules, in m⁻³. A cluster gains one molecule with frequency $\beta_i$, proportional to $n_1$, and loses one with frequency $\gamma_i$. Both are in s⁻¹, and we assume $\gamma_i$ depends only on the cluster and the temperature. At fixed temperature $n_1$ is proportional to $S$.

<a id="theory-5.1.2-p2"></a>
Between sizes $i$ and $i+1$, growth carries clusters up and evaporation brings them back. The difference is the net flux across the step, $J_{i+1/2}$, in clusters per cubic meter per second. Over time $t$, in s, the population at size $i$ changes by what enters from below minus what leaves above [[1]](#sp "Seinfeld & Pandis (2016) · §11.1, p. 450, Eqs. 11.2–11.3 · Cluster balance and net flux with single-molecule steps.").

<a id="theory-5.1.2-eq1"></a>
[Equation 5.1.2.1](#theory-5.1.2-eq1) · Flux between neighbors and the balance it sets

$$
\begin{aligned}
J_{i+1/2}&=\beta_i n_i-\gamma_{i+1}n_{i+1}, \\[4pt]
\frac{dn_i}{dt}&=J_{i-1/2}-J_{i+1/2},\qquad i\ge2 .
\end{aligned}
$$

<a id="theory-5.1.2-p3"></a>
These equations move one molecule at a time and leave out collisions between clusters. Whether a cluster of $i$ molecules and diameter $D=2r$ tends to grow depends on how it compares with the critical cluster of $i^*$ molecules. We borrow the ratio below [[1]](#sp "Seinfeld & Pandis (2016) · p. 461, Eq. 11.64 · Ratio of evaporation to growth frequency, S raised to (i*/i)^(1/3) − 1.") ahead of its [derivation from a zero-flux population](#theory-5.1.2-p12).

<a id="theory-5.1.2-eq2"></a>
[Equation 5.1.2.2](#theory-5.1.2-eq2) · Evaporation compared with growth

$$
\frac{\gamma_i}{\beta_i}\approx S^{(i^*/i)^{1/3}-1}=S^{2r^*/D-1} .
$$

<a id="theory-5.1.2-p4"></a>
Below the critical size evaporation wins. For water at $S=5$, a cluster of 10 molecules loses one 2.5 times as often as it gains one. Above it the balance tips, and a cluster of 100 loses one only 0.65 times as often. Most small clusters fall apart, but a few climb to the top through a run of gains.

### One flux for every size

<a id="theory-5.1.2-p5"></a>
Hold the vapor steady, ignore losses to larger particles for now, and wait. Once the population stops changing, as many clusters enter each size as leave it, so the flux is the same at every size. Call it $J$. This steady flux is the nucleation rate; with a size attached it is the formation rate $J(D)$.

<a id="theory-5.1.2-p6"></a>
We can estimate how often a cluster gains a molecule, but not how often it loses one. An imaginary population supplies the missing rate. It has the same $S$ and the same number of single molecules, $n_1^\text{eq}=n_1$, but no net flux at any size, so in it evaporation exactly matches growth. At equilibrium a costlier state is rarer by the factor $\exp(-\text{cost}/k_\text{B}T)$. A cluster’s cost is its work of formation from [Equation 5.1.1.1](#theory-5.1.1-eq1), so clusters at the top of the hill are the rarest [[1]](#sp "Seinfeld & Pandis (2016) · p. 459, Eq. 11.56, and p. 460 · Constrained equilibrium distribution of clusters, and its mismatch at one molecule.").

<a id="theory-5.1.2-eq3"></a>
[Equation 5.1.2.3](#theory-5.1.2-eq3) · The population with no net flux

$$
n_i^\text{eq}=n_1\exp\!\left[-\frac{\Delta G(i)-\Delta G(1)}{k_\text{B}T}\right] .
$$

<a id="theory-5.1.2-p7"></a>
Here $\Delta G(i)$ is [Equation 5.1.1.1](#theory-5.1.1-eq1) with $r$ written through $i$. Subtracting $\Delta G(1)$, our adaptation of the cited form, makes the count right for single molecules. The [derivation](#theory-5.1.2-p15) shows what goes wrong without it.

<a id="theory-5.1.2-p8"></a>
With the evaporation rates fixed by this population, the steady flux is [[1]](#sp "Seinfeld & Pandis (2016) · p. 463, Eq. 11.73 · Steady nucleation rate as the inverse of a sum over sizes.")

<a id="theory-5.1.2-eq4"></a>
[Equation 5.1.2.4](#theory-5.1.2-eq4) · Steady flux as resistances in a row

$$
J=\left[\sum_{i=1}^{i_\text{max}}\frac{1}{\beta_i\,n_i^\text{eq}}\right]^{-1} .
$$

<a id="theory-5.1.2-p9"></a>
Here $i_\text{max}$ is any size well past the critical one. Each term acts like a resistance, and resistances in a row add. The largest sit where $n_i^\text{eq}$ is smallest, at the top of the hill. For water at $S=5$, with $\beta_i$ proportional to the cluster’s surface area, clusters of 18 to 60 molecules supply 99% of the sum. The summit therefore controls the rate.

<a id="theory-5.1.2-eq5"></a>
[Equation 5.1.2.5](#theory-5.1.2-eq5)

$$
J\propto\exp\!\left(-\frac{\Delta G^*}{k_\text{B}T}\right) .
$$

<a id="theory-5.1.2-p10"></a>
The prefactor left out here depends on how often molecules strike the critical cluster and changes much more slowly with $S$. The barrier $\Delta G^*$ is still that of [Equation 5.1.1.2](#theory-5.1.1-eq2).

<details class="theory-proof">
<summary>Show full derivation · From two-way traffic to a single sum</summary>

<a id="theory-5.1.2-p11"></a>
In the imaginary population every flux is zero, so growth and evaporation cancel at each step. This is *detailed balance* [[1]](#sp "Seinfeld & Pandis (2016) · p. 461, Eq. 11.65 · Detailed balance between neighboring sizes."). It fixes the evaporation frequency. Assume that evaporation depends only on the cluster and the temperature, so the same $\gamma_{i+1}$ holds in the real population. The same vapor gives both populations the same $\beta_i$. Substitute into the flux.

<a id="theory-5.1.2-eq6" tabindex="-1"></a>
[Equation 5.1.2.6](#theory-5.1.2-eq6) · Flux as a difference between neighbors

$$
\begin{aligned}
\gamma_{i+1}&=\beta_i\,\frac{n_i^\text{eq}}{n_{i+1}^\text{eq}}, \\[4pt]
J_{i+1/2}&=\beta_i n_i^\text{eq}\left(\frac{n_i}{n_i^\text{eq}}-\frac{n_{i+1}}{n_{i+1}^\text{eq}}\right) .
\end{aligned}
$$

<a id="theory-5.1.2-p12"></a>
Put [Equation 5.1.2.3](#theory-5.1.2-eq3) into the first line, and $\gamma_{i+1}/\beta_i=\exp\{[\Delta G(i+1)-\Delta G(i)]/k_\text{B}T\}$. Replace the difference by the slope. From [Equation 5.1.1.1](#theory-5.1.1-eq1), it is $d\Delta G/di=-k_\text{B}T\ln S+2\sigma v_1/r=k_\text{B}T\ln S\,(r^*/r-1)$. Neglecting the small change over one molecule, $\gamma_{i+1}/\beta_i\approx\gamma_i/\beta_i$, which gives [Equation 5.1.2.2](#theory-5.1.2-eq2).

<a id="theory-5.1.2-p13"></a>
At steady state $J_{i+1/2}=J$. Divide by $\beta_i n_i^\text{eq}$ and add from $i=1$ to $i_\text{max}$. Each ratio appears once with a plus and once with a minus, so only the two ends remain.

<a id="theory-5.1.2-eq7" tabindex="-1"></a>
[Equation 5.1.2.7](#theory-5.1.2-eq7) · Only the ends survive

$$
J\sum_{i=1}^{i_\text{max}}\frac{1}{\beta_i n_i^\text{eq}}
=\frac{n_1}{n_1^\text{eq}}-\frac{n_{i_\text{max}+1}}{n_{i_\text{max}+1}^\text{eq}} .
$$

<a id="theory-5.1.2-p14"></a>
Both populations have the same number of single molecules, so the first ratio is 1. Far past the summit the imaginary population becomes enormous and the real one does not, so the second ratio goes to 0 [[1]](#sp "Seinfeld & Pandis (2016) · pp. 462–463, Eqs. 11.69–11.70 · Boundary conditions at the largest size and at the monomer."). That leaves [Equation 5.1.2.4](#theory-5.1.2-eq4). The units agree, since each term is one over s⁻¹ times m⁻³.

<a id="theory-5.1.2-p15"></a>
The first ratio is 1 only because [Equation 5.1.2.3](#theory-5.1.2-eq3) subtracts $\Delta G(1)$. The drop formula charges a single molecule for a surface. For water at $S=5$ that costs 8.17 $k_\text{B}T$, less $\ln5=1.61$ for condensing. The 6.56 $k_\text{B}T$ left over would make $n_1^\text{eq}$ too small by $e^{6.56}$, about 700, and the first ratio 700 instead of 1. Every term of the sum would grow by the same factor, so $J$ would not change. But [Equation 5.1.2.4](#theory-5.1.2-eq4) has already set that ratio to 1. Put the unshifted population there and $J$ comes out about 700 times too low.

</details>

<a id="theory-5.1.2-p16"></a>
A modest change in vapor makes an enormous change in rate. Raising $S$ from 3 to 4 lowers our barrier from 66.9 to 42.0 $k_\text{B}T$, and the exponential alone grows about 6 × 10¹⁰ times. Tabulated classical rates for water at 293 K climb from 1.76 × 10⁻⁶ to 1.05 × 10⁶ cm⁻³ s⁻¹ (1 cm⁻³ s⁻¹ = 10⁶ m⁻³ s⁻¹) over the same step [[1]](#sp "Seinfeld & Pandis (2016) · Table 11.4, p. 465 · Classical nucleation rates of water at 293 K for S = 3 and S = 4."). That factor of 6.0 × 10¹¹ is larger mainly because colder water has higher barriers.

<a id="theory-5.1.2-p17"></a>
Even before any error in the surface tension, two classical expressions in the same textbook predict rates that differ by about a factor of a thousand [[1]](#sp "Seinfeld & Pandis (2016) · p. 465, comparing Eqs. 11.47 and 11.74 · Two classical rates that differ by about 10³.").

### Why a formation rate needs a size

<a id="theory-5.1.2-p18"></a>
A single $J$ assumes that clusters leave a size only by gaining or losing a molecule. In air they also stick to larger particles. This *scavenging* removes clusters of size $i$ with frequency $L_i$, in s⁻¹. Add the loss $L_i n_i$ to the balance and set the change with time to zero.

<a id="theory-5.1.2-eq8"></a>
[Equation 5.1.2.8](#theory-5.1.2-eq8) · Steady flux with scavenging

$$
J_{i+1/2}-J_{i-1/2}=-L_i n_i .
$$

<a id="theory-5.1.2-p19"></a>
The flux now falls at every step. Fewer clusters pass a diameter of 3 nm each second than pass 1.5 nm. A formation rate therefore needs its size stated beside it [[2]](#tb "Olenius (2022), in Topping & Bane, eds. · ch. 6, p. 229 · The formation rate depends on size when clusters are scavenged, so the size must be given."). When a rate comes from a fit, check which size it describes before comparing the [linear and quadratic sulfuric acid laws](nucleation-equations.md#empirical-nucleation-parameterizations).

<a id="theory-5.1.2-p20"></a>
From here on we follow the diameter $D$ and neglect the random steps back and forth. Each second a cluster gains $\beta_i-\gamma_i$ molecules on average. Past the critical size this is positive, and as a change in diameter it is the *growth rate* GR.

<a id="theory-5.1.2-eq9"></a>
[Equation 5.1.2.9](#theory-5.1.2-eq9) · From molecules gained to diameter gained

$$
\text{GR}=\frac{dD}{dt}=\frac{2v_1}{\pi D^2}\,(\beta_i-\gamma_i),\qquad
i=\frac{\pi D^3}{6v_1} .
$$

<a id="theory-5.1.2-p21"></a>
The net gain is $\beta_i(1-\gamma_i/\beta_i)$. For clusters much larger than a molecule, $\beta_i$ grows with surface area, as $D^2$, and cancels the $D^2$ in [Equation 5.1.2.9](#theory-5.1.2-eq9), so GR varies with size only through $1-\gamma_i/\beta_i$. For the smallest clusters the [molecule’s own size](#theory-5.1.3-p27) matters too. For water at $S=5$, $1-\gamma_i/\beta_i$ is 0.19 at 1.5 nm and 0.60 at 3 nm. So the race below uses a nearly involatile vapor and assumes constant growth. Its clusters are scavenged all the way up. How much of the flux is left when it reaches the counter?

<a id="theory-5.1.3"></a>
## 5.1.3 Survival to a detection threshold

### Race one group of clusters

<a id="theory-5.1.3-p1"></a>
Pick a group of clusters that all pass the starting diameter $D_1=1.5$ nm at the same moment. The counter detects every particle above $D_2=3$ nm and none below.

<a id="theory-5.1.3-p2"></a>
The racers stand for a nearly involatile vapor of density 1,500 kg m⁻³, not water. We assume, without calculating either, that 1.5 nm lies well past their critical size and that growth is constant. You can [test both for your own vapor](#theory-5.1.3-p27). A textbook range for growth between 1 and 3 nm is 1–2 nm h⁻¹ [[1]](#sp "Seinfeld & Pandis (2016) · ch. 11, p. 482 · Growth rate and coagulation lifetime of clusters of 1 to 3 nm.").

<a id="theory-5.1.3-p3"></a>
Two things happen to the group as time passes. Its members grow at the rate $\text{GR}=dD/dt$. Its number concentration $N$ falls, because each member may hit a larger particle and stick. The chance of that per second is the *coagulation sink* $\text{CoagS}(D)$, in s⁻¹. It plays the role of $L_i$ for a cluster of diameter $D$.

<a id="theory-5.1.3-p4"></a>
A slow cluster spends longer at each size, so its risk per nanometer is $\text{CoagS}/\text{GR}$. Add up that risk along the way. The *survival probability* $P$ is the fraction of the group that arrives [[3]](#cai "Cai et al. (2022) · p. 14573, Eqs. 1 and 3 · Definition of survival probability and its integral over size.").

<a id="theory-5.1.3-eq1"></a>
[Equation 5.1.3.1](#theory-5.1.3-eq1)

$$
P(D_1\to D_2)=\exp\!\left[-\int_{D_1}^{D_2}\frac{\text{CoagS}(D)}{\text{GR}(D)}\,dD\right] .
$$

<a id="theory-5.1.3-p5"></a>
These are the core assumptions: the group shares one growth rate at each size, no cluster takes random steps back, and none is lost except to background particles. The [table of conditions](#theory-5.1.3-p33) lists them all.

<a id="theory-5.1.3-p6"></a>
We take the flux past $D_1$, $J(D_1)$, as given. It equals the barrier flux of [Equation 5.1.2.4](#theory-5.1.2-eq4) only if scavenging below $D_1$ is negligible. The steady flux loses the same fraction $\text{CoagS}/\text{GR}$ per unit diameter as the group, so it falls by the same $P$ when formation, the sink and the growth rate are steady in time. Under those conditions, the flux at the counter is the flux at the start times the surviving fraction [[3]](#cai "Cai et al. (2022) · p. 14574, Eqs. 8–10 · Ratio of formation rates equals survival for a steady size distribution.").

<a id="theory-5.1.3-eq2"></a>
[Equation 5.1.3.2](#theory-5.1.3-eq2) · Formation rate at the counter, steady conditions

$$
J(D_2)=J(D_1)\,P(D_1\to D_2) .
$$

<a id="theory-5.1.3-p7"></a>
If 10 clusters per cm³ pass 1.5 nm each second, 1.5 per cm³ pass 3 nm each second at 2 nm h⁻¹ and 0.24 at 1 nm h⁻¹.

<a id="theory-5.1.3-p8"></a>
Small clusters diffuse quickly, so they are caught more easily and the sink falls with size. Over a short range it often follows a power law, $\text{CoagS}(D)=\text{CoagS}(D_1)\,(D/D_1)^m$, with a negative exponent $m$. If the growth rate is constant as well, the integral has a closed form [[4]](#tuovinen "Tuovinen et al. (2022) · p. 15073, Eqs. 2–4 · Closed form for constant growth rate and power-law sink, credited there to Lehtinen et al. (2007).").

<a id="theory-5.1.3-eq3"></a>
[Equation 5.1.3.3](#theory-5.1.3-eq3) · Constant growth and a power-law sink, for $m\ne-1$

$$
-\ln P=\frac{\text{CoagS}(D_1)\,D_1}{\text{GR}}\;
\frac{(D_2/D_1)^{m+1}-1}{m+1} .
$$

<a id="theory-5.1.3-p9"></a>
At $m=-1$, replace the last fraction with $\ln(D_2/D_1)$.

<details class="theory-proof">
<summary>Show full derivation · From a risk per second to a fraction</summary>

<a id="theory-5.1.3-p10"></a>
In a short time $dt$ the group loses $\text{CoagS}\,N\,dt$ and grows by $dD=\text{GR}\,dt$. Divide one by the other to remove time.

<a id="theory-5.1.3-eq4" tabindex="-1"></a>
[Equation 5.1.3.4](#theory-5.1.3-eq4) · Loss per step in diameter

$$
\begin{aligned}
\frac{dN}{dt}&=-\text{CoagS}(D)\,N,\qquad \frac{dD}{dt}=\text{GR}(D), \\[4pt]
\frac{dN}{N}&=-\frac{\text{CoagS}(D)}{\text{GR}(D)}\,dD .
\end{aligned}
$$

<a id="theory-5.1.3-p11"></a>
Integrate from $D_1$ to $D_2$. The left side becomes $\ln[N(D_2)/N(D_1)]=\ln P$, which gives [Equation 5.1.3.1](#theory-5.1.3-eq1). Now insert the power law and take the constant growth rate outside.

<a id="theory-5.1.3-eq5" tabindex="-1"></a>
[Equation 5.1.3.5](#theory-5.1.3-eq5) · Integrate the power law

$$
\begin{aligned}
-\ln P&=\frac{\text{CoagS}(D_1)}{\text{GR}}\int_{D_1}^{D_2}\left(\frac{D}{D_1}\right)^{m}dD \\[4pt]
&=\frac{\text{CoagS}(D_1)\,D_1}{\text{GR}}\;\frac{(D_2/D_1)^{m+1}-1}{m+1} .
\end{aligned}
$$

<a id="theory-5.1.3-p12"></a>
At $m=-1$ the last fraction becomes 0/0. Its limit is $\ln(D_2/D_1)$, which is also what direct integration gives.

<a id="theory-5.1.3-p13"></a>
For formation rates, let $n_D$ be the number concentration per unit diameter, so $n_i=n_D\,dD/di$. With random steps neglected, the flux past a size is $J\approx(\beta_i-\gamma_i)\,n_i=\text{GR}\,n_D$, by [Equation 5.1.2.9](#theory-5.1.2-eq9). Now take [Equation 5.1.2.8](#theory-5.1.2-eq8) from one molecule per step to a continuous size. The loss $L_in_i$ in one step becomes $\text{CoagS}\,n_D\,dD$ in a diameter interval $dD$.

<a id="theory-5.1.3-eq6" tabindex="-1"></a>
[Equation 5.1.3.6](#theory-5.1.3-eq6) · The same loss for a steady flux

$$
\begin{aligned}
J_{i+1/2}-J_{i-1/2}&=-L_i n_i, \\[4pt]
\frac{dJ}{dD}&=-\text{CoagS}\,n_D=-\frac{\text{CoagS}}{\text{GR}}\,J .
\end{aligned}
$$

<a id="theory-5.1.3-p14"></a>
This is the equation for $N$ again, so $J$ falls by the same factor $P$.

</details>

### Work through one background

<a id="theory-5.1.3-p15"></a>
Take a synthetic background of 2,000 particles per cubic centimeter. Their diameters are lognormal, with a median of 100 nm and a [geometric standard deviation](../properties/modes-moments.md#theory-3.2.2) of 1.6. To get the sink, multiply the concentration at each background size by the collision rate coefficient of the pair, called the *coagulation kernel*, and add over all sizes. Particula’s [Brownian kernel](brownian-coagulation.md) supplies that coefficient in m³ s⁻¹. It takes radii and assumes that every collision sticks. We ignore electric charge and the van der Waals attraction between particles, which can raise the collision rate of clusters this small and so lower their survival. If you already have a condensation sink, go to [Equation 5.1.3.7](#theory-5.1.3-eq7).

```python
import numpy as np
import particula as par

start_diameter = 1.5e-9  # m, D1
counter_diameter = 3e-9  # m, D2
growth_rate = 2.0  # nm/h
background_number = 2000e6  # 1/m³, or 2000 per cm³
background_median = 100e-9  # m
background_spread = 1.6  # geometric standard deviation

# Lognormal background; the grid must span the whole distribution
background_diameter = np.geomspace(10e-9, 1000e-9, 401)  # m
background_spectrum = par.particles.get_lognormal_pdf_distribution(
    x_values=background_diameter,
    mode=np.array([background_median]),  # the median here
    geometric_standard_deviation=np.array([background_spread]),
    number_of_particles=np.array([background_number]),
)  # 1/m³ per meter of diameter

cluster_diameter = np.linspace(start_diameter, counter_diameter, 151)
particle_density = 1500.0  # kg/m³, clusters and background

# Particula takes radii and returns the kernel for every pair
particle_radius = (
    np.concatenate([cluster_diameter, background_diameter]) / 2
)  # m
kernel = par.dynamics.get_brownian_kernel_via_system_state(
    particle_radius=particle_radius,
    particle_mass=particle_density * 4 / 3 * np.pi * particle_radius**3,
    temperature=298.15,  # K
    pressure=101325.0,  # Pa
)  # m³/s
cluster_count = cluster_diameter.size
pair_kernel = kernel[:cluster_count, cluster_count:]
coagulation_sink = np.trapezoid(
    pair_kernel * background_spectrum, background_diameter, axis=1
)  # 1/s


def survival(rate, sink=coagulation_sink):
    """Return the fraction reaching the counter; rate in nm/h."""
    rate_si = rate * 1e-9 / 3600  # m/s
    return np.exp(-np.trapezoid(sink / rate_si, cluster_diameter))


size_ratio = counter_diameter / start_diameter
exponent = np.log(coagulation_sink[-1] / coagulation_sink[0]) / np.log(
    size_ratio
)
growth_rate_si = growth_rate * 1e-9 / 3600  # m/s
closed_form = np.exp(
    -coagulation_sink[0] * start_diameter / growth_rate_si
    * (size_ratio ** (exponent + 1) - 1) / (exponent + 1)
)
start_nm, counter_nm = start_diameter * 1e9, counter_diameter * 1e9
print(f"sink at {start_nm:.1f} nm: {coagulation_sink[0]:.3e} per s")
print(f"sink at {counter_nm:.1f} nm: {coagulation_sink[-1]:.3e} per s")
print(f"exponent m:     {exponent:.3f}")
print(f"survival, integral:    {survival(growth_rate):.4f}")
print(f"survival, closed form: {closed_form:.4f}")
```

```text
sink at 1.5 nm: 1.239e-03 per s
sink at 3.0 nm: 3.964e-04 per s
exponent m:     -1.644
survival, integral:    0.1536
survival, closed form: 0.1541
```

<a id="theory-5.1.3-p16"></a>
For your own case, change the named values at the top, rerun the block and read the line `survival, integral`. As a check, growing from 2 to 5 nm at 3 nm h⁻¹ in 5,000 particles per cubic centimeter gives 0.041.

<a id="theory-5.1.3-p17"></a>
Widen the 10–1000 nm grid if the background median moves far from 100 nm. `particle_density` changes clusters and background together, and so changes $P$.

<a id="theory-5.1.3-p18"></a>
Check the original case by hand, with $D_1$ in nm and GR in nm h⁻¹. At 2 nm h⁻¹, $\text{CoagS}(D_1)\,D_1/\text{GR}$ is 1.239 × 10⁻³ × 1.5 × 3600/2 = 3.345. With $m=-1.644$, the size factor is $(2^{-0.644}-1)/(-0.644)=0.559$. The product is 1.87 and $e^{-1.87}=0.154$. The full integral gives 0.1536, slightly less, because the kernel does not follow an exact power law. Both assume constant growth. If this vapor’s molecule were 0.67 nm across, its size alone would move the result to between 0.11 and 0.20, as [checked below](#theory-5.1.3-p27).

<a id="theory-5.1.3-p19"></a>
One over the sink is a lifetime, 13 minutes at 1.5 nm and 42 minutes at 3 nm. A textbook gives about 10 minutes at 1 nm and under an hour at 3 nm [[1]](#sp "Seinfeld & Pandis (2016) · ch. 11, p. 482 · Order-of-magnitude coagulation lifetimes at 1 and 3 nm."). Growth takes 45 minutes, so most lose.

<a id="theory-5.1.3-p20"></a>
[Figure 5.1.3.1](#theory-5.1.3-fig1) shows the same race at four growth rates and beyond the counter. Survival over consecutive ranges multiplies: for a third size $D_3$, $P(D_1\to D_3)=P(D_1\to D_2)\,P(D_2\to D_3)$.

<a id="theory-5.1.3-fig1"></a>
![Fraction of 1.5 nanometer clusters surviving against the diameter they reach, from 1.5 to 6 nanometers. Four curves start at 1 and fall steeply, then flatten. At a dotted line at 3 nanometers, the counter threshold, the fractions are 0.473 for growth at 5 nanometers per hour, 0.287 at 3, 0.154 at 2 and 0.024 at 1.](../../images/nucleation-survival/survival.svg)

[**Figure 5.1.3.1.**](#theory-5.1.3-fig1) Survival from 1.5 nm in the synthetic background, from [Equation 5.1.3.1](#theory-5.1.3-eq1) with a constant growth rate on each curve. Markers show the fraction that reaches the counter at 3 nm. Most losses occur just above 1.5 nm. Halving growth from 2 to 1 nm h⁻¹ cuts survival from 0.154 to 0.024.

### Halve growth or double the sink

<a id="theory-5.1.3-p21"></a>
The curves show what halving growth does. Before reading on, predict survival at 2 nm h⁻¹ in twice the background.

```python
print("growth (nm/h)  survival  with twice the sink")
for rate in (1, 2, 3, 5):
    doubled = survival(rate, 2 * coagulation_sink)
    print(
        f"{rate:13d}  {survival(rate):8.4f}"
        f"  {doubled:19.4f}"
    )
```

```text
growth (nm/h)  survival  with twice the sink
            1    0.0236               0.0006
            2    0.1536               0.0236
            3    0.2868               0.0822
            5    0.4726               0.2234
```

<a id="theory-5.1.3-p22"></a>
**Halve the growth rate or double the sink, and survival is squared.** Halving the growth rate at every size doubles $-\ln P$, so $P$ is squared: 0.1536² = 0.0236. Doubling the background does exactly the same. The rule needs a group that shares one growth rate at each size. For a nearly involatile vapor such as this example’s, halving the vapor halves growth; if evaporation matters, growth falls by more than half ([Equation 5.1.2.9](#theory-5.1.2-eq9)) and survival falls below the square.

<a id="theory-5.1.3-p23"></a>
The squaring describes the race alone, with $J(D_1)$ fixed. In real air a larger background also scavenges clusters below $D_1$ ([Equation 5.1.2.8](#theory-5.1.2-eq8)) and takes up vapor, which raises the barrier and slows growth. If doubling the background also halved the growth rate, survival would fall to 0.0006.

### Start from a condensation sink

<a id="theory-5.1.3-p24"></a>
The *condensation sink* CS is the rate in s⁻¹ at which molecules of a vapor are lost to the background particles. It is larger than a cluster’s coagulation sink, so do not put it in place of CoagS. Tuovinen et al. (2022) studied particle formation in Beijing, and we [compare with their measurements](#theory-5.1.3-p43) at the end. To convert CS to CoagS they assumed a power law with $m\approx-1.6$ [[4]](#tuovinen "Tuovinen et al. (2022) · p. 15073 and p. 15074, Eq. 12 · Assumed exponent, and coagulation sink from condensation sink.").

<a id="theory-5.1.3-eq7"></a>
[Equation 5.1.3.7](#theory-5.1.3-eq7) · Coagulation sink from a condensation sink

$$
\text{CoagS}(D)=\text{CS}\left(\frac{D}{D_\text{mon}}\right)^{m} .
$$

<a id="theory-5.1.3-p25"></a>
$D_\text{mon}$ is the diameter of the molecule whose condensation sink is CS, from $v_1=\pi D_\text{mon}^3/6$. The molecule in their simulations, one sulfuric acid bound to one dimethylamine, has a mass and density that give 0.6714 nm [[4]](#tuovinen "Tuovinen et al. (2022) · p. 15075 and Table 1 · Vapor monomer of 143.159 g/mol and 1500 kg/m³, from which we calculate the diameter."). A 1.5 nm cluster then holds $(1.5/0.6714)^3$, about 11 molecules. Take a CS of 0.004 s⁻¹, growth at 3 nm h⁻¹ and $D_2=3$ nm:

1. The sink at the start is $\text{CoagS}(D_1)=\text{CS}\,(D_1/D_\text{mon})^m$, or $0.004\times(1.5/0.6714)^{-1.6}$ = 0.004 × 0.2763 = 1.105 × 10⁻³ s⁻¹. The factor 0.2763 holds only for this $D_1$, $m$ and molecule.
2. With 3600 s in an hour, $\text{CoagS}(D_1)\,D_1/\text{GR}$ = 3600 × 1.105 × 10⁻³ × 1.5/3 = 1.99. The size factor is $(2^{-0.6}-1)/(-0.6)$ = 0.567.
3. [Equation 5.1.3.3](#theory-5.1.3-eq3) gives $P=\exp(-1.99\times0.567)\approx0.32$ for constant growth. This molecule’s own size would make it 0.26 if GR was measured at 1.5 nm, or 0.38 if at 3 nm, by the [check that follows](#theory-5.1.3-p27).

<a id="theory-5.1.3-p26"></a>
Studies often quote CS/GR in nm⁻¹, with GR in nm s⁻¹; this example’s is 4.8 nm⁻¹. The molecule’s diameter matters: at 10 nm⁻¹ the same three steps give 0.095 with 0.6714 nm but 0.14 with 0.60 nm.

### Check that growth is constant

<a id="theory-5.1.3-p27"></a>
Constant growth is an assumption. If you do not know the vapor’s $S$, $2r^*$ or $D_\text{mon}$, report $P$ as conditional on it. If you know them, scale the measured rate by a factor $g$ that changes with size.

<a id="theory-5.1.3-eq8"></a>
[Equation 5.1.3.8](#theory-5.1.3-eq8) · Growth rate that changes with size

$$
\begin{aligned}
\text{GR}(D)&=\text{GR}(D_\text{ref})\,\frac{g(D)}{g(D_\text{ref})},\qquad g(D)=f(D)\,h(D), \\[4pt]
f(D)&=1-S^{2r^*/D-1},\qquad h(D)=\left(1+\frac{D_\text{mon}}{D}\right)^{2} .
\end{aligned}
$$

<a id="theory-5.1.3-p28"></a>
Here $D_\text{ref}$ is the size at which the rate was measured. The first factor, $f$, is the share of gains that evaporation does not undo. It slows clusters near $2r^*$; set it to 1 when evaporation is negligible. The second, $h$, allows for the molecule’s own size, which makes the smallest clusters easier to hit and so speeds them.

1. Calculate $g$ at $D_\text{ref}$ and from $D_1$ to $D_2$. $D_1$ must exceed $2r^*$; water at $S=3$ cannot start at 1.5 nm, because its critical cluster is 1.91 nm across.
2. If $g(D)/g(D_\text{ref})$ stays between 0.9 and 1.1 all the way from $D_1$ to $D_2$, keep constant growth. That keeps our $P$, 0.154, between 0.12 and 0.18. A growth rate wrong by a factor $q$ turns $P$ into $P^{1/q}$, so be stricter when $P$ is small: 0.009 becomes 0.005 to 0.014.
3. Otherwise put $\text{GR}(D)$ into [Equation 5.1.3.1](#theory-5.1.3-eq1). In the code, `survival` accepts an array of rates, one for each `cluster_diameter`, and as its second argument an array of sinks, such as those from [Equation 5.1.3.7](#theory-5.1.3-eq7).

<details class="theory-proof">
<summary>Show full derivation · Why growth changes with size, and the code</summary>

<a id="theory-5.1.3-p29"></a>
A molecule hits a cluster when their centers come within the sum of their radii, so $\beta_i$ scales with $(D+D_\text{mon})^2$ [[1]](#sp "Seinfeld & Pandis (2016) · p. 452, Eqs. 11.13 and 11.18 · Collision frequency of a molecule with a cluster, proportional to the square of the summed radii and to a reduced-mass factor."). The net gain is $\beta_i(1-\gamma_i/\beta_i)$, and [Equation 5.1.2.2](#theory-5.1.2-eq2) gives the ratio. Put both into [Equation 5.1.2.9](#theory-5.1.2-eq9).

<a id="theory-5.1.3-eq9" tabindex="-1"></a>
[Equation 5.1.3.9](#theory-5.1.3-eq9) · The two factors in the growth rate

$$
\begin{aligned}
\text{GR}&\propto\frac{\beta_i-\gamma_i}{D^2}
\propto\frac{(D+D_\text{mon})^2}{D^2}\left(1-\frac{\gamma_i}{\beta_i}\right) \\[4pt]
&=\left(1+\frac{D_\text{mon}}{D}\right)^{2}\left(1-S^{2r^*/D-1}\right)=h\,f .
\end{aligned}
$$

<a id="theory-5.1.3-p30"></a>
The cited equations also carry a reduced-mass factor, $(1+1/i)^{1/2}$, left out here; it adds about 4% at 11 molecules. The procedure corrects mean growth, not random steps. Run this block after the survival block.

```python
def growth_factor(diameter, molecule=0.0, critical=0.0, saturation=np.inf):
    """Return g = f h; the defaults leave out both effects."""
    evaporation = saturation ** (critical / diameter - 1)
    return (1 - evaporation) * (1 + molecule / diameter) ** 2


# Water at 298.15 K and S = 5, from its surface tension and density
water_volume = 0.018015 / 997.0 / 6.02214076e23  # m³ per molecule
water_energy = 1.380649e-23 * 298.15 * np.log(5)  # J per molecule
water = {
    "critical": 4 * 0.072 * water_volume / water_energy,  # 2 r*, m
    "saturation": 5,
}
water_molecule = (6 * water_volume / np.pi) ** (1 / 3)  # m
cases = {
    "water, evaporation only": water,
    "water, both effects": {**water, "molecule": water_molecule},
    "0.67 nm molecule, size only": {"molecule": 0.6714e-9},
}
print("P if 2 nm/h was measured  g(D2)/g(D1)  at D1  at D2  average")
for name, properties in cases.items():
    g = growth_factor(cluster_diameter, **properties)
    # The average rate is the range divided by the time to cross it
    average = np.ptp(cluster_diameter) / np.trapezoid(1 / g, cluster_diameter)
    results = [survival(2 * g / ref) for ref in (g[0], g[-1], average)]
    print(
        f"{name:<27}{g[-1] / g[0]:10.2f}{results[0]:7.3f}"
        f"{results[1]:7.3f}{results[2]:9.3f}"
    )
```

```text
P if 2 nm/h was measured  g(D2)/g(D1)  at D1  at D2  average
water, evaporation only          3.15  0.400  0.055    0.126
water, both effects              2.54  0.366  0.077    0.132
0.67 nm molecule, size only      0.71  0.107  0.203    0.163
```

</details>

<a id="theory-5.1.3-p31"></a>
The table applies the check from 1.5 to 3 nm, in the example’s background, to a growth rate quoted as 2 nm h⁻¹. Constant growth gives 0.154.

| Vapor | $g(D_2)/g(D_1)$ | $P$ if measured at 1.5 nm | $P$ if measured at 3 nm | $P$ if averaged over the range |
| --- | ---: | ---: | ---: | ---: |
| Water at $S=5$ | 2.54 | 0.366 | 0.077 | 0.132 |
| A 0.67 nm molecule that hardly evaporates | 0.71 | 0.107 | 0.203 | 0.163 |

<a id="theory-5.1.3-p32"></a>
Both fail step 2, so a quoted growth rate must carry its size, and our 15% is conditional. A rate averaged over the same range, distance divided by crossing time, does far better. The 0.67 nm molecule passes from 10 to 20 nm, where $g$ changes by only 7%. The simulations of Tuovinen et al. also show the smallest clusters growing fastest [[4]](#tuovinen "Tuovinen et al. (2022) · p. 15076 · Growth rate larger at smaller diameters because each added molecule enlarges a small cluster relatively more.").

### When the formula fails

<a id="theory-5.1.3-p33"></a>
For our 15%, two failures matter most: a growth rate that changes with size, checked above, and collisions among the clusters themselves. The table groups the conditions by what they change. Examples follow in the same order.

| Condition broken | What goes wrong | Error in the result | What to do |
| --- | --- | --- | --- |
| **Changes the survival $P$** | | | |
| Growth rate changes with size | Near $2r^*$ evaporation slows clusters and some step back at random; a molecule’s own size speeds the smallest | $P$ too high or too low, depending on where GR was measured | Start well above $2r^*$ and follow the [check](#theory-5.1.3-p27) |
| Growth rates are not shared | The mean rate misjudges survival | $P$ too high at a weak sink, too low at a strong one | Calculate $P$ for each rate, then average |
| Clusters collide with each other | Growth and loss are both incomplete | $P$ too high | Simulate the whole cluster population |
| Charge or van der Waals forces attract clusters to particles | The sink is larger than calculated | $P$ too high | Use a kernel that includes the attraction |
| Some collisions do not stick | The sink is smaller than calculated | $P$ too low | Multiply CoagS by the sticking fraction |
| Air mixes in or out | Clusters are diluted as well as scavenged | $P$ too high | Add the dilution rate to CoagS if the incoming air holds no clusters |
| Diameter types differ | The race starts and ends at the wrong sizes | $P$ too high or too low | Convert every size to one type |
| **Changes the step from $P$ to a rate** | | | |
| Conditions are not steady | Rates compared at one moment mislead | $J(D_2)/J(D_1)$ below $P$ while formation increases, above it while formation falls | Compare rates separated by the growth time |
| Clusters are lost below $D_1$ | The barrier flux is not $J(D_1)$ | $J(D_2)$ too high | Use a rate measured at $D_1$ |
| **Changes the reading of a count** | | | |
| Existing particles cross the threshold, by taking up vapor or by [activation](../thermodynamics/kappa-kohler-activation.md) into droplets | The count rises without formation | Formation looks too fast | Trace the flux back to the smallest sizes, adding the losses |
| The counter is imperfect | It misses some particles above $D_2$ | Formation looks too slow | Correct the count for detection efficiency |

<a id="theory-5.1.3-p34"></a>
**Growth rates are not shared.** Let half of the clusters passing 1.5 nm grow at 1 nm h⁻¹ and half at 4, so the mean is 2.5.

```python
print("half at 1 and half at 4 nm/h")
for factor in (1, 10):
    sink = factor * coagulation_sink
    mixed = (survival(1, sink) + survival(4, sink)) / 2
    shared = survival(2.5, sink)
    print(f"sink x{factor:<2d}  mixed {mixed:.2e}  mean rate {shared:.2e}")
```

```text
half at 1 and half at 4 nm/h
sink x1   mixed 2.08e-01  mean rate 2.23e-01
sink x10  mixed 4.27e-05  mean rate 3.09e-07
```

<a id="theory-5.1.3-p35"></a>
The mean rate predicts slightly too much survival in the original background and about 140 times too little in ten times that background, where nearly all survivors come from the fast half. The squaring rule fails too: doubling the original sink takes this group from 0.208 to 0.077, not to 0.208², or 0.043.

<a id="theory-5.1.3-p36"></a>
**Clusters collide with each other.** Tuovinen et al. simulated growth from 1.5 to 3 nm with and without such collisions. At a CS/GR near 10 nm⁻¹, collisions lowered survival from about 0.1 to about 0.03. Where CS/GR was below 7 nm⁻¹, they lowered it by more than a factor of ten, because a weaker sink leaves more clusters to collide, and merging removes more of them than faster growth saves [[4]](#tuovinen "Tuovinen et al. (2022) · p. 15080 · Simulated survival without and with cluster–cluster collisions, and why the effect grows when the condensation sink is low."). Our example’s equivalent CS/GR is about 8 nm⁻¹: its $\text{CoagS}(D_1)/\text{GR}$, 1.239 × 10⁻³ × 3600/2 = 2.23 nm⁻¹, divided by the [factor 0.2763](#theory-5.1.3-p25).

<a id="theory-5.1.3-p37"></a>
So if clusters are as numerous as in those simulations, our 15% is too high by a factor of three to ten or more. If your air holds about 3 × 10⁶ clusters below 3 nm per cm³, simulate the whole population instead. Only above that number was the effect considerable, and Beijing event days had about a tenth as many clusters and nucleation-mode particles, with large uncertainty [[4]](#tuovinen "Tuovinen et al. (2022) · p. 15083 · Concentration of sub-3 nm particles above which cluster–cluster collisions considerably lower simulated survival, and the lower, uncertain concentrations of cluster and nucleation mode particles in Beijing."). A formation rate alone does not give the concentration.

<a id="theory-5.1.3-p38"></a>
**Some collisions do not stick.** If only half of the collisions stick, the sink halves and survival rises from 0.154 to 0.392.

<a id="theory-5.1.3-p39"></a>
**Diameter types differ.** Our kernel uses the geometric diameter. The [Beijing measurements](#theory-5.1.3-p43) size the smallest particles by their [electrical mobility](../properties/electrical-mobility.md#theory-3.6) [[3]](#cai "Cai et al. (2022) · pp. 14572, 14575 · Diameters stated as electrical mobility diameter.") [[4]](#tuovinen "Tuovinen et al. (2022) · p. 15076 · Particle sizes measured with a scanning mobility particle sizer."). As an illustration, making both sizes 0.3 nm smaller changes 0.154 to 0.087, and 0.3 nm larger to 0.224.

<a id="theory-5.1.3-p40"></a>
**Conditions are not steady.** While formation is increasing, comparing both rates at one moment makes survival look too low. Tuovinen et al. compare rates separated by the growth time [[4]](#tuovinen "Tuovinen et al. (2022) · p. 15076, Eqs. 14–15 · Formation rates compared after a delay equal to the size step divided by the growth rate.").

### Use the fraction in Particula

<a id="theory-5.1.3-p41"></a>
Supply $P$ as the survival factor when your rate describes clusters at $D_1$, your model adds particles at $D_2$ and formation is steady. Leave the factor at 1, its default, if the rate was already measured at $D_2$, or you will count the loss twice. Particula’s [nucleation strategies](../../guide/processes/nucleation.md) multiply a rate law by this factor. That guide calls the factor $S$. Here $S$ is the saturation ratio.

<a id="theory-5.1.3-p42"></a>
The [Nucleation Discussion](nucleation-equations.md#survival-to-detectable-and-model-resolved-sizes) gives an older formula, its Equation 10, with a condensation sink $\text{CS}'$ and a $\gamma$ that is not our evaporation frequency. It agrees with [Equation 5.1.3.3](#theory-5.1.3-eq3) only if $m=-2$ and $\gamma\,\text{CS}'$ equals $\text{CoagS}(D_1)\,D_1^2$. Matched that way, it gives 0.188 at 2 nm h⁻¹, against 0.154 from the kernel.

### Against measurements

<a id="theory-5.1.3-p43"></a>
Two studies tested the formula at one station in Beijing. The first found that median survival over 65 event days matched theory on average from 1.4 to 100 nm [[3]](#cai "Cai et al. (2022) · p. 14575 and pp. 14579, 14582 · Event days at the Beijing station, and agreement of measured and theoretical medians."). The second, by Tuovinen et al., found that for the smallest clusters in polluted air the formula predicts too few survivors. The studies share several authors, so the tests are not independent.

<a id="theory-5.1.3-p44"></a>
The second study sorted its results by CS/GR, with the condensation sink of sulfuric acid vapor [[4]](#tuovinen "Tuovinen et al. (2022) · pp. 15073–15076 · Condensation sink of sulfuric acid and the Beijing formation rates."). The table gives its observed medians for growth from 1.5 to 3 nm [[4]](#tuovinen "Tuovinen et al. (2022) · p. 15080 · Theoretical and observed survival from 1.5 to 3 nm at two values of CS/GR."). We calculated the middle columns for constant growth with [Equation 5.1.3.7](#theory-5.1.3-eq7). It should take the diameter of the acid molecule, but we used the study’s 0.6714 nm acid–dimethylamine pair, the one it simulated. Its own predictions are close, 0.1 and 0.01.

| CS/GR (nm⁻¹) | $\text{CoagS}(D_1)/\text{GR}$ (nm⁻¹) | $P$ from Eq. 5.1.3.3 | Observed median |
| ---: | ---: | ---: | ---: |
| 10 | 2.8 | 0.095 | about 0.2 |
| 20 | 5.5 | 0.009 | about 0.2 |

<a id="theory-5.1.3-p45"></a>
The formula falls tenfold between the rows but the observed median stays near 0.2. A smaller molecule of 0.60 nm would raise the calculated values to 0.14 and 0.020, which still fall. The medians come from different days, so this is not a controlled doubling of the sink. Collisions among clusters would widen the gap, because they lower survival.

<a id="theory-5.1.3-p46"></a>
From 3 to 6 nm most measurements lie below the theory, which errors in growth or loss rates could explain. For the smallest clusters at high CS/GR the authors doubt that, because the sink would have to be under half its estimate, or growth over twice as fast. Clusters may be captured less effectively than assumed, or grow faster away from the station, and choosing clear event days favors high survival [[4]](#tuovinen "Tuovinen et al. (2022) · pp. 15085–15086 · Comparison in three size ranges, changes needed in sink or growth rate, possible explanations and event selection."). A small, much faster fraction of clusters would also help.

### Back to the counter

<a id="theory-5.1.3-p47"></a>
Clustering produces countable particles when clusters cross their barrier and outgrow scavenging. Our 15% and 2.4% assume constant growth and no collisions among the clusters. The size of a 0.67 nm molecule alone could move the 15% to 11% or 20%, and numerous clusters could cut it several-fold. In Beijing, one study found that median survival matched the formula on average from 1.4 to 100 nm. Another found more of the smallest clusters surviving in polluted air than it predicts.

> A little more vapor can open the first gate. State the size with every formation rate. When formation is steady, multiply by the survival probability to move the rate to a larger size. That probability depends on the ratio of coagulation sink to growth rate, added up over the sizes in between. Halve the growth rate at the same sink, or double the sink at the same growth rate, and that probability is squared.

<a id="theory-5.1.3-p48"></a>
What sets the collision rate between a cluster and a larger particle, and why is a 1.5 nm cluster caught so much faster than one of 3 nm? [Section 5.2](coagulation-statistics.md#theory-5.2.1) takes up that question.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). Chapter 11, pp. 450–467 and 481–482, with Eqs. 11.2–11.3, 11.13, 11.18, 11.35, 11.47, 11.51–11.56, 11.64–11.65, 11.69–11.70 and 11.73–11.74, and Tables 11.1 and 11.4. The printed Eq. 11.64 is evaluated here with our own critical size. Return to [the work of formation](#theory-5.1.1-p3), [the critical cluster](#theory-5.1.1-p4), [the tabulated water cluster](#theory-5.1.1-p10), [the capillarity approximation](#theory-5.1.1-p13), [atmospheric vapors](#theory-5.1.1-p14), [the cluster balance](#theory-5.1.2-p2), [evaporation against growth](#theory-5.1.2-p3), [the imaginary population](#theory-5.1.2-p6), [the steady flux](#theory-5.1.2-p8), [detailed balance](#theory-5.1.2-p11), [the end conditions](#theory-5.1.2-p14), [the steep rate](#theory-5.1.2-p16), [the two classical rates](#theory-5.1.2-p17), [growth rates](#theory-5.1.3-p2), [cluster lifetimes](#theory-5.1.3-p19) or [the molecular-size factor](#theory-5.1.3-p29).

<a id="tb"></a>
[2] Tinja Olenius, with a contribution by O. Pakarinen (2022). “Nucleation: Formation of New Particles from Gases by Molecular Clustering.” In David Topping and Michael Bane, eds., *Introduction to Aerosol Modelling: From Theory to Code*, Chapter 6. Wiley. [ISBN 9781119625650](https://books.google.com/books?vid=ISBN9781119625650). Pp. 223–224 and 229. Return to [errors from the liquid drop](#theory-5.1.1-p13), [barrierless clustering](#theory-5.1.1-p14) or [the reporting size](#theory-5.1.2-p19).

<a id="cai"></a>
[3] Runlong Cai, Chenjuan Deng, Dominik Stolzenburg, Chenxi Li, Junchen Guo, Veli-Matti Kerminen, Jingkun Jiang, Markku Kulmala and Juha Kangasluoma (2022). “Survival probability of new atmospheric particles: closure between theory and measurements from 1.4 to 100 nm.” *Atmospheric Chemistry and Physics* 22, 14571–14587. [doi:10.5194/acp-22-14571-2022](https://doi.org/10.5194/acp-22-14571-2022). Eqs. 1, 3 and 8–10, pp. 14573–14574, and pp. 14572, 14575, 14579 and 14582. Return to [the survival integral](#theory-5.1.3-p4), [steady formation](#theory-5.1.3-p6), [the diameter definition](#theory-5.1.3-p39) or [the 65 event days](#theory-5.1.3-p43).

<a id="tuovinen"></a>
[4] Santeri Tuovinen, Runlong Cai, Veli-Matti Kerminen, Jingkun Jiang, Chao Yan, Markku Kulmala and Jenni Kontkanen (2022). “Survival probabilities of atmospheric particles: comparison based on theory, cluster population simulations, and observations in Beijing.” *Atmospheric Chemistry and Physics* 22, 15071–15091. [doi:10.5194/acp-22-15071-2022](https://doi.org/10.5194/acp-22-15071-2022). Eqs. 2–4, p. 15073, Eq. 12, p. 15074, Table 1, p. 15075, Eqs. 14–15, p. 15076, and pp. 15080, 15083 and 15085–15086. The monomer diameter is our calculation from Table 1. The closed form is credited there to Lehtinen et al. (2007), which we did not consult directly. Return to [the closed form](#theory-5.1.3-p8), [the time lag](#theory-5.1.3-p40), [the diameter definition](#theory-5.1.3-p39), [survival near 1.5 to 3 nm](#theory-5.1.3-p44), [the two sinks](#theory-5.1.3-p24), [the monomer diameter](#theory-5.1.3-p25), [faster growth of the smallest clusters](#theory-5.1.3-p32), [simulated cluster collisions](#theory-5.1.3-p36), [how numerous clusters must be](#theory-5.1.3-p37) or [possible explanations](#theory-5.1.3-p46).
