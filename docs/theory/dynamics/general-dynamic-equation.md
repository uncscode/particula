---
theorySection: true
theorySymbols:
  D: diameter@theory-5.3.1-p1
  n: number-spectrum@theory-5.3.1-p1
  t: local-time@theory-5.3.1-p1
  G: local-growth-rate@theory-5.3.1-p1
  J: local-size-flux@theory-5.3.1-p2
  v: local-particle-volume@theory-5.3.2-p6
  S: local-source-rate@theory-5.3.2-p2
  λ: local-loss-rate@theory-5.3.2-p2
  Q: local-net-collision-rate@theory-5.3.2-p2
  K: local-pair-kernel@theory-5.3.2-p6
  u: local-partner-volume@theory-5.3.2-p6
  N: number-concentration@theory-5.3.3-p1
  i: bin-index@theory-5.3.3-p1
  B: local-net-births@theory-5.3.3-p1
  f: local-split-share@theory-5.3.3-p6
  C: local-step-share@theory-5.3.4-p1
  s: local-peak-spread@theory-5.3.4-p3
  j: local-step-number@theory-5.3.4-p4
  Δ: local-bin-width@theory-5.3.3-p3
  δ: local-time-step@theory-5.3.4-p1
description: Follow a growing peak of particles through a budget by size, and learn which part of its widening is real and which part a model's size bins added.
---

# 5.3 General dynamic equation and size discretization

<a id="theory-5.3"></a>
<a id="theory-5.3-fig1"></a>
![A narrow peak of particles at 20 nm grows to 60 nm. The true peak at 60 nm is as narrow as before. Behind it stand model bins 2 nm wide whose peak is low and about nine times as wide.](../../images/general-dynamic-equation/toc.svg)

<a id="theory-5.3-p1"></a>
Plot how many particles there are at each diameter. In a cloud of new particles the curve has a narrow peak, here at 20 nm with a spread, or standard deviation, of 1 nm. The particles grow by 5 nm an hour. After eight hours a model that sorts them into size bins 2 nm wide gives a mean of 60 nm, which is right. It also gives a spread of 9 nm, which is wrong. Particles that all grow at the same speed stay as close in size as they were. The bins, not the air, widened this peak. In each short time step the model passes a share of every bin on to the next. It treats a bin as **well mixed** and forgets where in it a particle sits, so each move to the next bin blurs the peak a little more. A **budget** for each range of sizes lists what can really change it. Particles appear there, disappear, or grow across its edges, and growth never changes how many there are in all. But the count adds up even when the bins blur the peak. To see what they added, make the bins half as wide and the time step half as long, more than once. The blur fades. A real width stays.

## Knowledge graph

<a id="theory-5.3-fig2"></a>
![Concept map. A frame holds the whole budget. In its middle is one range of sizes that holds a number of particles. On the left, growth carries particles in from smaller sizes. On the right, growth carries them out to larger sizes. From above, particles are born in the range as new particles from vapor, from sprays or dust, by coagulation of smaller particles and as fragments of larger ones. Below, particles are lost from it by walls, settling and mixing with clean air, by coagulation and by breakup. From the frame an arrow leads down to a panel on a peak that gets wider. It is real if growth depends on size, if new particles kept forming, or if particles collide. It comes from the bins if it shrinks when the bins are halved.](../../images/general-dynamic-equation/graph.svg)

<a id="theory-5.3-p2"></a>
Begin with the box in the middle, one range of sizes. Growth crosses the map from left to right, in over the lower edge and out over the upper one. Particles are also born inside it and lost from it. The dashed frame holds the whole budget, and its equation is the **general dynamic equation** (GDE). A budget can give the right count and still the wrong width, so the lower panel asks why a peak got wider. The causes on the left are terms of the budget. The cause on the right belongs to the model. Finer bins and shorter time steps tell them apart.

<a id="theory-5.3.1"></a>
## 5.3.1 Continuity in size space

<a id="theory-5.3.1-p1"></a>
Line particles up by diameter $D$, in nm. How many there are at each size is their **size distribution**. Let $n(D,t)\,dD$ be the number in each cubic centimetre of air with a diameter between $D$ and $D+dD$ at time $t$, so that $n$ is a [number density per unit diameter](../properties/size-distributions.md#theory-3.1.1-p1) with the unit cm⁻³ nm⁻¹. Condensing vapor makes a particle larger, and its diameter rises at the **growth rate** $G=dD/dt$. In one chamber experiment new particles of about 2 nm grew by about 2 nm h⁻¹ [[1]](#seakins "Seakins et al. (2023) · Fig. 7.8, p. 257 · Two methods give 1.9 and 2.0 nm/h for one chamber event."). Ours grow by 5 nm h⁻¹.

<a id="theory-5.3.1-p2"></a>
Now count the particles that grow past one diameter. During a short time $dt$ everything within a distance $G\,dt$ below $D$ gets past, and that is $n\,G\,dt$ particles. The number that passes in each hour is the **flux** $J$.

<a id="theory-5.3.1-eq1"></a>
[Equation 5.3.1.1](#theory-5.3.1-eq1) · Particles growing past a size

$$
J(D,t)=G(D,t)\,n(D,t).
$$

<a id="theory-5.3.1-p3"></a>
The unit is nm h⁻¹ times cm⁻³ nm⁻¹, or cm⁻³ h⁻¹. [Section 5.1](nucleation-survival.md) uses the same flux for clusters, per second, and writes the growth rate as GR.

<a id="theory-5.3.1-p4"></a>
Take the range from 40 to 42 nm. Suppose that $n$ is 30 cm⁻³ nm⁻¹ at its lower edge and 20 at its upper edge. With $G=5$ nm h⁻¹, each hour 150 particles per cubic centimetre enter at the lower edge and 100 leave at the upper one. The range gains 50, although not one was formed. Divide by its width of 2 nm, and $n$ rises by 25 cm⁻³ nm⁻¹ each hour. Flux in minus flux out, divided by the width, becomes $-\partial J/\partial D$ for a very narrow range. The minus sign is there because a flux that rises with size takes out more than it brings in.

<a id="theory-5.3.1-eq2"></a>
[Equation 5.3.1.2](#theory-5.3.1-eq2) · Growth moves particles along the size axis

$$
\frac{\partial n}{\partial t}=-\frac{\partial(Gn)}{\partial D}
=-G\,\frac{\partial n}{\partial D}-n\,\frac{\partial G}{\partial D}.
$$

<a id="theory-5.3.1-p5"></a>
The first part on the right slides the whole distribution toward larger sizes. The second acts only when the growth rate changes with size. If larger particles grow faster, sizes draw apart, like cars that leave a slow stretch of road, and $n$ falls although no particle is lost. If they grow more slowly, sizes bunch up and $n$ rises.

<a id="theory-5.3.1-p6"></a>
Let larger particles grow faster, $G=0.1\,D$ with $G$ in nm h⁻¹ and $D$ in nm, which is 10% per hour at every moment. Start with 1000 cm⁻³ spread evenly from 10 to 20 nm. Each diameter doubles after $\ln2/0.1=6.9$ hours. The same 1000 particles now reach from 20 to 40 nm, so the density has halved from 100 to 50 cm⁻³ nm⁻¹. That is the second term at work, $-0.1\,n$ in every hour. This widening is real, and Figure 5.3.1.1 shows it. Width here means nanometres. On a logarithmic axis the block would only slide.

<a id="theory-5.3.1-fig1"></a>
![Two flat blocks of number density against diameter. The first runs from 10 to 20 nm at 100 per cubic centimetre per nm. The second runs from 20 to 40 nm at 50. Both have the same area, 1000 particles per cubic centimetre.](../../images/general-dynamic-equation/stretch.svg)

<a id="theory-5.3.1-p7"></a>
[**Figure 5.3.1.1.**](#theory-5.3.1-fig1) Growth in proportion to size, at the start and after 6.9 hours. Doubling every diameter doubles the width of the block and halves its height. The area is the number of particles, and it stays at 1000 cm⁻³.

<a id="theory-5.3.1-p9"></a>
Growth is therefore not a source. Add up Equation 5.3.1.2 over a range of sizes, and all that remains is the flux in at the bottom minus the flux out at the top.

<details class="theory-proof">
<summary>Show full derivation · The flux does not depend on how size is measured</summary>

<a id="theory-5.3.1-p8"></a>
Measure size by particle volume $v$ instead. The same particles are counted, so $n_v\,dv=n\,dD$. A particle whose diameter grows at the rate $G$ gains volume at the rate $G_v=G\,dv/dD$. The two conversions cancel in the flux. Multiply Equation 5.3.1.2 by $dD/dv$, which does not change with time at a fixed size, and the balance keeps its form.

<a id="theory-5.3.1-eq3" tabindex="-1"></a>
[Equation 5.3.1.3](#theory-5.3.1-eq3)

$$
G_v\,n_v=\left(G\,\frac{dv}{dD}\right)\left(n\,\frac{dD}{dv}\right)=G\,n=J,
\qquad
\frac{\partial n_v}{\partial t}=-\frac{\partial(G_v n_v)}{\partial v}.
$$

</details>

<a id="theory-5.3.2"></a>
## 5.3.2 Source, growth and collision terms

<a id="theory-5.3.2-p1"></a>
Growth moves particles through the edges of a size range. The other processes act inside it.

<a id="theory-5.3.2-eq1"></a>
[Equation 5.3.2.1](#theory-5.3.2-eq1) · The general dynamic equation

$$
\frac{\partial n}{\partial t}=-\frac{\partial(Gn)}{\partial D}+S-\lambda n+Q_\text{coag}+Q_\text{break}.
$$

<a id="theory-5.3.2-p2"></a>
The source $S(D,t)$ is the rate at which particles appear from outside, per nm of diameter, for example from a spray or from dust lifted off the ground. The loss rate $\lambda(D)$ covers particles that settle out, stick to a wall or leave with the air. In a short time $dt$ a share $\lambda\,dt$ of the particles of this size is lost. Collisions and breakup have terms of their own, $Q_\text{coag}$ and $Q_\text{break}$, each a net rate of gains minus losses. Every term has the unit of $n$ per hour, cm⁻³ nm⁻¹ h⁻¹.

**What each process does to the totals.** Coagulation and breakup change the count and keep the volume.

| Process | Number of particles | Volume of all particles | Place in the balance |
| --- | --- | --- | --- |
| Growth by vapor | no change | up | through the edges, upward |
| Evaporation | no change until particles vanish | down | through the edges, downward |
| New particles from vapor | up | up a little | in at the smallest size |
| Spray or dust | up | up | $S$ |
| [Coagulation](coagulation-statistics.md) | down by one per collision | no change | two sizes lose, a larger one gains |
| [Breakup](breakup-fragments.md#theory-5.5.1) | up | no change | one size loses, smaller ones gain |
| Settling, walls, mixing with clean air | down | down | $-\lambda n$ |

<a id="theory-5.3.2-p3"></a>
New particles from vapor can enter in two ways. Suppose that 100 cm⁻³ form each hour at the smallest size and grow by 5 nm h⁻¹. As a flux through the lowest edge they give the density there, $n=J/G=20$ cm⁻³ nm⁻¹. As a source in a lowest bin 2 nm wide they give $S=100/2=50$ cm⁻³ nm⁻¹ h⁻¹. Using both would count every new particle twice.

<a id="theory-5.3.2-p6"></a>
A collision joins two volumes, so its terms are simplest by volume. Let $n_v(v)\,dv$ be the number of particles in each cubic centimetre with a volume between $v$ and $v+dv$. The same particles are counted either way, so $n_v\,dv=n\,dD$. A particle of volume $v$ is made when one of volume $u$ meets one of volume $v-u$, and it is lost when it meets anything. How readily a pair meets is its [kernel](coagulation-statistics.md#theory-5.2.1) $K$, here in cm³ h⁻¹.

<a id="theory-5.3.2-eq2"></a>
[Equation 5.3.2.2](#theory-5.3.2-eq2) · Gain and loss by coagulation, per unit volume of particle

$$
Q_{\text{coag},v}=\frac12\int_0^v K(u,v-u)\,n_v(u)\,n_v(v-u)\,du-n_v(v)\int_0^\infty K(v,u)\,n_v(u)\,du.
$$

<a id="theory-5.3.2-p7"></a>
The first integral meets each pair twice, once from either partner, and the half corrects for that [[2]](#flagan "Flagan & Seinfeld (1988) · Eqs. 5.141–5.149, pp. 328–330 · Discrete and continuous balance with the factor of one half, coagulation loss and the growth term."). To use the result in Equation 5.3.2.1, multiply it by $dv/dD$.

<details class="theory-proof">
<summary>Show full derivation · A collision lowers the count by one and keeps the volume</summary>

<a id="theory-5.3.2-p8"></a>
Add the gain over all $v$ and call the second partner $w=v-u$. Each pair of partners then appears twice in the double integral, as $u$ with $w$ and as $w$ with $u$, and the volume of the product is $u+w$. The loss is the same integral without the half. For the volume, weight the gain by $u+w$ and the loss by $v$. Because $K$ is the same either way round, the two halves of the gain are equal and together match the loss.

<a id="theory-5.3.2-eq3" tabindex="-1"></a>
[Equation 5.3.2.3](#theory-5.3.2-eq3)

$$
\int_0^\infty Q_{\text{coag},v}\,dv=-\frac12\int_0^\infty\!\!\int_0^\infty K(u,v)\,n_v(u)\,n_v(v)\,du\,dv,
\qquad
\int_0^\infty v\,Q_{\text{coag},v}\,dv=0.
$$

<a id="theory-5.3.2-p9"></a>
Both results assume that the integrals are finite, so that nothing escapes to endless size.

</details>

### What widens a peak for real?

<a id="theory-5.3.2-p4"></a>
Three causes are common. The first is growth that is faster for larger particles, as in Figure 5.3.1.1. The second is formation that lasts. If new particles appear for two hours and grow by 5 nm h⁻¹, the first are 10 nm ahead of the last, and equal growth keeps them so. The third is coagulation. Two 60 nm particles make one of 76 nm, which sets up a shoulder beyond the peak while the peak itself loses particles. Our example has none of them.

<a id="theory-5.3.2-p10"></a>
The balance also assumes that all particles of one size grow at one rate. In real air [growth rates can differ](nucleation-survival.md). If half of ours grew by 4 nm h⁻¹ and half by 6, there would be two peaks after eight hours, at 52 and 68 nm. A model with one $G$ for each size cannot show that, however fine its bins.

<a id="theory-5.3.3"></a>
## 5.3.3 Section boundaries and remapping

<a id="theory-5.3.3-p1"></a>
Some models follow single particles. Most cut the size axis into **bins**, also called sections, and store one number for each. Let $N_i$ be the number of particles per cubic centimetre in bin $i$, and give its lower and upper edges the labels $i-\frac12$ and $i+\frac12$. Collect sources, losses, coagulation and breakup inside the bin in one net rate $B_i$, in cm⁻³ h⁻¹. Adding up Equation 5.3.2.1 across the bin gives its budget.

<a id="theory-5.3.3-eq1"></a>
[Equation 5.3.3.1](#theory-5.3.3-eq1) · Budget of one bin, and of all bins

$$
\frac{dN_i}{dt}=J_{i-1/2}-J_{i+1/2}+B_i,
\qquad
\frac{d}{dt}\sum_i N_i=J_\text{bottom}-J_\text{top}+\sum_i B_i.
$$

<a id="theory-5.3.3-p2"></a>
Nothing is approximate yet. What leaves one bin enters the next, so in the sum every inner flux appears once with a plus and once with a minus. Growth can change the total only at the two ends of the grid [[3]](#ketcheson "Ketcheson, LeVeque & del Razo (2020) · Approximate solvers notebook, finite volume methods · In conservation form the sum changes only through the boundary fluxes.").

<a id="theory-5.3.3-p3"></a>
The approximation comes with the flux, because it needs the density at an edge and the model knows only how many particles each bin holds. The simplest answer is the average density of the bin that the particles are leaving, $J_{i+1/2}=G\,N_i/\Delta$, where $\Delta$ is the bin width. This is the **upwind** rule. It treats every bin as well mixed. If growth or bin width changes with size, use $G$ at that edge and the width of the bin being left. If particles shrink, $G$ is negative and the bin being left is the one above, so use $N_{i+1}$.

<a id="theory-5.3.3-p4"></a>
Watch what that does at the top of a grid. Start 1000 particles per cubic centimetre in a peak at 20 nm with a standard deviation of 1 nm, and let them grow by 5 nm h⁻¹. In each short time step the model passes on 2% of every bin. Let the grid end at 60 nm and count the particles that leave.

**Share of the particles that have grown past 60 nm.** In truth they go through together at about eight hours. With bins, some arrive hours early, because a mixed bin passes on some particles that have only just come in.

| Bin width | After 6 h | After 7 h | After 8 h |
| --- | ---: | ---: | ---: |
| exact | 0% | 0% | 50% |
| 0.5 nm | 0.7% | 12% | 49% |
| 1 nm | 3.9% | 20% | 49% |
| 2 nm | 10% | 27% | 49% |

<a id="theory-5.3.3-p5"></a>
In every one of these runs the particles kept and the particles gone add up to the number at the start. The count is right and the sizes are wrong. If losses depend on size, wrong sizes also give wrong losses, and the budget still closes. Report what leaves at the top, or it will look like a loss in the air. Section 5.3.4 works out how wide the blur is.

### Where does a merged particle go?

<a id="theory-5.3.3-p6"></a>
Collisions raise a second problem. Here models usually let one size stand for each bin. Particles of 40 and 30 nm merge into one of 45 nm, but the model may have only the sizes 40 and 50 nm. The new particle must then be split between them [[4]](#karl "Karl et al. (2022) · §2.6, p. 3987 · A particle from a collision that falls between two sections is partitioned between them."). Put a share $f$ of the new particle at the smaller size and the rest at the larger one. Call the volumes of the two sizes $v_\text{a}$ and $v_\text{b}$, and the volume of the merged particle $v$. Two shares can keep two totals, the count and the volume.

<a id="theory-5.3.3-eq2"></a>
[Equation 5.3.3.2](#theory-5.3.3-eq2) · Splitting a particle between two sizes

$$
f=\frac{v_\text{b}-v}{v_\text{b}-v_\text{a}},
\qquad
f\,v_\text{a}+(1-f)\,v_\text{b}=v.
$$

<a id="theory-5.3.3-p7"></a>
Here $v$ is in proportion to $40^3+30^3=91{,}000$, so $f=(125{,}000-91{,}000)/(125{,}000-64{,}000)=0.56$. The count and the volume come out right, but other totals do not. The surface is 1% too low, and the sum of $D^6$, which sets how much light such small particles scatter, is 11% too high. This move is a **remapping**, and each one widens the distribution a little.

<details class="theory-proof">
<summary>Show a worked check · One merged particle on two sizes</summary>

<a id="theory-5.3.3-p8"></a>
Ask for shares $f$ and $f'$ that keep the count and the volume. The count needs the first condition below and the volume needs the second. Put $f'=1-f$ into the second and solve for $f$ to get Equation 5.3.3.2. The code then compares four totals with the true particle.

<a id="theory-5.3.3-eq3" tabindex="-1"></a>
[Equation 5.3.3.3](#theory-5.3.3-eq3)

$$
f+f'=1,
\qquad
f\,v_\text{a}+f'\,v_\text{b}=v.
$$

```python
low, high = 40.0**3, 50.0**3  # diameters cubed stand for volume
merged = 40.0**3 + 30.0**3
share = (high - merged) / (high - low)
print(f"merged diameter {merged ** (1 / 3):.1f} nm")
print(f"to 40 nm {share:.3f}, to 50 nm {1 - share:.3f}")
for name, power in (("count", 0), ("volume", 3), ("surface", 2), ("D^6", 6)):
    split = share * 40.0**power + (1 - share) * 50.0**power
    print(f"{name:8} {split / merged ** (power / 3):.3f} of the true value")
```

```text
merged diameter 45.0 nm
to 40 nm 0.557, to 50 nm 0.443
count    1.000 of the true value
volume   1.000 of the true value
surface  0.988 of the true value
D^6      1.111 of the true value
```

</details>

### Can the bins move instead?

<a id="theory-5.3.3-p9"></a>
A model can also let its bins grow with the particles. Each bin keeps its particles and takes on their new size, so growth adds no blur. But new small particles then find no bin waiting for them [[4]](#karl "Karl et al. (2022) · §2.6, pp. 3986–3987 · Splitting between fixed sections causes numerical diffusion. A full moving structure causes problems when new particles form.").

<a id="theory-5.3.3-p10"></a>
Particula uses both moving and fixed sizes. Condensation keeps the count of each bin and moves its size, so the blur described next does not arise there. Binned coagulation keeps the sizes and changes the counts. Check the total volume after a run, even when all particles have the same composition.

In [this one-hour calculation](https://github.com/uncscode/particula/issues/2283), a million particles per cubic centimetre around 40 nm in diameter coagulate on a diameter grid from 4 to 1000 nm. Using the distance to the next size as each bin’s width lost 13% of the volume with 64 sizes. Splitting each interval equally between its neighbors reduced the loss to 0.41% with 64 sizes and 0.024% with 256. On a very coarse grid, errors can cancel. Refine the spacing and check for products beyond the largest size separately.

<a id="theory-5.3.4"></a>
## 5.3.4 Positivity, numerical diffusion and stiffness

### How much do bins widen a peak?

<a id="theory-5.3.4-p1"></a>
Return to growth through fixed bins and the upwind rule. A bin stores how many particles it holds and forgets where they sit. A particle that has just come in at the bottom is as likely to be passed on as one that is about to leave at the top. In a time step $\delta t$ the flux $G\,N_i/\Delta$ carries off the share $C$ of each bin.

<a id="theory-5.3.4-eq1"></a>
[Equation 5.3.4.1](#theory-5.3.4-eq1) · One step of growth with mixed bins

$$
N_i^\text{new}=(1-C)\,N_i+C\,N_{i-1},
\qquad
C=\frac{G\,\delta t}{\Delta}.
$$

<a id="theory-5.3.4-p2"></a>
Follow one particle. In each step it either stays or jumps a whole bin, by chance. To grow by 40 nm through bins of 2 nm it makes 20 jumps on average, but some particles make 15 and others 25. Random counts like these have a spread of about the square root of their mean, here 4.5 jumps or 9 nm.

<a id="theory-5.3.4-p3"></a>
That is where the wide peak in the opening came from. Let $s$ be the spread of the peak in nm, the standard deviation of the bin middles, each weighted by its count $N_i$. At the start it is $s_0$. Suppose that all sizes grow equally fast and all bins are equally wide. For shrinking particles, use the size of $G$ without its sign.

<a id="theory-5.3.4-eq2"></a>
[Equation 5.3.4.2](#theory-5.3.4-eq2) · Spread of the peak in the model

$$
s^2=s_0^2+(1-C)\,G\,t\,\Delta.
$$

<a id="theory-5.3.4-p5"></a>
For short steps $C$ is small. Multiply the distance grown by the bin width and take the square root, $\sqrt{G\,t\,\Delta}$. That is the spread the bins add. How fast the particles grew does not matter. Spreads combine through their squares, so a real 3 nm and an added 9 nm make 9.5 nm. The upwind rule acts like a diffusion with the coefficient $G\Delta/2$ [[5]](#langtangen "Langtangen & Linge (2017) · §4.1.4, p. 332 · Upwind differences equal centred differences plus an artificial diffusion v Δx/2."), so its blur is called **numerical diffusion**.

**A peak with a spread of 1 nm, grown from 20 to 60 nm.** Each time step passes on 2% of every bin, so $C=0.02$. All of the runs hold 1000 particles in each cubic centimetre and end at the right mean size. The exact peak keeps its spread of 1 nm and its height of 399, as Figure 5.3.4.1 shows.

| Bin width | Average number of jumps | Spread in the model | Equation 5.3.4.2 | Peak height (cm⁻³ nm⁻¹) |
| --- | ---: | ---: | ---: | ---: |
| 2 nm | 20 | 8.93 nm | 8.91 nm | 45 |
| 1 nm | 40 | 6.35 nm | 6.34 nm | 63 |
| 0.5 nm | 80 | 4.54 nm | 4.54 nm | 88 |
| 0.25 nm | 160 | 3.29 nm | 3.29 nm | 121 |

<a id="theory-5.3.4-fig1"></a>
![Number density against diameter after eight hours. The exact peak at 60 nm is narrow and tall, cut off by the top of the chart. The model peaks for bins of 0.5 nm, drawn as a line, and of 2 nm, drawn as steps, have their mean at 60 nm but are low and wide.](../../images/general-dynamic-equation/blur.svg)

<a id="theory-5.3.4-p6"></a>
[**Figure 5.3.4.1.**](#theory-5.3.4-fig1) The peak after eight hours, with and without bins. Its true spread is still 1 nm. Bins of 0.5 nm make it 4.5 nm, and bins of 2 nm make it 8.9 nm. Equation 5.3.4.2 predicts this, since 40 nm of growth in 2 nm bins adds about $\sqrt{40\times2}=9$ nm. The mean is 60 nm in every case. The widest one tops out just below it because its tail is longer toward large sizes.

<a id="theory-5.3.4-p16"></a>
When growth depends on size, it changes the blur along with the peak. If larger particles grow faster, the blur is stretched, and Equation 5.3.4.2 gives too little. If they grow more slowly, the blur is squeezed, and the equation gives too much. Take $G=0.1\,D$ again, from 20 to 60 nm. The true spread rises from 1 to 3 nm. With 2 nm bins, and the 40 nm grown in place of $G\,t$, the equation predicts 9 nm, but the model gives 16. The model also takes the growth rate at the upper edge of each bin, so its particles grow a little too fast and end at a mean of 62 nm.

<a id="theory-5.3.4-p10"></a>
Bins usually widen with size. One community model runs with 120 bins from 1 nm to 1 µm, each 6% wider than the last [[4]](#karl "Karl et al. (2022) · §2.6, p. 3987 · Plume simulations use 120 size sections from 0.001 to 1.0 µm, evenly spaced on a logarithmic scale."). Averaged over the distance grown from 20 to 60 nm, such bins are 2.3 nm wide. With that width Equation 5.3.4.2 estimates a spread of 9.6 nm for our peak. Our own upwind run on such bins, not that model, gives 10 nm.

<details class="theory-proof">
<summary>Show full derivation and code · Counting random jumps</summary>

<a id="theory-5.3.4-p4"></a>
After $j$ steps the number of jumps follows a binomial distribution, because each step is an independent chance $C$. Its mean is $jC$ and its variance is $jC(1-C)$. Each jump covers $\Delta$, and $j\,C\,\Delta=Gt$.

<a id="theory-5.3.4-eq3" tabindex="-1"></a>
[Equation 5.3.4.3](#theory-5.3.4-eq3)

$$
\text{mean growth}=jC\Delta=Gt,
\qquad
\text{variance}=jC(1-C)\Delta^2=(1-C)\,G\,t\,\Delta.
$$

<a id="theory-5.3.4-p7"></a>
The variance adds to the starting variance $s_0^2$. Reading sizes from the middle of each bin adds about $\Delta^2/12$ more, which is why the model value for 2 nm lies slightly above the rule. An implicit step takes what leaves from the new counts, $(1+C)N_i^\text{new}=N_i+C\,N_{i-1}^\text{new}$. A particle may then jump more than once. At each bin it stops with the chance $1/(1+C)$ or moves on with the chance $C/(1+C)$. The number of jumps in a step has the mean $C$ and the variance $C(1+C)$, so $1-C$ becomes $1+C$. The code moves $C=0.02$ of each bin per explicit step.

```python
import numpy as np
from scipy.stats import norm

growth, hours, start = 5.0, 8.0, 1000.0  # nm/h, h, particles per cm3


def grow(width, top=120.0, share=0.02):
    edges = np.arange(10, top + width / 2, width)
    count = start * np.diff(norm.cdf(edges, 20, 1))
    steps = round(growth * hours / (share * width))
    gone = [0.0]
    for _ in range(steps):
        moved = share * count
        count -= moved
        count[1:] += moved[:-1]
        gone.append(gone[-1] + moved[-1])
    return edges, count, np.array(gone)


def spread(edges, count):
    middle = (edges[1:] + edges[:-1]) / 2
    mean = count @ middle / count.sum()
    return mean, np.sqrt(count @ (middle - mean) ** 2 / count.sum())


def volume(edges, count):
    middle = (edges[1:] + edges[:-1]) / 2
    exact = start * (60**3 + 3 * 60)  # mean cube of the narrow peak
    return count @ middle**3 / exact - 1


print("bin nm jumps  mean nm  spread nm  rule nm  peak per nm  volume")
for width in (2, 1, 0.5, 0.25):
    edges, count, _ = grow(width)
    mean, wide = spread(edges, count)
    rule = np.sqrt(1 + growth * hours * width * 0.98)
    print(f"{width:6} {growth * hours / width:5.0f} {mean:8.1f} {wide:10.2f}"
          f" {rule:8.2f} {count.max() / width:12.0f}"
          f" {volume(edges, count):+7.1%}")

print("\nshare past 60 nm after 6, 7 and 8 h, and budget")
for width in (2, 1, 0.5):
    _, count, gone = grow(width, top=60)
    time = np.linspace(0, hours, len(gone))
    early = np.interp((6, 7, 8), time, gone / start)
    print(f"{width:6}", " ".join(f"{100 * s:5.1f}%" for s in early),
          f"  kept + gone = {count.sum() + gone[-1]:.4f}")
```

```text
bin nm jumps  mean nm  spread nm  rule nm  peak per nm  volume
     2    20     60.0       8.93     8.91           45   +6.6%
     1    40     60.0       6.35     6.34           63   +3.3%
   0.5    80     60.0       4.54     4.54           88   +1.6%
  0.25   160     60.0       3.29     3.29          121   +0.8%

share past 60 nm after 6, 7 and 8 h, and budget
     2  10.2%  26.7%  48.6%   kept + gone = 1000.0000
     1   3.9%  19.8%  49.0%   kept + gone = 1000.0000
   0.5   0.7%  12.2%  49.3%   kept + gone = 1000.0000
```

</details>

### Is the width real?

<a id="theory-5.3.4-p8"></a>
Make the bins half as wide and the time step half as long, so that $C$ stays the same, and run again. Write $s(\Delta)$ for the spread found with bins of width $\Delta$. In the finer run the bins add half as much to the square of the spread. So take twice the square from the finer run, subtract the square from the coarser one, and the square of the real spread is left. If you halve only the bins, $C$ doubles and the result is wrong, too small for the step of Equation 5.3.4.1 and too large for the implicit step described below.

<a id="theory-5.3.4-eq4"></a>
[Equation 5.3.4.4](#theory-5.3.4-eq4) · Real spread from two runs

$$
s_\text{real}^2\approx2\,s^2(\Delta/2)-s^2(\Delta).
$$

<a id="theory-5.3.4-p9"></a>
Try it on a peak that really is wider. Let the particles form over two hours instead of all at once, and then grow to a mean of 60 nm. The first are 10 nm ahead of the last, which gives a true spread of 3.1 nm. Each batch is blurred by the distance it has grown, on average still 40 nm, so the bins add as much as before. The model gives 9.39 nm with 2 nm bins and 6.97 nm with 1 nm bins. Equation 5.3.4.4 gives $2\times6.97^2-9.39^2=9.0$ nm², a real spread of 3.0 nm.

<a id="theory-5.3.4-fig2"></a>
![The square of the spread against bin width from 0 to 2 nm. Two straight parallel lines rise to the right. The lower one, for particles formed at once, meets zero bin width at 1. The upper one, for formation over two hours, meets it at 9.3. The parts at zero bin width are marked real, and the rise is marked as added by the bins.](../../images/general-dynamic-equation/test.svg)

<a id="theory-5.3.4-p15"></a>
[**Figure 5.3.4.2.**](#theory-5.3.4-fig2) What stays when the bins shrink. Small circles and squares are model runs, all with $C=0.02$. The rise belongs to the bins. The height at zero bin width is the real part. The large marks there are the exact values, 1 nm² for particles formed at once and 9.3 nm² for those formed over two hours.

<a id="theory-5.3.4-p18"></a>
One pair of runs can still mislead. With $G=0.1\,D$ the added part is not quite in proportion to the bin width, because the growth rate is taken at the edge of a bin.

**Growth of 10% per hour from 20 to 60 nm.** The true spread is 3 nm, and its square is 9 nm².

| Bin width | Spread in the model | Equation 5.3.4.4 with the run above | Real spread |
| --- | ---: | ---: | ---: |
| 2 nm | 16.23 nm | | |
| 1 nm | 11.50 nm | 1.3 nm² | 1.2 nm |
| 0.5 nm | 8.35 nm | 7.2 nm² | 2.7 nm |
| 0.25 nm | 6.26 nm | 8.5 nm² | 2.9 nm |

<a id="theory-5.3.4-p21"></a>
With bins of 1 nm in place of 2 nm the spread is 29% smaller. Blur alone would shrink by the same 29%, because its square halves. So this pair seems to say that nothing is real, although the true spread is three times what it was at the start. Bins that widen with size can mislead too. For growth of 5 nm h⁻¹ on 6% bins the first pair gives −2.6 nm², which is impossible. The next two give 0.1 and 0.8 nm², and the truth is 1.

<a id="theory-5.3.4-p20"></a>
Finer bins cannot show whether the growth law or the sources put into the model are right. Only measurements can.

<details class="theory-proof">
<summary>Show the true spreads and the code · Two peaks that really widen</summary>

<a id="theory-5.3.4-p17"></a>
Sizes spread evenly over a width $a$ have the variance $a^2/12$. Two hours of formation at 5 nm h⁻¹ make $a=10$ nm. With $G=0.1\,D$ every diameter is multiplied by the same factor, here 3, and so is the spread.

<a id="theory-5.3.4-eq5" tabindex="-1"></a>
[Equation 5.3.4.5](#theory-5.3.4-eq5)

$$
\text{lasting formation: }\sqrt{1^2+10^2/12}=3.06\ \text{nm},
\qquad
\text{10\% per hour: }3\times1=3\ \text{nm}.
$$

<a id="theory-5.3.4-p24"></a>
Run this code after the code above, which defines `np`, `norm`, `start` and `spread`. It applies Equation 5.3.4.4 to each pair of runs. The last line compares an explicit with an implicit step.

```python
def run(edges, rate, hours, forming=0.0, share=0.02, implicit=False):
    """Growth at rate(D) nm/h; particles form during the first hours."""
    width = np.diff(edges)
    peak = start * np.diff(norm.cdf(edges, 20, 1))
    speed = rate(edges[1:])  # at the upper edge of each bin
    steps = int(np.ceil(round(hours * (speed / width).max() / share, 6)))
    step = hours / steps
    moves = speed * step / width
    count = np.zeros_like(peak) if forming else peak.copy()
    for number in range(steps):
        if number * step < forming:
            count += peak * step / forming
        if implicit:
            entering = 0.0
            for i, c in enumerate(moves):
                count[i] = (count[i] + entering) / (1 + c)
                entering = c * count[i]
        else:
            moved = moves * count
            count -= moved
            count[1:] += moved[:-1]
    return spread(edges, count)


def steady(d):
    return 5.0 + 0 * d


def rising(d):
    return 0.1 * d


equal = [np.arange(10, 201, width) for width in (2, 1, 0.5, 0.25)]
wider = [10 * 10 ** (np.arange(1.3 * n + 1) / n) for n in (40, 80, 160, 320)]
cases = {
    "formation for 2 h, bins 2 to 0.25 nm": (equal, steady, 9.0, 2.0),
    "10% per hour, bins 2 to 0.25 nm": (equal, rising, np.log(3) / 0.1),
    "5 nm per hour, 40 to 320 bins per decade": (wider, steady, 8.0),
}
results = {}
for name, (grids, *setup) in cases.items():
    runs = [run(edges, *setup) for edges in grids]
    wide = results[name] = [s for _, s in runs]
    real = [2 * b**2 - a**2 for a, b in zip(wide, wide[1:])]
    print(name)
    print("  mean nm         ", *(f"{mean:6.1f}" for mean, _ in runs))
    print("  spread nm       ", *(f"{s:6.2f}" for s in wide))
    print("  real nm2, pairs        ", *(f"{r:6.2f}" for r in real))
print("2 nm bins, C = 0.5: explicit "
      f"{run(equal[0], steady, 8.0, share=0.5)[1]:.1f} nm, implicit "
      f"{run(equal[0], steady, 8.0, share=0.5, implicit=True)[1]:.1f} nm")
```

```text
formation for 2 h, bins 2 to 0.25 nm
  mean nm            60.0   60.0   60.0   60.0
  spread nm          9.39   6.97   5.38   4.37
  real nm2, pairs           9.12   9.29   9.32
10% per hour, bins 2 to 0.25 nm
  mean nm            62.0   61.0   60.5   60.2
  spread nm         16.23  11.50   8.35   6.26
  real nm2, pairs           1.34   7.15   8.54
5 nm per hour, 40 to 320 bins per decade
  mean nm            61.2   60.6   60.3   60.1
  spread nm          9.98   6.97   4.93   3.54
  real nm2, pairs          -2.61   0.13   0.79
2 nm bins, C = 0.5: explicit 6.4 nm, implicit 11.0 nm
```

</details>

### How long may a time step be?

<a id="theory-5.3.4-p11"></a>
A step cannot pass on more particles than a bin holds. In Equation 5.3.4.1 that means $C\le1$. With 2 nm bins and 5 nm h⁻¹ the longest step is 0.4 h, or 24 minutes. A longer one leaves negative counts, which no air can contain. Keeping counts at zero or above is called **positivity**. Every other loss draws on the same bin. In the next equation $\lambda_\text{all}$ is the rate of all of them together, including losses by coagulation and breakup.

<a id="theory-5.3.4-eq6"></a>
[Equation 5.3.4.6](#theory-5.3.4-eq6) · Limit on the step in every bin

$$
\delta t\left(\frac{|G|}{\Delta}+\lambda_\text{all}\right)\le1.
$$

<a id="theory-5.3.4-p12"></a>
Small particles make this tight. In the example air of [Section 5.1](nucleation-survival.md), clusters of 1.5 nm are lost to larger particles at 1.24 × 10⁻³ s⁻¹, or 4.5 h⁻¹. That loss, called CoagS there, belongs to $Q_\text{coag}$ in Equation 5.3.2.1. With 2 nm bins the limit falls from 24 minutes to $1/(2.5+4.5)$ h, just over 8.5 minutes.

<a id="theory-5.3.4-p22"></a>
The clusters soon settle into a balance between formation and loss, while the peak at 60 nm takes hours to move. Yet they still cap the step for the whole model. When a fast process that has already settled sets the step for a slow one, the problem is **stiff**.

<a id="theory-5.3.4-p13"></a>
An implicit step avoids the limit. It works out what leaves a bin from the new count, which can then never fall below zero. The price is more blur. The factor $1-C$ in Equation 5.3.4.2 becomes $1+C$, as the derivation there shows. With 2 nm bins and $C=0.5$ the spread is 11 nm, against 6.4 nm for the explicit step of Equation 5.3.4.1. As the steps get shorter, both approach 9 nm, the blur of the bins themselves.

<a id="theory-5.3.4-p14"></a>
Before you trust a modeled size distribution, do three things.

1. **Close both budgets.** The number may change only by sources, losses, collisions, breakup and what crosses the two ends of the grid. The volume may change only by sources, losses, condensed vapor and what crosses the ends. Take the condensed vapor from the gas or the growth law and not from the bins. A gap that shrinks with the bins comes from the bins. With 2 nm bins our peak holds 6.6% more volume than the exact one, and with 1 nm bins 3.3%.
2. **Halve the time step alone,** until the result settles. What remains is the real width plus the blur of the bins.
3. **Halve the bins and the time step together,** at least twice, on a grid that holds the whole peak. For upwind growth, use Equation 5.3.4.4 and stop when the real spreads from two pairs agree to about 10%. If a pair gives a negative number, halve again. If you cannot, report the modeled spread as an upper limit on the width that the growth law and sources would give. For other schemes and for collisions, stop when the spread itself no longer changes.

> Particles enter a size range through its edges, or they are born or lost inside it. Growth only moves them, so it changes the total only at the ends of the size axis. Growth through well-mixed bins keeps the count and still blurs the sizes. When all sizes grow equally, multiply the distance grown by the bin width. The square root is the blur. A count that adds up cannot reveal it. Shrink the bins and the time step together, and only the real width stays.

<a id="theory-5.3.4-p19"></a>
The balance can now follow particles from any source $S$, if we know how many arrive at each size. What decides how many a surface gives up, and whether it runs out? [Section 5.4](surface-reservoirs.md#theory-5.4-p1) takes up emissions.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="seakins"></a>
[1] Paul Seakins and colleagues (2023). *Analysis of Chamber Data*. In J.-F. Doussin and colleagues (eds.), *A Practical Guide to Atmospheric Simulation Chambers*, Springer. [DOI 10.1007/978-3-031-22277-1](https://doi.org/10.1007/978-3-031-22277-1). Fig. 7.8, p. 257. Return to [measured growth](#theory-5.3.1-p1).

<a id="flagan"></a>
[2] Richard C. Flagan and John H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*, Prentice-Hall. [Free copy at Caltech](https://authors.library.caltech.edu/records/ct9b4-4jj24). §5.8, pp. 328–331, Eqs. 5.140–5.152. Return to [the coagulation terms](#theory-5.3.2-p7).

<a id="ketcheson"></a>
[3] David I. Ketcheson, Randall J. LeVeque and Mauricio J. del Razo (2020). *Riemann Problems and Jupyter Solutions*, SIAM. [Web edition](https://www.clawpack.org/riemann_book/html/Index.html). Chapter on approximate solvers, “Finite volume methods”. Return to [the sum over bins](#theory-5.3.3-p2).

<a id="karl"></a>
[4] Matthias Karl and colleagues (2022). *Description and evaluation of the community aerosol dynamics model MAFOR v2.0*. Geoscientific Model Development 15, 3969–4026. [DOI 10.5194/gmd-15-3969-2022](https://doi.org/10.5194/gmd-15-3969-2022). §2.6, pp. 3986–3987. Return to [the split](#theory-5.3.3-p6), [moving bins](#theory-5.3.3-p9) or [a grid in use](#theory-5.3.4-p10).

<a id="langtangen"></a>
[5] Hans Petter Langtangen and Svein Linge (2017). *Finite Difference Computing with PDEs*, Springer. [DOI 10.1007/978-3-319-55456-3](https://doi.org/10.1007/978-3-319-55456-3). §4.1.4, pp. 331–332. Return to [numerical diffusion](#theory-5.3.4-p5).
