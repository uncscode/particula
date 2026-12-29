---
theorySection: true
theorySymbols:
  D: diameter@theory-6.7.1-p1
  P: local-penetration@theory-6.7-p1
  η: local-single-fiber-efficiency@theory-6.7.1-p1
  α: local-solidity@theory-6.7.2-p2
  L: local-bed-thickness@theory-6.7.2-p2
  S: local-fibers-in-the-way@theory-6.7.2-p2
  U: local-face-speed@theory-6.7.2-p3
  f: local-bypass-flow-share@theory-6.7.3-p6
  π: local-circle-constant@theory-6.7.2-p2
  u: local-speed-between-fibers@theory-6.7.2-p3
  κ: local-particle-diffusivity@theory-6.7.1-p7
  a: local-grazing-path-distance@theory-6.7.1-p9
  l: local-fiber-length-per-volume@theory-6.7.2-p14
  N: number-concentration@theory-6.7.2-p15
  x: local-depth@theory-6.7.2-p15
  h: local-share-of-contacts-held@theory-6.7.2-p17
  n: local-mat-count@theory-6.7.3-p14
description: Take one fiber's small chance of catching a particle, multiply survival through a whole mat, and use a measured curve to bound how much air went around it.
---

# 6.7 Particle capture and filtration

<a id="theory-6.7"></a>
<a id="theory-6.7-fig1"></a>
![Air flows down through two panels, and ten particles enter each at the top. On the left, under the heading One fiber misses most, a single fiber is seen end-on. The paths of nine particles bend around it and leave at the bottom. One particle sticks to the fiber. The label says 9 of 10 pass. On the right, under the heading Many catch more, twelve fibers of the same size stand in the way. Seven particles stick, each to a different fiber, and three leave. The label says 3 of 10 pass. The sketch illustrates a chance of 1 in 10 at each meeting with a fiber. Schematic, not to scale. The seven dark dots in the lower right corner are the Particula mark.](../../images/particle-capture-filtration/toc.svg)

<a id="theory-6.7-p1"></a>
Slow air, at 0.05 m s⁻¹, carries particles 0.3 µm in diameter toward a steel fiber 2 µm thick. In our calculation, for every 26 particles carried toward a strip as wide as the fiber, the fiber catches about one. Filters are made of such fibers. How can they stop anything? Take a real mat of them, 3 mm thick, which a thesis tested with salt particles [[1]](#scurrah "Scurrah (1999), thesis · p. 138, Table 3.8 · Mat WB 2/150: steel fibers of 2 micrometers, solidity 0.64%, 3 mm, 150 grams per square meter."). Seen from the front, its fibers would cover the open space about 12 times over. We calculate that 62% of these particles pass. Measurements near this size gave 57 to 58% [[1]](#scurrah "Scurrah (1999), thesis · p. 300, Table A2.2 · 58.2% at 0.275 micrometers and 56.7% at 0.35, at 0.05 meters per second."). The share that passes is the *penetration*, $P$. The picture uses invented numbers. There a particle meets 12 fibers one after another, with a chance of 1 in 10 of being caught at each. About 3 in 10 survive.

<a id="theory-6.7-p2"></a>
As with a leaf, the chance of striking a fiber depends on particle size. A charge can change the odds too. Compare the [electric field in a cloud](cloud-modification-electrification.md#theory-6.6.2-p32) in Part II. [Section 6.7.2](#theory-6.7.2-p12) works out one case, in which far fewer particles get through.

## Knowledge graph

<a id="theory-6.7-fig2"></a>
<img src="../../images/particle-capture-filtration/graph.svg" width="360" alt="Map of seven linked ideas under the question What gets past a filter? The focal card in the middle joins two of them: the chance per fiber is repeated at the fibers in the way. On the left, chance per fiber: air flows down past one fiber, one particle sticks and nine pass, labeled few caught. On the right, fibers in the way: three staggered rows of fibers with caught particles on them, labeled many fibers. The large line below reads survival multiplies, with fewer get through under it. Above, a card for particle size sets the chance per fiber. It shows three sizes meeting a fiber. A small particle zigzags off the air's path and wanders in. A middle one follows the air, clears the fiber and is caught least. Large ones are caught in two ways: one touches with its edge as it follows the air, the other cannot turn and runs straight in. Beside this card, faster air has two arrows to it. It gives small particles less time to wander, and it can drive more large particles into fibers. A small card for charge also points to the chance per fiber: it can add to it. Below the focal card, what is caught builds up as a deposit, drawn as chains of particles on a fiber. An arrow leads back up from the deposit to the fibers in the way: it adds collectors. The card says a deposit also catches particles, but charged mats can get worse first. A second arrow leads from the deposit to a gap below the fibers: the deposit raises the pressure loss, and at the same total flow more air takes the gap. In the gap card, air and particles run along below the fibers and leave on the far side. The label says skips every fiber and gets through. Schematic, not to scale.">

<a id="theory-6.7-p3"></a>
Small particles wander into fibers and large ones touch them or cannot turn, so the middle size is caught least. Faster air gives the small ones less time but can drive more large ones into fibers. Charge can add to the chance. The small chance repeats at every fiber. Deposits add more places to be caught, but they also make the air harder to push through. At the same total flow, more air then takes any open gap. Particles that pass the gap join those that passed the mat.

<a id="theory-6.7.1"></a>
## 6.7.1 Diffusion, interception and inertia

### What does it take to be caught?

<a id="theory-6.7.1-p1"></a>
A particle must arrive at the fiber, touch it and stay. Let $D$ be the particle's diameter and $D_\text{f}$ the fiber's. Count the particles the fiber catches in a second. Divide by the number that would cross one fiber width in a second if the fiber did not disturb the air. We call this ratio the *chance per fiber*, $\eta$. Textbooks call it the single-fiber efficiency. Here it is small enough to picture as a chance. The three ways to reach the fiber also work on [a blade of grass](dry-deposition.md#theory-6.5.2-p22).

<a id="theory-6.7.1-p2"></a>
Small particles *wander*. Air molecules jostle them across the flow, which is [diffusion](../properties/brownian-motion.md#theory-3.5.1-eq1). At 0.1 µm, in air moving at 0.05 m s⁻¹, one fiber catches 1 in 11 by our calculation.

<a id="theory-6.7.1-p3"></a>
Larger particles *touch*. The center of the particle follows the air around the fiber, but its edge reaches the surface. This is *interception*. At 1 µm the chance is 1 in 9, nearly all by touch.

<a id="theory-6.7.1-p4"></a>
Heavy or fast particles also *cannot turn*. The air bends around the fiber and the particle [coasts on](../properties/drag-inertia-settling.md#theory-3.3.2-p2) into it. This is inertia, and the catch is called impaction. Our calculation leaves it out.

<a id="theory-6.7.1-p5"></a>
At 0.3 µm a particle is too large to wander far and too small to touch often. Its chance is 1 in 26, less than at 0.1 or 1 µm.

### Does it stay?

<a id="theory-6.7.1-p6"></a>
Our calculation holds every particle that touches. Real fibers may not. A textbook says that sometimes only half may stick, without giving the conditions [[2]](#flagan "Flagan & Seinfeld (1988) · p. 436 · Retention is usually assumed. The measured adhering fraction is generally below one and may in some cases be as low as 0.5. No size, speed or material is given."). If half stuck at every fiber of our mat, 79% of the 0.3 µm particles would pass instead of 62%.

<details class="theory-proof">
<summary>Show full derivation · The chance at one fiber</summary>

<a id="theory-6.7.1-p7"></a>
We want the chance $\eta$ for one size, as the sum of a chance to wander in and a chance to touch. Air that arrives at the speed $U$ must squeeze past the fibers, which fill the share $\alpha$ of the volume. Between them its mean speed is $u=U/(1-\alpha)$, here 0.0503 m s⁻¹ for 0.05 m s⁻¹. The chance refers to this speed. A particle wanders with diffusivity $\kappa$, in m² s⁻¹. The *Péclet number* Pe compares the ride with the wandering. The *Kuwabara number* Ku describes how strongly the fibers squeeze the air between them, for a crowd of parallel fibers across a slow flow. It depends only on the *solidity* $\alpha$ [[2]](#flagan "Flagan & Seinfeld (1988) · pp. 437 and 440 · Kuwabara's flow around a crowd of cylinders, with the number Ku, and the Péclet number.").

<a id="theory-6.7.1-eq1" tabindex="-1"></a>
[Equation 6.7.1.1](#theory-6.7.1-eq1) · Two pure numbers

$$
\begin{aligned}
\mathrm{Pe}&=\frac{uD_\text{f}}{\kappa},\\
\mathrm{Ku}&=\alpha-\frac34-\frac{\alpha^2}{4}-\frac12\ln\alpha .
\end{aligned}
$$

<a id="theory-6.7.1-p8"></a>
For $\alpha=0.0064$, $\mathrm{Ku}=1.78$. At 20 °C and 101,325 Pa a 0.3 µm particle has $\kappa=1.23\times10^{-10}$ m² s⁻¹, so $\mathrm{Pe}=818$. When Pe is large, only a thin layer of air near the fiber loses its particles, and the chance to wander in is [[2]](#flagan "Flagan & Seinfeld (1988) · p. 440, Eq. 7.104 · Diffusion to a cylinder at large Péclet number, all contacts held, with Kuwabara's flow factor of 1/(2 Ku).")

<a id="theory-6.7.1-eq2" tabindex="-1"></a>
[Equation 6.7.1.2](#theory-6.7.1-eq2) · Wander

$$
\eta_\text{wander}=3.68\,(2\,\mathrm{Ku})^{-1/3}\,\mathrm{Pe}^{-2/3} .
$$

<a id="theory-6.7.1-p9"></a>
For touch, follow the path that just grazes the fiber. At the fiber's side its center passes one particle radius from the surface. Its distance from the fiber's axis, counted in fiber radii, is $a=1+D/D_\text{f}$. All air inside that path brings its particles into contact. Kuwabara's flow tells how much air that is. Divide it by the air that would cross the fiber's own width [[2]](#flagan "Flagan & Seinfeld (1988) · p. 437, Eq. 7.99, and pp. 443–446, Eq. 7.116 · Stream function of Kuwabara's flow, and the efficiency from the limiting path. Setting the closest distance to one particle radius gives pure interception. The printed Eq. 7.98 has a sign error and is not used.").

<a id="theory-6.7.1-eq3" tabindex="-1"></a>
[Equation 6.7.1.3](#theory-6.7.1-eq3) · Touch

$$
\eta_\text{touch}=\frac{a}{2\,\mathrm{Ku}}\left[2\ln a-1+\alpha+\frac{1-\alpha/2}{a^2}-\frac{\alpha a^2}{2}\right] .
$$

<a id="theory-6.7.1-p10"></a>
Two checks. A particle without size has $a=1$ and the bracket vanishes, so its interception is zero, though it can still wander in. For a small particle the formula shrinks to $(1-\alpha)(D/D_\text{f})^2/\mathrm{Ku}$, so doubling the diameter gives four times the chance. We add the two chances, a common shortcut [[2]](#flagan "Flagan & Seinfeld (1988) · p. 436, Eq. 7.94 · Combined efficiency, often approximated by a simple sum."). It is least certain where they are of similar size.

<a id="theory-6.7.1-eq4" tabindex="-1"></a>
[Equation 6.7.1.4](#theory-6.7.1-eq4) · Chance per fiber

$$
\eta=\eta_\text{wander}+\eta_\text{touch} .
$$

<a id="theory-6.7.1-p11"></a>
At 0.3 µm this gives $0.02755+0.01143=0.03898$, or 1 in 26. At 0.1 µm it gives $0.0859+0.0013$, and at 1 µm $0.0102+0.1065$. The formulas assume uncharged spheres, a particle much smaller than the fiber, and air that sticks to the fiber's surface. We stop at 1 µm, where the particle is already half as wide as the fiber.

</details>

<a id="theory-6.7.2"></a>
## 6.7.2 Single collectors and bed penetration

### Do 26 fibers catch everything?

<a id="theory-6.7.2-p1"></a>
One fiber lets 25 of 26 particles pass. Put a second fiber behind it. It cannot catch what the first one holds, only its share of what is left. So catches do not add. Survival multiplies.

<a id="theory-6.7.2-p2"></a>
In a mat the fibers do not stand in rows. They fill a share of its volume, the *solidity* $\alpha$, here 0.0064. Add up the area that all fibers show to the air, and divide by the average open area of a slice, the share $1-\alpha$ of the face. We call this number $S$, the *fibers in the way*. It is 12.3 for our mat. Now cut the mat into many thin slices. Each holds a small part of $S$, and takes $\eta$ times that part of the particles that reach it. Multiply what survives over ever thinner slices, and the product becomes an exponential. With mat thickness $L$, the penetration is [[2]](#flagan "Flagan & Seinfeld (1988) · pp. 434–435, Eqs. 7.89–7.92 · Fiber length per volume, speed between the fibers, balance over a slice and penetration of the bed.")

<a id="theory-6.7.2-eq1"></a>
[Equation 6.7.2.1](#theory-6.7.2-eq1)

$$
P=e^{-\eta S},\qquad S=\frac{4\alpha L}{\pi(1-\alpha)D_\text{f}} .
$$

<a id="theory-6.7.2-p4"></a>
Use 0.039 for the chance, which is a little more than 1 in 26. Adding 12.3 such chances would leave 52% of our particles. Multiplying leaves 62%. Even $S=26$ would let 36% through. Now lay two of our mats in a row. Each passes 62% of what it receives, so together they pass $0.62^2$, or 38%.

<a id="theory-6.7.2-p5"></a>
This works when all particles of one size have the same chance and the mat is even. If some carry charge, or stick better, the easy ones go first, and later layers catch a smaller share. A thin spot also lets extra particles through.

<a id="theory-6.7.2-p3"></a>
We quote the *face speed* $U$, the speed of the air before it enters the mat. Between the fibers the speed is $u=U/(1-\alpha)$, only 0.6% faster here, and $\eta$ refers to that speed. At the same face speed, closer fibers squeeze the air past them more tightly, which raises $\eta$ in this calculation.

<details class="theory-proof">
<summary>Show full derivation · From one slice to the whole bed</summary>

<a id="theory-6.7.2-p14"></a>
Let $l$ be the length of fiber in one cubic meter of mat. The fiber volume per unit length is $\pi D_\text{f}^2/4$, and together the fibers fill the share $\alpha$.

<a id="theory-6.7.2-eq2" tabindex="-1"></a>
[Equation 6.7.2.2](#theory-6.7.2-eq2) · Fiber length per volume

$$
l\,\frac{\pi D_\text{f}^2}{4}=\alpha
\quad\Longrightarrow\quad
l=\frac{4\alpha}{\pi D_\text{f}^2} .
$$

<a id="theory-6.7.2-p15"></a>
Take a thin slice of mat at depth $x$. Let $N$ be the number of particles of one size per cubic meter of air. Through each square meter of the face, $UN$ particles arrive per second. Behind it, the fibers in the slice show the air an area $lD_\text{f}\,dx$, and the air meets them at the speed $u=U/(1-\alpha)$. They catch the share $\eta$ of what comes toward them.

<a id="theory-6.7.2-eq3" tabindex="-1"></a>
[Equation 6.7.2.3](#theory-6.7.2-eq3) · Balance over one slice

$$
U\,dN=-\eta\,\frac{U}{1-\alpha}\,N\,l\,D_\text{f}\,dx .
$$

<a id="theory-6.7.2-p16"></a>
Divide by $UN$ and insert $l$. The speed cancels, though $\eta$ still depends on it.

<a id="theory-6.7.2-eq4" tabindex="-1"></a>
[Equation 6.7.2.4](#theory-6.7.2-eq4) · Sum over all slices

$$
\begin{aligned}
\frac{dN}{N}&=-\eta\,\frac{4\alpha}{\pi(1-\alpha)D_\text{f}}\,dx,\\
\ln\frac{N(L)}{N(0)}&=-\eta\,\frac{4\alpha L}{\pi(1-\alpha)D_\text{f}}=-\eta S .
\end{aligned}
$$

<a id="theory-6.7.2-p17"></a>
The penetration is $P=N(L)/N(0)$, which gives [Equation 6.7.2.1](#theory-6.7.2-eq1). For our mat $S=4(0.0064)(0.003)/[\pi(0.9936)(2\times10^{-6})]=12.3$, and $P=e^{-0.0390\times12.3}=0.62$. The sum needs the same $\eta$ and $\alpha$ in every slice, air that mixes between slices, and no particles set free again. If only a share $h$ of the contacts holds, $\eta$ becomes $h\eta$. With $h=0.5$ the exponent halves and $P=e^{-0.24}=0.79$. Some authors refer the chance to the face speed. For the same number caught per second it is then $\eta/(1-\alpha)$, with $(1-\alpha)S$ in place of $S$, and $P$ is the same.

</details>

### Which size gets through best?

<a id="theory-6.7.2-p6"></a>
The middle size has the smallest chance per fiber, so it should pass most often. Does it, and does this size change in faster air? The figure compares our calculation, not adjusted to fit, with measurements at two speeds.

<a id="theory-6.7.2-fig1"></a>
![Share of particles that pass a clean mat of 2 micrometer steel fibers, 0 to 100 percent, against particle diameter, 0.1 to 3 micrometers on a logarithmic axis, at nominal air speeds of 0.05 and 0.21 meters per second. Marks are measured, with bars of plus or minus one standard deviation. Lines are calculated, not fitted, and run only from 0.1 to 1 micrometer. Marks for the two speeds share the same sizes and are drawn slightly apart. At 0.05 meters per second (filled dots, solid line) the measured share is 53.5 percent at 0.1 micrometers, highest at 58.8 percent at 0.225, 32.4 percent at 0.9 and 8.8 percent at 2.75. The calculated line gives 34 percent at 0.1, peaks at 62 percent at 0.32 micrometers and gives 29.5 percent at 0.9. At 0.21 meters per second (open squares, dashed line) the measured share is 68.9 percent at 0.1, highest at 69.5 percent at 0.13, 31.8 percent at 0.9 and 4.0 percent at 2.75. The calculated line gives 66 percent at 0.1, peaks at 78 percent at 0.23 micrometers and gives 32 percent at 0.9. Small triangles mark the two calculated peaks. The faster air lets more small particles pass, and its calculated peak lies at a smaller size. The measured shares near each maximum differ by less than their bars. From 0.9 micrometers up, the measured order is reversed, but the bars still overlap.](../../images/particle-capture-filtration/size.svg)

<a id="theory-6.7.2-p7"></a>
[**Figure 6.7.2.1.**](#theory-6.7.2-fig1) Penetration of the clean steel mat as supplied, at face speeds of 0.05 and 0.21 m s⁻¹. Marks are measured with cubic salt particles, sized by the light they scatter (optical diameter). That size need not equal the diameter of the spheres in the calculation. Marks for the two speeds share the same sizes and are drawn slightly apart. Bars show one standard deviation either way [[1]](#scurrah "Scurrah (1999), thesis · p. 300, Table A2.2 · Penetration and standard deviation in 15 size bins, mat WB 2/150."). Lines are calculated from [Equation 6.7.2.1](#theory-6.7.2-eq1) for 20 °C and 101,325 Pa, with wander and touch only and every contact held. Triangles mark the calculated peaks. The lines stop at 1 µm because the formula needs particles much smaller than the fiber.

<a id="theory-6.7.2-p8"></a>
In slow air the middle size does pass most often. But the calculation catches too much at both ends. The measured share rises from 54% at 0.1 µm to 59% at 0.225 µm, then falls to 9% at 2.75 µm. In fast air it is nearly level up to about 0.2 µm, then falls. From 0.175 to 0.9 µm, line and marks agree within 11 percentage points. At 0.1 µm in slow air, the line gives 34%, but 54% passed. Carried on to 2.25 µm, it would give 0.5%, against 11.5% measured. One more way to catch would only widen that difference. Some particles may bounce off, but these measurements cannot tell us.

<a id="theory-6.7.2-p9"></a>
In faster air, more of the small particles pass, because they have less time to wander. The calculated peak rises and moves from 0.32 to 0.23 µm. The highest measured value moves the same way, from 0.225 to 0.13 µm, but its neighbors differ by less than the scatter. So 0.3 µm is not a law.

<a id="theory-6.7.2-p10"></a>
From 0.9 µm up, the measured order flips, though not beyond doubt. At 2.25 µm, 11.5% pass in slow air and 6.4% in fast air. Inertia could explain that, since faster particles turn less easily. Wandering and touch cannot. But the bars overlap, the sizes were not checked above 2 µm, and leakage or rebound could also change with speed. A mat of 4 µm fibers in the same thesis shows no flip [[1]](#scurrah "Scurrah (1999), thesis · pp. 111–113 · Size check of the counter with latex spheres, none above 2 micrometers. P. 301, Table A2.3 · Mat WB 4/150: penetration at 2.75 micrometers of 35.7, 45.4 and 53.2% at 0.05, 0.10 and 0.21 meters per second.").

<a id="theory-6.7.2-p11"></a>
Finer fibers catch better. Halve the fiber diameter at the same solidity and thickness, and $S$ doubles. Each fiber also has a better chance. In our calculation the penetration at 0.3 µm falls from 62 to 12%. You can check it with [the program](#theory-6.7.3-p15) near the end of the section.

### What does charge add?

<a id="theory-6.7.2-p12"></a>
Give the opening particle one elementary charge, the charge of one proton, and choose a strong field, one million volts per meter. Swap the steel for a fiber that does not conduct, since touching steel fibers can weaken the field inside the mat. Let the field be uniform and point across both the air and the fiber, and suppose that the fiber does not disturb it. The particles [drift](../properties/electrical-mobility.md#theory-3.6.3-p2) sideways at 4.9 mm s⁻¹ while the air moves at 50 mm s⁻¹. So in a second the drift sweeps particles onto one side of the fiber from 4.9 mm of air, while 50 mm of air passes along the flow. The ratio, about 1 in 10, is the chance from the field. If it simply adds to 1 in 26 and every contact holds, a mat like ours, made of such fibers, passes about 19% instead of 62%.

<a id="theory-6.7.2-p13"></a>
Some filters carry the charge on their fibers instead. Another thesis measured about 16% penetration for 0.3 µm latex particles in a mat of coarse 20 µm fibers, at 0.10 m s⁻¹ [[3]](#walsh "Walsh (1995), thesis · pp. 72 and 76, Table 3.1 · Fibers of 20 micrometers, about 4% solidity, 3 mm thick. The table prints the depth as 0.03 m, but the weight of 92 grams per square meter fits 3 mm. P. 107, Fig. 4.2 · Clean penetration of 0.30 micrometer latex, digitized to about 0.5 percentage points."). Our formula, which has no electric forces, predicts 96%. The author credits electric forces with much of the early capture. But no fully discharged mat was tested for comparison [[3]](#walsh "Walsh (1995), thesis · p. 72 · Electrostatics as the most important mechanism in the early stages of loading. Pp. 96–97 · Samples treated with radiation or X-rays kept part of their charge.").

<a id="theory-6.7.3"></a>
## 6.7.3 Loading, pressure loss and leakage

### What does a deposit do?

<a id="theory-6.7.3-p1"></a>
The first thesis also loaded a sample of the same steel medium with waxy stearic acid particles of 1.25 µm, at 0.12 m s⁻¹. At four stages it was tested with salt. Watch what passes and the *pressure loss*, the push needed to keep the air moving.

<a id="theory-6.7.3-p19"></a>
This sample was compressed, to a solidity of 0.0192. With the nominal mass per area, that implies a thickness of about 1 mm. It still puts 12 fibers in the way, but closer together, so each should catch a little better. Clean, it passes 77% at 0.1 µm, more than the mat above did at either speed, and 13% at 0.9 µm, fewer. If the salt tests also ran at 0.12 m s⁻¹, our formula predicts 50% and 20%, so it misses the first change. Compare this sample only with itself.

<a id="theory-6.7.3-fig1"></a>
![Share of particles that pass one compressed steel mat, 0.05 to 100 percent, against particle diameter, 0.1 to 3 micrometers, both logarithmic. All values are measured with salt. Four falling lines show four stages of one loading run at a nominal 0.12 meters per second, each labeled with its pressure loss during that run. At 70 pascals, clean, 77.1 percent pass at 0.1 micrometers, 13.4 percent at 0.9 and 0.8 percent at 2.75. At 140 pascals, 55.7 percent pass at 0.1, 2.4 percent at 0.9 and 0.1 percent at 2.25, where the line ends. At 233 pascals, 29.9 percent pass at 0.1, 0.2 percent at 0.9 and 0.1 percent at 1.125, where the line ends. At 280 pascals, with the most deposit, 6.2 percent pass at 0.1 and 0.1 percent at 0.9, where the line ends. Each line lies below the one before it at every size shown for both, and each is highest at the smallest size measured. A line stops where the next value is printed as 0.0 percent. Bars show plus or minus one standard deviation and are drawn only where it is at most half the value. The table prints steps of 0.1 percent.](../../images/particle-capture-filtration/loading.svg)

<a id="theory-6.7.3-p2"></a>
[**Figure 6.7.3.1.**](#theory-6.7.3-fig1) Measured penetration of one compressed steel mat (sample 6). It was loaded at a nominal face speed of 0.12 m s⁻¹, and each curve carries the pressure loss during that run. The thesis does not state the speed during the four salt scans. We assume that it is the same. Diameters are optical. Bars show one standard deviation either way and are left out where they exceed half the value. The table prints steps of 0.1%, so the level end of the 280 Pa line is rounding. A graph in the thesis shows the values still falling there, to about 0.06% at 0.9 µm. A line stops before the first printed 0.0%, which can hide a small share that passes. Values as printed in the thesis [[1]](#scurrah "Scurrah (1999), thesis · p. 313, Table A3.6, sample 6 · Penetration, standard deviation and pressure loss of 70.4, 140.2, 233.1 and 280.1 Pa. P. 161, Fig. 4.12 · The same data as a graph, digitized to about 3% of the value. P. 158, Table 4.3 · Loading at 0.12 meters per second with 1.25 micrometer particles, solidity 1.92%.").

<a id="theory-6.7.3-p3"></a>
As the deposit grew, the penetration fell at every size with readings above zero to compare. At 0.1 µm it fell from 77 to 6.2%, and at 0.9 µm from 13.4 to 0.1%. The pressure loss rose fourfold, from 70 to 280 Pa. Deposited particles act as new collectors, so both the number of collectors and the chance at each can change. The highest reading is always at the smallest size, so the true peak may lie below it.

<a id="theory-6.7.3-p4"></a>
Does more pressure always mean a better filter? No. The charged mat first got worse. At 0.3 µm we read penetrations of about 16, 40 and 7% at deposits of 0, 17 and 30 g m⁻². At those deposits a separate curve, for the same loading particles and speed, gives roughly 4, 13 and 75 Pa [[3]](#walsh "Walsh (1995), thesis · p. 107, Fig. 4.2 · Penetration of 0.30 micrometer latex as 0.61 micrometer stearic acid builds up at 0.10 meters per second, digitized. P. 120, Fig. 5.10 · Pressure loss, read by eye to about 3 Pa for light deposits and 10 Pa for heavy ones."). The author's account is that the deposit first screens the charge on the fibers, and later catches particles itself [[3]](#walsh "Walsh (1995), thesis · p. 80 · Screening of the fiber charge and collection by the deposited structures. P. 90 · Why screening fits better than neutralization."). Pressure alone does not tell you the penetration.

<a id="theory-6.7.3-p5"></a>
Compare pressures only at the same flow, or, if the loss is proportional to speed, compare the *resistance*, the loss divided by the speed. For the clean mat as supplied it is proportional, 293 Pa for each m s⁻¹ [[1]](#scurrah "Scurrah (1999), thesis · p. 143, Table 3.9 · Straight-line fit of pressure loss against face speed, 293.3 Pa per meter per second.").

### What if some air goes around?

<a id="theory-6.7.3-p6"></a>
Air takes every way it finds. If there is a gap between a filter and its frame, a harder mat sends more of the same flow through the gap. That air meets no fibers. Let $f$ be the share of the *air* that goes around, not the share of the area. The air behind the filter is a mixture of two streams, so at each size

<a id="theory-6.7.3-eq1"></a>
[Equation 6.7.3.1](#theory-6.7.3-eq1)

$$
P_\text{total}(D)=(1-f)\,P_\text{mat}(D)+f\,P_\text{gap}(D) .
$$

<a id="theory-6.7.3-p7"></a>
Here $P_\text{gap}$ is the penetration of the gap itself. The mat gets only the share $1-f$ of the air, so $P_\text{mat}$ is its penetration at that slower speed. Suppose both paths receive the same air, and we sample the mixture behind them. The mat's part cannot be negative. So wherever the gap lets particles through, $f$ is *at most* $P_\text{total}/P_\text{gap}$. The smallest such ratio over all sizes is the limit. If the gap passes everything, that is simply the lowest total penetration. This holds for true values. The lowest of many noisy readings may be low by luck, and a printed 0.0% does not prove a tight seal. So use a safe upper value for $P_\text{total}$ and a safe lower one for $P_\text{gap}$. Penetration alone never rules out zero, because the mat could account for everything that passed. In the [room with a recirculating filter](../indoor/recirculation-connected-rooms.md#theory-19.3.1-p3), the same bypass fraction is called *b*. There *f* is the capture rate coefficient.

<a id="theory-6.7.3-p8"></a>
Try it on the steel mat at its last stage, 280 Pa. At 0.9 µm the table gives 0.1%, with a standard deviation of 0.1 percentage points. The graph shows less. For illustration, suppose that the true value is at most 0.2%. That is our choice, not a proven limit. Then at most 0.2% of the air went through a gap that passes all those particles, or 0.4% through one that passes half. Even that gap could supply at most 0.4 of the 6.2 percentage points seen at 0.1 µm, so the rest came through the mat. But a gap that stops nearly all the larger particles could carry much more air. The thesis says that gaskets prevented leaks at the edge, but gives no leak rate [[1]](#scurrah "Scurrah (1999), thesis · pp. 116–117 · Filter disc between gaskets, said to ensure no leakage around the edges during loading.").

<details class="theory-proof">
<summary>Show full derivation · Mats in a row and a gap, with the program</summary>

<a id="theory-6.7.3-p14"></a>
Put $n$ mats in a row, so that survival through the fibers is $P_\text{mat}^{\,n}$. Let the share $f$ of the air go around all of them, through a gap that catches nothing, so $P_\text{gap}=1$. We choose $f$ and keep it fixed, and we keep the air speed through the mats fixed. At a real gap with the same total flow, more mats would push more air around.

<a id="theory-6.7.3-eq2" tabindex="-1"></a>
[Equation 6.7.3.2](#theory-6.7.3-eq2) · A gap beside several mats

$$
P_\text{total}(D)=f+(1-f)\,P_\text{mat}(D)^n .
$$

<a id="theory-6.7.3-p15"></a>
The first term of Equation 6.7.3.2 does not depend on size or on $n$. More mats shrink the second term, and the first stays as a floor, because we fixed it. The program calculates the main numbers for the clean mat as supplied. It then sends a chosen 2% of the air around. With one mat, the lowest reading from 0.05 to 1 µm is 10.7%, which says only that at most 10.7% went around. With ten mats it is 2.0%, and the limit is tight. So a good filter shows its leak more clearly than a poor one. The 0.0% printed for ten mats without a gap is a rounded positive value. Particula supplies the diffusivity. Change `FIBER_DIAMETER` to `1e-6` to test the finer fibers, and read the line for 0.3 µm. For a fixed total flow instead, write `penetration(sizes, 0.05 * (1 - around))` in the loop. The sizes stop at half a fiber width, where calling a particle small beside its fiber is already doubtful.

```python
import numpy as np
import particula as par

TEMPERATURE, PRESSURE = 293.15, 101325.0  # K, Pa
FIBER_DIAMETER, THICKNESS = 2e-6, 3e-3  # m, the steel mat
SOLIDITY = 0.0064  # share of the mat's volume that is fiber
KUWABARA = SOLIDITY - 0.75 - SOLIDITY**2 / 4 - np.log(SOLIDITY) / 2
FIBERS_IN_THE_WAY = 4 * SOLIDITY * THICKNESS / (
    np.pi * (1 - SOLIDITY) * FIBER_DIAMETER)


def chance_per_fiber(diameter, face_speed):  # m, m/s
    diffusivity = par.particles.get_diffusion_coefficient_via_system_state(
        diameter / 2, TEMPERATURE, PRESSURE)  # Particula takes the radius
    speed_between_fibers = face_speed / (1 - SOLIDITY)
    peclet = FIBER_DIAMETER * speed_between_fibers / diffusivity
    wander = 3.68 * (2 * KUWABARA) ** (-1 / 3) * peclet ** (-2 / 3)
    reach = 1 + diameter / FIBER_DIAMETER  # grazing path, in fiber radii
    touch = reach / (2 * KUWABARA) * (
        2 * np.log(reach) - 1 + SOLIDITY + (1 - SOLIDITY / 2) / reach**2
        - SOLIDITY * reach**2 / 2)
    return wander + touch  # no inertia, and every contact holds


def penetration(diameter, face_speed):
    return np.exp(-FIBERS_IN_THE_WAY * chance_per_fiber(diameter, face_speed))


one_fiber = chance_per_fiber(0.3e-6, 0.05)
print(f"fibers in the way: {FIBERS_IN_THE_WAY:.1f}")
print(f"0.3 um at 0.05 m/s: one fiber catches 1 in {1 / one_fiber:.0f}, "
      f"the mat passes {100 * penetration(0.3e-6, 0.05):.0f}%")
sizes = np.geomspace(0.05e-6, FIBER_DIAMETER / 2, 2001)  # m
for face_speed in (0.05, 0.21):
    curve = penetration(sizes, face_speed)
    print(f"{face_speed} m/s: most penetrating {1e6 * sizes[curve.argmax()]:.2f}"
          f" um, {100 * curve.max():.0f}% passes")
for around in (0.0, 0.02):  # share through a gap, same speed in the mat
    clean, thick = (around + (1 - around) * penetration(sizes, 0.05) ** layers
                    for layers in (1, 10))  # 1 mat, then 10 in a row
    print(f"{100 * around:.0f}% around: lowest reading {100 * clean.min():.1f}% "
          f"for one mat, {100 * thick.min():.1f}% for ten")
```

```text
fibers in the way: 12.3
0.3 um at 0.05 m/s: one fiber catches 1 in 26, the mat passes 62%
0.05 m/s: most penetrating 0.32 um, 62% passes
0.21 m/s: most penetrating 0.23 um, 78% passes
0% around: lowest reading 8.9% for one mat, 0.0% for ten
2% around: lowest reading 10.7% for one mat, 2.0% for ten
```

</details>

### What does a known hole show?

<a id="theory-6.7.3-p9"></a>
One study pierced glass-fiber mats with needles and measured what passed, from 4 to 30 nm [[4]](#mouret "Mouret et al. (2009) · pp. 2–3, Tables 1 and 2 · Glass mats pierced with needles of 0.4, 1.32 and 2 mm, mobility diameter of 4 to 30 nanometers, airflow resistance with and without a hole."). The smaller such a particle is, the more it wanders, so its penetration should fall steeply. A hole that passes everything and carries a fixed share of the air sets a floor.

<a id="theory-6.7.3-fig2"></a>
![Share of particles that pass glass-fiber mat B at a nominal 0.05 meters per second, 0.005 to 100 percent, against particle diameter, 4 to 30 nanometers, both logarithmic. The marks are measured values read from a published graph, with its bars where they can be read. With no hole (dots, solid line) the share falls steeply toward small sizes, from 8.4 percent at 30 nanometers to 0.54 percent at 11 and 0.008 percent at 5. With a 1.32 millimeter hole (open triangles, dashed line) it falls from 9.9 percent at 30 nanometers and levels off near 1.2 to 1.5 percent from 6 nanometers down, with wide bars, about 0.4 to 2.5 percent. With a 2 millimeter hole (squares, solid line) it falls from 13 percent at 30 nanometers and levels off near 6 to 7 percent from 11 nanometers down, with bars from about 3.5 to 10 percent. A shaded horizontal band from 5.7 to 7.7 percent is labeled share of air through 2 millimeter hole, inferred from resistance, not measured. The level part of the 2 millimeter line lies in this band.](../../images/particle-capture-filtration/leak.svg)

<a id="theory-6.7.3-p10"></a>
[**Figure 6.7.3.2.**](#theory-6.7.3-fig2) Penetration of a glass-fiber mat (mat B, fibers of 3.3 µm) at 0.05 m s⁻¹, intact and with a hole of 1.32 or 2 mm. Diameters are electrical mobility diameters. We digitized the marks from the published graph, to about 5% of each value. The paper does not define its bars. We left out bars that overlap in print, and the 0.4 mm hole. The band is the share of air through the 2 mm hole, 6.7 ± 1.0%, inferred from the change in airflow resistance. Its width treats the errors of the two resistances as independent. The flow through the hole was not measured [[4]](#mouret "Mouret et al. (2009) · p. 3, Table 2 · Resistance of mat B, 4.24 intact and 3.96 with the 2 mm hole, each ± 0.03, in units of 100,000 per centimeter. This is the pressure loss divided by speed and by air viscosity, which cancels in the ratio. P. 4, Eqs. 1–5 · Flow share from the resistances. With the 2 mm hole in a 60 mm mat it is 1 − (3.96/4.24)(1 − (2/60)²) = 0.067. P. 6, Fig. 4a · Penetration.").

<a id="theory-6.7.3-p11"></a>
The intact mat lets fewer than 1 in 10,000 particles of 5 nm pass. With the 2 mm hole the curve levels off near 6%, close to the share inferred from the resistance. That is one good match, not a proof. In 10 of the study's 14 combinations of mat, hole and speed, the lowest reading lies below the inferred share. If the hole passed everything and both were exact, that could not happen. But in 7 of those 10 the shortfall is no larger than the uncertainty of the inferred share. Air sampled beside the narrow jet from the hole, before it mixes, could also read low.

<a id="theory-6.7.3-p12"></a>
Does a mat with more resistance send more air through the same hole? Three mats in this study had a 1.32 mm hole. At 0.05 m s⁻¹ their lowest readings were about 0.6, 1.2 and 7.5%. We calculate pressure losses of 14, 38 and 319 Pa for the same mats without the hole [[4]](#mouret "Mouret et al. (2009) · p. 3, Table 2, and p. 4, Eq. 2 · Resistances of mats A, B and C and the air viscosity used. For mat B, 4.24 × 10⁷ per meter times 1.8 × 10⁻⁵ Pa s times 0.05 m/s gives 38 Pa. Pp. 5–7, Figs. 3a, 4a and 5a · Lowest penetration with the 1.32 mm hole, digitized. The bars run from 0.4 to 0.8, 0.5 to 2.0 and 4.1 to 10.9%."). This fits the idea but does not isolate it. The published bars of the first two readings overlap, and the mats also differ in fibers, thickness and solidity. We found no open study that measures size, loading, pressure loss and gap flow on one filter.

<a id="theory-6.7.3-p13"></a>
A gap need not pass everything. A slot 0.25 mm high and 9.4 cm deep, at 10 Pa, passed about 37% of particles at 0.025 µm, 85% at 0.4 µm and almost none at 2 µm, read from a graph [[5]](#liu "Liu (2002), thesis · p. 81, Fig. 3.7 · Aluminum slot, 0.25 mm high and 9.4 cm along the flow, 10 Pa. Digitized by eye to about 0.04. The diameter definition changes with the instrument."). So take the limit at a size the gap would let through. A level curve does not prove a gap either. Particles that [strike and rebound](../measurements/impactors-cyclones-and-electrical-collection-stages.md#theory-10.9.3-p1), deposits that shed, and false counts in the detector can each leave a floor.

### From one fiber to a filter

<a id="theory-6.7.3-p17"></a>
So how can fibers that miss 25 times out of 26 stop anything? Our steel mat puts about 12 fiber widths in the way, and we calculate that it stops 38 of 100 particles of 0.3 µm. To judge a filter, ask how many fibers this air met, and what chance each had at this size. Speed, fiber size, crowding and charge change the chance. Thickness, fiber size and crowding change the number. Deposits can change both. Then ask whether some air went around. If a gap passes everything, the lowest true penetration at any size caps its share of the air.

> Each fiber catches a small share of whatever is left. The bed multiplies what survives, and air that goes around the bed skips every fiber.

<a id="theory-6.7.3-p18"></a>
A particle can escape many encounters with fibers or bypass the mat altogether. Either way it stays airborne and can still take up water. In Part II, [when does a particle grow into a cloud drop](kohler-activation.md#theory-6.1-p1)?

### Try it

<a id="theory-6.7.3-p20"></a>
**1. How big is the gap?** An installed filter passes 8% at 0.1 µm, 12% at 0.3 µm and 5% at 1 µm. Suppose the gap lets every particle of all three sizes through. How much air went around? *At most 5%, because only 5% pass at 1 µm. If the mat passes 3% at 1 µm at its actual flow in the installed filter, the inferred share is (0.05 − 0.03)/(1 − 0.03), or 2%. Without that second number, zero is possible too.*

<a id="theory-6.7.3-p21"></a>
**2. Did it clog?** A filter takes 100 Pa at 1 m s⁻¹ when new and 120 Pa at 0.6 m s⁻¹ later. Did its resistance rise by only 20%? *No. If the loss is proportional to speed, 120 Pa at 0.6 m s⁻¹ is 200 Pa at 1 m s⁻¹. The resistance doubled.*

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="scurrah"></a>
[1] Katherine L. Scurrah (1999). *Filtration of solid and liquid aerosol particles*. PhD thesis, Loughborough University. [hdl:2134/32098](https://hdl.handle.net/2134/32098). pp. 111–113 and 116–117; p. 138, Table 3.8; p. 143, Table 3.9; p. 158, Table 4.3; p. 161, Fig. 4.12; p. 300, Table A2.2; p. 301, Table A2.3; p. 313, Table A3.6. The figures are ours, drawn from its printed tables. Return to [the opening](#theory-6.7-p1), [the size figure](#theory-6.7.2-p7), [the flip above 0.9 µm](#theory-6.7.2-p10), [the loading figure](#theory-6.7.3-p2), [pressure and speed](#theory-6.7.3-p5) or [the limit on the leak](#theory-6.7.3-p8).

<a id="flagan"></a>
[2] Richard C. Flagan and John H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice Hall. [Free copy at Caltech](https://authors.library.caltech.edu/records/ct9b4-4jj24). pp. 434–437, Eqs. 7.89–7.94 and 7.99; p. 440, Eq. 7.104; pp. 443–446, Eq. 7.116. Return to [staying on the fiber](#theory-6.7.1-p6), [the two numbers](#theory-6.7.1-p7), [wander](#theory-6.7.1-p8), [touch](#theory-6.7.1-p9), [the sum](#theory-6.7.1-p10) or [the bed](#theory-6.7.2-p2).

<a id="walsh"></a>
[3] Declan Christopher Walsh (1995). *The behaviour of electrically active and prefilter fibrous filters under solid aerosol load*. PhD thesis, Loughborough University of Technology. [doi:10.26174/thesis.lboro.13568174.v1](https://doi.org/10.26174/thesis.lboro.13568174.v1). pp. 72 and 76, Table 3.1; pp. 80, 90, 96–97 and 107, Fig. 4.2; p. 120, Fig. 5.10. Return to [the charged mat](#theory-6.7.2-p13) or [how it loads](#theory-6.7.3-p4).

<a id="mouret"></a>
[4] Guillaume Mouret, Sandrine Calle-Chazelet, Dominique Thomas, Denis Bemer and Jean-Christophe Appert-Collin (2009). “Nanoparticles filtration by leaked fibrous filters.” *Journal of Physics: Conference Series* 170, 012028. [doi:10.1088/1742-6596/170/1/012028](https://doi.org/10.1088/1742-6596/170/1/012028). Open access. pp. 2–7, Tables 1 and 2, Eqs. 1–5, Figs. 3–5. Return to [the pierced mats](#theory-6.7.3-p9), [the hole figure](#theory-6.7.3-p10) or [the mats with more resistance](#theory-6.7.3-p12).

<a id="liu"></a>
[5] De-Ling Liu (2002). *Air pollutant penetration through airflow leaks into buildings*. PhD thesis, University of California, Berkeley. [OSTI 816065](https://www.osti.gov/biblio/816065). p. 81, Fig. 3.7. [Return to the slot](#theory-6.7.3-p13).
