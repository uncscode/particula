# How the same release curve can hide different vapor uptake

A particle can release tracer slowly because it holds the tracer strongly or because some of it is hard to reach. We asked whether a release curve in a closed chamber could resolve that ambiguity. For the pair below, even continuous sampling leaves the ambiguity intact. The [vapor pulse in the main study](index.md) changes the starting phase and tests capacity directly.

## Uniform particle doses can give identical release at every time

The effective saturation concentration ($C^*$, in µg/m³) sets the equilibrium split between particles and vapor. We use $K$ for the model’s $C^*$ in a fully accessible host and $M$ for the dry absorbing organic mass per volume of air. Equating $K$ to a [heated sample’s apparent $C^*$](measurement.md) is one scenario.

Let $P$ and $G$ denote particle and gas tracer mass per volume of air. With full access at equilibrium, $P/G=M/K$ and the particle fraction is $M/(M+K)$. A lower $K$ favors particles at fixed $M$. We work in the trace limit so that neither $M$ nor the particle size depends on tracer transfer.

In an external mixture, suppose a fraction $a$ of the host mass is in particles that mix rapidly. The rest cannot exchange on the experimental timescale. We give both classes the same diameter, density and intrinsic affinity for the tracer. If $x$ denotes tracer in the mobile particles, then

$$
\dot x=akG-k(K/M)x,\qquad \dot G=-\dot x.
$$

The first term counts collisions with accessible particles. The second follows from equilibrium with their mass $aM$. Here $k$ is the gas removal rate in s⁻¹ if the entire population were a perfect sink at the assigned accommodation probability.

Start with one unit of particle tracer distributed in proportion to mass, so $x(0)=a$. In a second experiment start with one unit of gas. The fraction that reaches the gas in the first experiment is $E$. The fraction in particles in the second is $U$. Solving the linear equations gives

$$
E(t)=\frac{K}{M+K/a}\left[1-\exp\{-k(a+K/M)t\}\right],
\qquad U(t)=\frac{M}{K}E(t).
$$

For the fully mobile control, $a=1$ and $K_L=4.7863$ µg/m³, the W1c thermal value. For the partly blocked case choose $K_H=13$ µg/m³. To match the amplitude at $M_*=5$ µg/m³ set

$$
a=\left[1+M_*(1/K_L-1/K_H)\right]^{-1}=0.6024.
$$

Matching the exponential rate then requires a mass accommodation coefficient of 0.5458 in the high-$K$ case, with unity in the low-$K$ case. Both release 0.48885 of the starting particle dose at 900 s. This is more than 99% of their common limiting release. The test chiefly measures capacity by then. They take up 0.51068 and 0.18802 of the vapor dose. The F11 value of 5.2481 instead requires $a=0.6377$ and accommodation 0.5688.

The relation $ME=KU$ follows from [detailed balance](https://www.stat.berkeley.edu/~aldous/RWG/Chap3.pdf) for a fixed, reversible network. A capacity-weighted sum over particle states exchanges the initial and final states in the propagator. First-order losses subtract diagonal terms and preserve this symmetry if the loss operator is the same for both pulses. Individual compartments can have different loss rates. Unequal enrichment of tracer in the initial particle classes breaks the inference. [The enriched start](access.md) shows how the inferred value can remain constant and wrong.

## A later sample can expose slow diffusion throughout the particle

A simpler rival has a uniform, slowly diffusing interior. For a sphere of radius 100 nm and $K=13$ we solved for the bulk diffusivity that matches the 15-minute W1c release. It takes $5.48\times10^{-19}$ m²/s. After one hour 31.6% of the starting particle tracer remains, compared with 51.1% for the fully mixed low-$K$ control. A later sample could distinguish those two. Waiting longer cannot distinguish the exact release match above.

An instantaneous dilution from equilibrium at $M_i$ to $M$ starts with $K/M_i$ units of gas per unit of particle tracer. Linearity then gives the particle amount

$$
1-E+(K/M_i)U=1-(1-M/M_i)E.
$$

A single dilution to the matching loading is redundant with release under these conditions. A direct source measurement of $G/P$ can distinguish the two specified starting states. A second final loading can also break the match if host composition stays fixed.

## Counting source vapor reverses the ranking in the dilute plume

We prescribed $M(t)=M_i\exp(-0.43t)$ with time in hours. The rate is a smoke dilution scenario informed by [June et al. (2022)](https://doi.org/10.5194/acp-22-12803-2022). It gives a 3.63-fold dilution in three hours. The host stays dry at 298 K. Pure dilution removes particles and gas proportionally. We report tracer per unit of a conserved diluent, so the curves show the additional effect of exchange. We omit changes in composition, chemical loss, new particles and background aerosol in this comparison.

![Starting at 5 micrograms per cubic meter, the blocked case retains more particle tracer. Starting at 50, the fully mobile case retains more.](../../../images/xie-matrix/histories.webp)

*Each simulation starts with one unit of particle tracer distributed in proportion to host mass and an initial gas amount of $K/M_i$. Final tracer concentrations per volume of air would also include the factor 0.2753 from dilution.*

| Initial $M_i$ (µg/m³) | Model | Initial gas per particle mass of tracer | Final particles per initial particle dose | Final particles per initial total dose |
|---:|---|---:|---:|---:|
| 5 | Fully mobile | 0.957 | 0.445 | 0.227 |
| 5 | Partly blocked | 2.600 | 0.593 | 0.165 |
| 50 | Fully mobile | 0.096 | 0.815 | 0.743 |
| 50 | Partly blocked | 0.260 | 0.736 | 0.584 |

Read the first two rows as a budget for one unit of initial particle tracer. The fully mobile case starts with $1+0.957$ units across both phases, so its final particle share is $0.445/1.957\approx0.227$. The partly blocked case starts with $1+2.600$ units, giving $0.593/3.600\approx0.165$. Its larger vapor reservoir lets it retain more per starting particle dose while keeping a smaller share of the total.

For an air sampler, include dilution once. If the partly blocked plume starts with 1 ng/m³ of particle tracer, it ends with about $1\times0.593\times0.2753\approx0.163$ ng/m³. For a comparison normalized to a conserved diluent, use 0.593 directly. The [baseline rows in `plumes.csv`](replay.md) store the two normalizations as `per_particle` and `per_total`.

We set the crossing near 5 µg/m³ by our choice of $a$. At a fully relaxed final loading $M_f$, the sign of the retention difference per initial particle dose changes with $M_*-M_f$. The two source gas fractions differ by construction. Using a common total dose favors the low-$K$ model at both starting loadings. Giving the slow class a diffusivity of $10^{-19}$ m²/s also removes the advantage of blocking in the dilute start. Its retention falls from 0.593 to 0.439.

## The estimated average viscosity is too low for the slow case

[Xie et al.](https://doi.org/10.1073/pnas.2614944123) estimated glass transitions for assigned formulas. Combining their signal-weighted W1c value, 226 K, with the [DeRieux et al. viscosity relation](https://doi.org/10.5194/acp-18-6331-2018) at fragility parameter 10 gives about 41 Pa s. Using mass weights gives 84 Pa s. For comparison, a Stokes–Einstein estimate with tracer radius 0.35 nm needs about 1.14 million Pa s to give the uniformly slow diffusion match. The measured formula distribution offers little support for assigning such viscosity to the whole sample. We also lack a measurement of a separate immobile population.

These estimates depend on an incomplete set of formulas, ion response, mixing rules and the validity of [Stokes–Einstein scaling in viscous organic material](https://doi.org/10.1039/C5SC03223G). A direct viscosity measurement and a particle-resolved assay of tracer abundance would narrow the range. The [accessibility test](access.md) uses measured viscosity scales from a different smoke experiment to see how much this uncertainty matters.

## What Particula computes

The particles have density 1300 kg/m³ and diameter 200 nm. We assign the tracer a gas diffusivity $D_g=10^{-5}$ m²/s at 1013 hPa. We use Particula's molecular speed $\bar v$, Knudsen number based on $3D_g/\bar v$, vapor transition correction $\beta$ and first-order mass transport coefficient. With number concentration $N$ and radius $r$, $k=N4\pi rD_g\beta$. At 162.14 g/mol the path length is about 152 nm. The number concentration follows the prescribed host mass. In the ideal trace calculations $K$ includes any surface equilibrium correction.

The study code couples this conductance to gas and concentric finite volumes. Interface fluxes follow Fick's law. Gas resistance and the outer half-cell resistance act in series. Volume weights symmetrize the conservative operator, whose exponential advances each interval at its midpoint conditions. A square spacing toward the surface resolves thin diffusion layers. At 192 shells the largest absolute pulse error against a separate continuum Laplace inversion is 0.000021 or less on the tested grid. Uniform spacing can leave errors above 0.002 at the same count. A separate Runge–Kutta calculation reproduces the four plotted endpoints within 0.000002.

[Test uptake in a chamber](experiment.md) · [Download the scripts, tables and checks](replay.md)
