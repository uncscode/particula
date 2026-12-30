---
description: Derive the Fuchs Brownian coagulation kernel, locate its square-root-of-two factors, and count valid particle-resolved collision pairs.
---

# Brownian coagulation and distinct-pair sampling

How does Brownian motion bring two particles into contact?
[Section 3.5](../properties/brownian-motion.md#theory-3.5.3) shows when
diffusion describes the approach of a pair all the way to contact. Far apart, they
approach by diffusion. Close to contact, they cross the remaining gap by
thermal motion. The Fuchs kernel matches those two descriptions at a distance
set by how far the particles move relative to each other. For identical
particles, that relative distance is $\sqrt{2}$ times the single-particle
distance. The mean relative speed also has a $\sqrt{2}$ factor, which enters
the rate through the ballistic flux.

Once the kernel gives a rate for a pair, the sampler has to count each possible
encounter once. Two particles of the same radius still form a physical pair.
The rate for that pair and the number of available pairs enter the calculation
in different places.

## The single-particle collection distance

The matching distance starts with a geometric question. How far from the
contact surface does a single thermal jump carry a particle? Consider dilute,
spherical particles in a gas at temperature $T$, with negligible long-range
interactions. For a particle of diameter $d=2r$ and mass $m$, let $D$ be its
[translational diffusivity](../properties/brownian-motion.md#theory-3.5.1)
[m²/s] and $c=\sqrt{8k_\mathrm{B}T/(\pi m)}$ its
Maxwellian mean speed [m/s]. [Section 3.5](../properties/brownian-motion.md#theory-3.5.3) uses $\kappa$ for diffusivity and $D$
for diameter. Fuchs defines the effective particle jump length
$\ell=8D/(\pi c)$ [m].

Two equal particles touch when their centres are $d$ apart. Imagine an outward
jump of length $\ell$ starting on the sphere of possible contact positions
around one centre. Let $\theta$ be the angle from the outward normal. A
direction uniform in solid angle over the hemisphere has $u=\cos\theta$
uniform on $[0,1]$. The law of cosines gives the final distance from the
centre. Subtracting $d$ and averaging over directions gives the mean radial
overshoot $g$ [m].

![An outward jump of length ℓ starts at angle θ to the surface normal. The final distance s from the reference centre exceeds the contact radius d.](../../images/coagulation/fuchs-single-particle-jump.svg)

The schematic shows the overshoot $s(\theta)-d$ for one jump. The integral
averages that overshoot over the outward hemisphere.

$$
\begin{aligned}
g(d,\ell)
&=\int_0^1\left(\sqrt{d^2+\ell^2+2d\ell u}-d\right)\,du \\
&=\frac{(d+\ell)^3-(d^2+\ell^2)^{3/2}}{3d\ell}-d .
\end{aligned}
$$

For short jumps, the overshoot is approximately the mean radial projection,
$g\simeq\ell/2$. For long jumps, it approaches the jump length with a
geometric correction, $g\simeq\ell-d/2$. Fuchs calls the single-particle
result $\delta'$ in Eq. 49.13. He then estimates the relative overshoot for
two identical particles as $\delta\simeq\sqrt{2}\,\delta'$, a relation he
uses again in Eq. 49.20.
[Fuchs (1955), §49, pp. 262–263](https://djvu.online/jpg2/q/K/2/qK2qDndiAAjHI/136.webp) ·
[pp. 264–265](https://djvu.online/jpg2/q/K/2/qK2qDndiAAjHI/137.webp)

## Two relative-motion quantities

For a pair $i,j$, $R$ is the centre separation at contact. The matching
surface lies farther out, at $R+\Delta$. Particula first calculates each
overshoot $g_i$ using that particle's own diameter, then combines the two
overshoots. The same relative-motion description adds their diffusivities.

$$
R=r_i+r_j,\qquad
D_{ij}=D_i+D_j,\qquad
\Delta=\sqrt{g_i^2+g_j^2}.
$$

For equal particles, the combined distance reduces to Fuchs's $\sqrt{2}\,g$.
Adding the variances of independent displacements motivates the
root-sum-square. Applying it to mean geometric overshoots makes it an
approximation. Jacobson et al. and PartMC use the same placement of the factor.
PartMC uses mobility radii to calculate the individual overshoots.
[Jacobson et al. (1994), §3.3, pp. 1331–1332, Eqs. 17 and 20–22](https://web.stanford.edu/group/efmh/jacobson/Articles/VII/ModCoag.pdf#page=5) ·
[PartMC 2.6.1 implementation](https://lagrange.mechse.illinois.edu/partmc/partmc-2.6.1/doc/html/coag__kernel__brown_8_f90_source.html)

The ballistic flux depends on the mean relative speed. For independent
Maxwellian velocities at the same temperature, the difference of the two
velocities is exactly Maxwellian. Its component variances add, giving
reduced mass $\mu_{ij}=m_i m_j/(m_i+m_j)$ and mean speed

$$
c_{ij}=\sqrt{\frac{8k_\mathrm{B}T}{\pi\mu_{ij}}}
=\sqrt{c_i^2+c_j^2}.
$$

For equal particles, $c_{ij}=\sqrt{2}\,c$. In the flux balance, this factor
sets how quickly particles cross the contact surface. The geometric factor
sets the location at which the two fluxes are matched.
[Fuchs (1955), Eqs. 49.16–49.17](https://djvu.online/jpg2/q/K/2/qK2qDndiAAjHI/137.webp)

## Matching diffusion to ballistic motion

![A dashed matching sphere at R plus Δ surrounds the contact sphere at R. An inward diffusion arrow reaches the dashed boundary and a straight ballistic arrow continues to contact.](../../images/coagulation/fuchs-matching-sphere.svg)

In this cross-section, the concentration $n'$ at the dashed boundary connects
the outer diffusive flux to the inner ballistic flux.

At steady state, diffusion supplies successful encounters at the same rate
that particles cross the contact surface and stick. Let $n_\infty$ be the
concentration far away and $n'$ the concentration at the matching sphere.
The steady profile at centre separation $s$ is
$n(s)=n_\infty+(n'-n_\infty)(R+\Delta)/s$. Integrating the inward gradient
over that sphere gives $4\pi D_{ij}(R+\Delta)(n_\infty-n')$.

Inside the matching sphere, isotropic Maxwellian motion supplies an inward
flux of $n'c_{ij}/4$ per unit area. Multiplying by the contact area $4\pi R^2$
and the sticking probability $\alpha>0$ gives the successful collision rate
$\pi R^2\alpha c_{ij}n'$. Equating the two rates and eliminating $n'$ gives
the pair kernel $K_{ij}$ [m³/s].

$$
\frac{1}{K_{ij}}=
\frac{1}{4\pi D_{ij}(R+\Delta)}
+\frac{1}{\pi R^2\alpha c_{ij}}.
$$

The [two-volume example](../../studies/tutorials/coagulation-populations/brownian_recipe.py)
uses this kernel to check that doubling both the bin counts and air volume
preserves the number density trajectory.

In the continuum limit, $\Delta/R$ tends to zero and the diffusive
resistance dominates, giving $K_{ij}\simeq4\pi D_{ij}R$. In the
free-molecular limit the ballistic resistance dominates, giving
$K_{ij}\simeq\pi R^2\alpha c_{ij}$.
[Fuchs (1955), Eqs. 49.15–49.25](https://djvu.online/jpg2/q/K/2/qK2qDndiAAjHI/137.webp)

The extra $\sqrt{2}$ used by SootLib scales each full $g_i$ and gives
$\Delta=2g$ for equal particles. A larger matching sphere lowers the
diffusive resistance and raises the kernel. Both limiting rates still hold.
The difference shows up in the transition regime, where both resistances
matter. Applying the factor just to the cubic quotient would leave an
overshoot of $(\sqrt{2}-1)d$ even as $\ell\to0$ and distort the continuum
rate.
[SootLib implementation](https://ignite.byu.edu/sootlib_documentation/coagulation_model___f_u_c_h_s_8cc_source.html) ·
[Transition-regime validation](../../studies/validation/coagulation/brownian-kernel/index.md#brownian-kernel-comparisons)

## Counting distinct pairs in one bin

The diagonal kernel value $K(r,r)$ gives the rate for two particles of the
same radius. In the sampler they occupy two distinct slots. A bin of $N$
unit-weight slots has $N(N-1)$ ordered draws of distinct slots. Each pair
appears in both orders, giving $M=N(N-1)/2$ physical pairs.

![A two-by-two slot matrix marks A with A and B with B as self-pairs. The off-diagonal entries A with B and B with A both represent the same physical pair.](../../images/coagulation/same-bin-pairing.svg)

With two slots, excluding the diagonal leaves two draw orders for one
possible collision.

In volume $V$, each pair has collision intensity $K_{ij}/V$ [s⁻¹]. If all
pairs have the same kernel $K$, their total intensity is $KN(N-1)/(2V)$.
Each merger removes one particle from the total population. For number
concentration $n=N/V$, the macroscopic limit is $dn/dt=-Kn^2/2$. This
counting argument gives the factor of $1/2$ in Fuchs's table, which reports
the coefficient of $-n^2$.
[Fuchs (1955), §49, Eqs. 49.10–49.12](https://djvu.online/jpg2/q/K/2/qK2qDndiAAjHI/136.webp) ·
[Riemer et al. (2009), §4](https://doi.org/10.1029/2008JD011073)

### How long does it take to halve the number concentration?

For a constant pair kernel in a closed, well-mixed population, the
reciprocal concentration grows linearly. Integrating the macroscopic
balance from $n(0)=n_0$ gives

$$
\frac{1}{n(t)}-\frac{1}{n_0}=\frac{Kt}{2},\qquad
n(t)=\frac{n_0}{1+K n_0 t/2}.
$$

The first halving takes $2/(K n_0)$ seconds. [Section 5.2](coagulation-statistics.md#theory-5.2.2) works out
what the surviving particles then contain, writing $N$ for the concentration
$n$ and $M$ for the box count. The next halving takes twice as long
because each remaining particle has fewer potential partners. With
$K=10^{-15}$ m³/s and $n_0=10^9$ m⁻³, the first halving takes 2 million
seconds. The [constant-kernel study](../../studies/validation/material-properties/process-references.md#constant-kernel-coagulation)
stops one tenth of the way there, when $10/11$ of the initial number
remains. For a size-dependent Brownian kernel, the mix of pairs changes
as particles grow. Use the evolving size distribution to calculate the
loss rate in that case.

### Counting encounters between two size bins

Suppose one bin holds three unit-weight particles of radius $r_i$ and a
second holds two of radius $r_j$. The first bin contains three unordered
pairs, the second contains one, and the two bins together supply six
cross-bin pairs. In a box of volume $V$, the initial collision intensity is

$$
\frac{3K_{ii}+6K_{ij}+K_{jj}}{V}.
$$

The six cross-bin pairs already count every small–large combination once.
If you sum over the upper triangle of a kernel matrix, use $N_i N_j$ for
each off-diagonal entry and $N_i(N_i-1)/2$ on the diagonal. With a constant
kernel the weights sum to ten, the number of distinct pairs among five
particles. After a merge, recompute the counts for the new population.

The CPU sampler draws uniformly from all $N$ slots for the first particle
and from the remaining $N-1$ for its partner. Either order gives the same
pair, so its proposal probability is $2/[N(N-1)]=1/M$ per trial. For $S$
trials in a step of duration $\Delta t$, the sampler accepts a proposal with
probability
$p_{ij}=K_{ij}\Delta t M/(SV)$. When all trial probabilities are at most
one, the expected number of accepted proposals before resolving competing
mergers is

$$
S\sum_{i<j}\frac{p_{ij}}{M}
=\frac{\Delta t}{V}\sum_{i<j}K_{ij}.
$$

With independent draws from the full bin, a fraction $1/N$ of proposals
select the first slot again. Discarding those proposals at the original
trial count and acceptance rate retains only $(N-1)/N$ of the valid
encounters. In a two-slot bin, half the expected encounters are lost.
Choosing a distinct partner before applying the acceptance probability
avoids that loss. The timestep formula still approximates the continuous-time
probability. For a lone pair with constant kernel, the exact probability is
$1-\exp(-K\Delta t/V)$.
[Particula sampler correction](https://github.com/uncscode/particula/commit/90009c1a601ca5255c020dec1fa9a544275852df) ·
[Gillespie (1975)](https://journals.ametsoc.org/view/journals/atsc/32/10/1520-0469_1975_032_1977_aemfns_2_0_co_2.xml)

## What a merge must conserve

A merger reduces the population while conserving the represented mass of each
species. When two slots each represent $w$ particles, the merger adds the
per-particle masses and charges into one slot that still represents $w$
particles, and clears the other slot. For species $s$, the initial mass
$w m_{i,s}+w m_{j,s}$ becomes $w(m_{i,s}+m_{j,s})$. Charge follows the same
identity and the total represented count decreases by $w$.

When a slot was both donor and recipient, the historical merge could put the
mass back in the slot and clear its count. The mass array could look the same
while the represented mass $\sum_i w_i m_{i,s}$ fell. Counting distinct
accepted pairs checks the event rate. Comparing the count-weighted inventory
before and after the step checks conservation.
[Same-bin rate and mass-loss replay](../../studies/validation/coagulation/brownian-kernel/index.md#same-bin-sampling-and-mass-loss)
