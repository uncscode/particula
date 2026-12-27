---
theorySection: true
theorySymbols:
  N: number-concentration@theory-5.2.1-p10
  D: diameter@theory-5.2.1-p1
  K: local-pair-kernel@theory-5.2.1-p1
  t: local-time@theory-5.2.1-p10
  τ: local-halving-time@theory-5.2.1-p3
  M: local-box-count@theory-5.2.1-p10
  V: local-box-volume@theory-5.2.1-p1
  k: local-units-per-particle@theory-5.2.2-p1
  i: local-parent-units@theory-5.2.2-p1
  j: local-partner-units@theory-5.2.2-p1
  θ: local-scaled-time@theory-5.2.2-p8
  λ: local-loss-rate@theory-5.2.2-p14
  s: local-halving-spread@theory-5.2.3-p2
  f: local-particle-property@theory-5.2.4-p1
  ε: local-dissipation-rate@theory-5.2.5-p1
  ν: local-kinematic-viscosity@theory-5.2.5-p1
  π: local-circle-constant@theory-5.2.6-p6
  α: local-sticking-probability@theory-5.2.6-p1
  β: local-further-contacts@theory-5.2.6-p2
  p: local-return-chance@theory-5.2.6-p3
description: Calculate how long collisions take to halve a particle count, find what the survivors contain, and see when sticking, turbulence or particle shape changes the rate.
---

# 5.2 Coagulation kernels and collision statistics

<a id="theory-5.2"></a>
<a id="theory-5.2-fig1"></a>
![Sixteen separate spheres on the left become eight particles on the right after one halving time. Four of the eight are still single spheres, two are doubles, one holds three spheres and one holds five. All 16 spheres are still there.](../../images/coagulation-statistics/toc.svg)

<a id="theory-5.2-p1"></a>
Smoke with a million particles in every cubic centimetre, each 100 nm across, loses half of its count in 23 minutes as particles collide and stick. This is **coagulation**. Nothing has left the air. Did every particle find a partner? No. Count each merged particle as one. If any two particles are equally likely to collide, half of the survivors are still single spheres, a quarter are doubles, and the rest hold three or more. Dilute the smoke tenfold and the same halving takes 3.9 hours, because each particle then has a tenth as many partners. These times assume neutral spheres of density 1000 kg m⁻³ that merge on contact, in uniformly mixed air with no other source or loss.

## Knowledge graph

<a id="theory-5.2-fig2"></a>
![Concept map in reading order. The kernel for a 100 nm and a 10 nm sphere is 17 times that of two 100 nm spheres. The kernel divided by the volume is the collision rate of one pair. Four particles make six pairs, and a large number M make about M squared over two. Kernel and pairs multiply to drive survivors. The material of sixteen spheres ends up in eight particles after 2 over K N0, with four single, two doubles, one triple and one quintet of five. Count is halved. Chance shifts the halving time by 38% in a box of 16 and by 4.8% in a box of 1000. Material is unchanged if nothing leaves the air. A band below asks what changes the kernel. Turbulent stirring matters above a few micrometres. With one contact in four sticking, a 10 nm pair coagulates 3.9 times slower and a 1 µm pair 9% slower. An open soot cluster coagulates between 0.9 and 2 times as fast as a solid sphere of equal mass, depending on the target width.](../../images/coagulation-statistics/graph.svg)

<a id="theory-5.2-p2"></a>
Read down the map. The kernel $K$, in m³ s⁻¹, measures how readily one pair meets, like a volume of air searched each second. Divide it by the air volume to get the rate at which one pair merges, then multiply by the number of pairs, about $M^2/2$ for $M$ particles, to get mergers per second. Each merger lowers the count by one. If the smoke starts with $N_0$ particles per cubic metre, half are gone after $2/(KN_0)$. Now follow the 16 spheres into Survivors. The count halves and the material does not change. If the material falls too, something else is removing particles. Chance makes a box of 16 early or late, typically by 38% of the halving time. (Merged spheres are drawn side by side to be counted. The calculations fuse them until Section 5.2.7.) A small sphere beside a large one raises the kernel 17 times. The band at the bottom shows what else changes it: stirring, sticking and particle shape.

<a id="theory-5.2.1"></a>
## 5.2.1 Pair counting and collision kernels

<a id="theory-5.2.1-p1"></a>
How often do two particles meet? Put them in a well-mixed volume $V$ of still air, and until Section 5.2.6 let every collision be a merger. They collide at the rate $K/V$, where $K$ is the **coagulation kernel** in m³ s⁻¹. Particles of diameter $D\approx100$ nm meet by [Brownian motion](../properties/brownian-motion.md#theory-3.5.3), the random motion caused by gas molecules. A wide particle is a large target but moves slowly. A small one moves fast but is easy to miss. An unequal pair has one of each and collides sooner than two equal particles [[1]](#sp "Seinfeld & Pandis (2016) · §13.3.1, pp. 548–550, Tables 13.2–13.3 · Kernels of equal and unequal pairs and why unequal pairs collide faster.").

**Kernels for pairs of spheres.** A small particle and a large one collide far faster than two equal ones.

| Pair of spheres | Kernel $K$ (m³ s⁻¹) |
| --- | ---: |
| 100 nm and 100 nm | 1.43 × 10⁻¹⁵ |
| 10 nm and 10 nm | 1.91 × 10⁻¹⁵ |
| 1 µm and 1 µm | 6.76 × 10⁻¹⁶ |
| 10 nm and 100 nm | 2.38 × 10⁻¹⁴ |
| 10 nm and 1 µm | 3.19 × 10⁻¹³ |

<a id="theory-5.2.1-p2"></a>
These kernels are for spheres of density 1000 kg m⁻³ in air at 293.15 K and 101,325 Pa. They come from the [Fuchs kernel](brownian-coagulation.md#matching-diffusion-to-ballistic-motion), which joins diffusion far from contact to straight flight close to it. To follow the approach to contact when the spheres attract or repel each other, see [how dispersion and polarization change the encounter rate](interparticle-forces.md).

<a id="theory-5.2.1-p10"></a>
Now count pairs. The volume holds $M$ particles, or $N=M/V$ per cubic metre. Each has $M-1$ possible partners, and counting each pair once gives $M(M-1)/2$, close to $M^2/2$ for a large population. As time $t$ passes, every collision turns two particles into one and lowers the count by one [[2]](#fuks "Fuks (1958 translation) · §49, p. 332, Eqs. 49.10–49.12 · Factor of one half and loss of one particle per contact. Fuks's K₀ is half of our K.").

<a id="theory-5.2.1-eq1"></a>
[Equation 5.2.1.1](#theory-5.2.1-eq1) · Loss of count when every pair has the same kernel

$$
\frac{dN}{dt}=-\frac{K N^2}{2},
\qquad
N(t)=\frac{N_0}{1+t/\tau},
\qquad
\tau=\frac{2}{K N_0}.
$$

<a id="theory-5.2.1-p3"></a>
The time $\tau$, not the velocity response time of Section 3.5, is when the starting count $N_0$ has halved. It depends on the count and the kernel, so doubling either one halves the time. The next halving takes twice as long because fewer partners remain. Put another way, $1/N$ rises in a straight line, $1/N=1/N_0+Kt/2$, so the slope of a measured line gives $K$. In a hot gas, compare [the wait for a tagged particle to collide with the time for the whole count to halve](../industry/high-temperature-particle-synthesis.md#theory-18.2.1-p12).

<details class="theory-proof">
<summary>Show full derivation · From pairs in a box to a halving time</summary>

<a id="theory-5.2.1-p5"></a>
Multiply the number of pairs by the rate $K/V$ of each. Divide by $V$ to get the change in $N=M/V$.

<a id="theory-5.2.1-eq2" tabindex="-1"></a>
[Equation 5.2.1.2](#theory-5.2.1-eq2)

$$
\frac{dN}{dt}=-\frac{1}{V}\,\frac{K}{V}\,\frac{M(M-1)}{2}
=-\frac{K}{2}N\left(N-\frac1V\right)
\;\longrightarrow\;-\frac{KN^2}{2}
\quad\text{as}\quad M\gg1 .
$$

<a id="theory-5.2.1-p6"></a>
Divide by $-N^2$. The left side is the rate of change of $1/N$, so $1/N=1/N_0+Kt/2$. Setting $N=N_0/2$ gives $\tau=2/(KN_0)$. Some books print half of our $K$ and write the loss as $KN^2$. The linked page on the Fuchs kernel writes $n$ for our $N$, uses capital $N$ for our box count $M$, and $M$ for the number of pairs.

</details>

<a id="theory-5.2.1-p7"></a>
The code finds the halving time of the opening smoke. A million particles per cubic centimetre is $N_0=10^{12}$ m⁻³, so $\tau=2/(1.43\times10^{-15}\times10^{12})=1400$ s, or 23 minutes. It also asks how long one new 10 nm particle survives in that smoke. That particle can meet any of $N_0$ others, with no factor of one half. While the smoke stays near $N_0$, its mean lifetime is $1/(K_\text{mix}N_0)$, where $K_\text{mix}$ is the kernel between the 10 nm and the 100 nm spheres.

```python
import numpy as np
import particula as par

diameter = np.array([10e-9, 100e-9])          # m
mass = 1000 * np.pi / 6 * diameter**3         # kg, at 1000 kg/m3
kernel = par.dynamics.get_brownian_kernel_via_system_state(
    particle_radius=diameter / 2,             # m
    particle_mass=mass,
    temperature=293.15,                       # K
    pressure=101325,                          # Pa
)                                             # m3/s
smoke = 1e12                                  # 100 nm particles per m3

half = 2 / (kernel[1, 1] * smoke)
meet = 1 / (kernel[0, 1] * smoke)
print(f"100 nm pair kernel  {kernel[1, 1]:.3g} m3/s")
print(f"Smoke count halves  {half / 60:.1f} min")
print(f"10 nm with 100 nm   {kernel[0, 1]:.3g} m3/s")
print(f"10 nm mean lifetime {meet:.0f} s")
```

```text
100 nm pair kernel  1.43e-15 m3/s
Smoke count halves  23.3 min
10 nm with 100 nm   2.38e-14 m3/s
10 nm mean lifetime 42 s
```

<a id="theory-5.2.1-p8"></a>
A 10 nm particle lasts 42 seconds on average, too short for the smoke to thin. A 100 nm particle in the starting smoke collides 17 times less often, the ratio of the two kernels, or once in 11.6 minutes. Its partners thin out while it waits, so its mean wait is about twice that, close to one halving time. Each capture adds only a thousandth to the larger particle’s mass. So small particles disappear onto larger ones long before the larger ones find each other.

<a id="theory-5.2.1-p9"></a>
Measured counts often follow the straight line in $1/N$. Fuks reports that in dozens of experiments they did so while the count fell 10 to 30 times. Growth lowers the kernel and a widening range of sizes raises it, and the two partly cancel. He names an exception, thin smokes of particles 100 to 140 nm across, whose $K$ fell noticeably. Our spheres are that size, and Section 5.2.2 finds that their line bends too. In one careful series of fogs, the calculated kernels were 20 to 30% below the measured ones [[2]](#fuks "Fuks (1958 translation) · §49, pp. 343–344 · Straight lines in 1/n, the thin-smoke exception at 1 to 5 mg per cubic metre and the 20 to 30% gap. Only 15 to 20 droplets were sized in each fog. His one printed example, mineral oil with a mean radius of 0.263 µm, has 3.95 calculated against 4.78 × 10⁻¹⁰ cm³ s⁻¹ measured, 17% below. He prints half of our K.").

<a id="theory-5.2.2"></a>
## 5.2.2 Coagulation gain and loss

<a id="theory-5.2.2-p1"></a>
The count says how many particles remain. What do they contain? Treat each starting sphere as one unit and let $N_k$ be the concentration of particles made of $k$ units, so that $N$ is the sum of all $N_k$. A particle of $k$ units appears when parents of $i$ and $k-i$ units merge. It disappears when it meets a partner of any size $j$ [[1]](#sp "Seinfeld & Pandis (2016) · §13.3.2, pp. 551–552, Eqs. 13.57–13.59 · Gain with a factor of one half, loss without it.").

<a id="theory-5.2.2-eq1"></a>
[Equation 5.2.2.1](#theory-5.2.2-eq1) · Gain from smaller parents and loss to every partner

$$
\frac{dN_k}{dt}=\frac12\sum_{i=1}^{k-1}K_{i,k-i}\,N_i\,N_{k-i}
-N_k\sum_{j=1}^{\infty}K_{k,j}\,N_j .
$$

<a id="theory-5.2.2-p2"></a>
The half in the gain stops each pair of parents from being counted twice. The loss needs no half, even for two particles of the same size, because that collision removes both.

<a id="theory-5.2.2-p7"></a>
**Half of the survivors are still single when the count has halved.** To see why, give every pair the same kernel. A single sphere is lost when it meets anyone, at the rate $KN$, and no merger ever makes a new single. Each collision uses two particles but lowers the count by only one, so the count falls at half that fractional rate, $KN/2$. Whenever the count falls by 1%, the singles fall by 2%. Compounded, a count at a fraction $x$ of its start leaves the singles at $x^2$. When half of the count remains, one quarter of the spheres are still single, and one quarter of the start is half of the survivors.

<a id="theory-5.2.2-p8"></a>
The other sizes follow the same pattern. For a constant kernel the equation has an exact solution [[1]](#sp "Seinfeld & Pandis (2016) · §13.3.3, pp. 553–555, Eqs. 13.62–13.71 · Solution for a constant kernel from identical starting particles."). Write $\theta=t/\tau$ for time in units of the halving time.

<a id="theory-5.2.2-eq2"></a>
[Equation 5.2.2.2](#theory-5.2.2-eq2) · Particles of $k$ units, and their share of the survivors

$$
\frac{N_k}{N_0}=\frac{\theta^{\,k-1}}{(1+\theta)^{k+1}},
\qquad
\frac{N_k}{N}=\frac{\theta^{\,k-1}}{(1+\theta)^{k}} .
$$

<a id="theory-5.2.2-p9"></a>
At one halving time, $\theta=1$, the share of survivors is $1/2^k$. At $\theta=3$ a quarter of the count remains and a quarter of the survivors are single. The share of all material in particles of $k$ units is $kN_k/N_0$.

<details class="theory-proof">
<summary>Show full derivation · Checking the solution for every size</summary>

<a id="theory-5.2.2-p3"></a>
Sum the gain over $k$ and it becomes $KN^2/2$. The loss sums to $KN^2$. Their difference recovers [Equation 5.2.1.1](#theory-5.2.1-eq1). Now try $N_k=N_0\,g^2h^{k-1}$ with $g=1/(1+\theta)$ and $h=\theta/(1+\theta)$. Since $KN_0\,dt=2\,d\theta$, Equation 5.2.2.1 becomes the first line below. Direct differentiation of the trial form gives the second.

<a id="theory-5.2.2-eq3" tabindex="-1"></a>
[Equation 5.2.2.3](#theory-5.2.2-eq3)

$$
\begin{aligned}
\frac{d}{d\theta}\frac{N_k}{N_0}
&=\sum_{i=1}^{k-1}\frac{N_iN_{k-i}}{N_0^2}-\frac{2}{1+\theta}\frac{N_k}{N_0}
=\frac{(k-1)\,\theta^{k-2}}{(1+\theta)^{k+2}}-\frac{2\,\theta^{k-1}}{(1+\theta)^{k+2}},\\
\frac{d}{d\theta}\frac{\theta^{k-1}}{(1+\theta)^{k+1}}
&=\frac{(k-1)\,\theta^{k-2}(1+\theta)-(k+1)\,\theta^{k-1}}{(1+\theta)^{k+2}} .
\end{aligned}
$$

<a id="theory-5.2.2-p4"></a>
Expand the second line and collect powers of $\theta$. The coefficient of $\theta^{k-1}$ is $(k-1)-(k+1)=-2$, so the two lines agree. At $\theta=0$ only $k=1$ is present, as required.

</details>

<a id="theory-5.2.2-fig1"></a>
![Two sets of bars for particles of one to eight units after one halving time. The share of surviving particles falls by half with every added unit, 50, 25, 12.5 and 6.3 percent. The share of the material is 25 percent in singles, 25 percent in doubles, 19 percent in triples and 12.5 percent in fours, then falls slowly.](../../images/coagulation-statistics/shares.svg)

<a id="theory-5.2.2-p5"></a>
[**Figure 5.2.2.1.**](#theory-5.2.2-fig1) What the survivors contain after one halving time. Each collision uses two particles and removes only one, so half of the survivors are still single. The solid bars halve with each added unit. The hatched bars, the material, tie at 25% for singles and doubles and are the taller ones from triples on. A particle counter finds one single for every merged particle. On a filter that collects mass, three quarters of the material is in merged particles.

<a id="theory-5.2.2-p6"></a>
Real kernels depend on size. With the Fuchs kernel for 100 nm spheres that merge into larger spheres, Equation 5.2.2.1 gives a halving 2.5% later, and 49% of the survivors are single. The constant kernel works here because the Fuchs kernel hardly changes as the first particles merge. A double meets a single only 3% more slowly than two singles meet.

### When is one kernel not enough?

<a id="theory-5.2.2-p10"></a>
For equal 100 nm spheres that meet by Brownian motion, one kernel gives the halving time within 3% and the time to a tenth within 15%, but not the share of singles. It fails at once for mixed sizes, and it fails when dilution or loss to walls competes with collisions, or when the air takes longer than $\tau$ to mix.

<a id="theory-5.2.2-p16"></a>
Keep $\tau=2/(KN_0)$ fixed by the starting pair. With the Fuchs kernel our smoke then needs $10.3\,\tau$ to fall to a tenth, not $9\,\tau$, and 6% of the survivors are single, not 10%. The slope of $1/N$ has then dropped to 80% of its start. The bend is the same at any concentration, because $N_0$ only sets $\tau$, but it depends on the starting size. Spheres of 10 nm bend the other way and need only $7.0\,\tau$. In our smoke the singles run out early because large particles collect them quickly. A particle of ten units meets a single 10% faster than another single does. For mixed sizes, the kernels of 10 nm and 1 µm spheres differ by factors of up to 470.

<a id="theory-5.2.2-p13"></a>
A steady loss hides in the count. The single dilution in the opening only spaced the particles out, but a steady one keeps removing them. Suppose it removes particles as fast as collisions do at the start, a fraction $1/\tau$ per unit time. The count then halves in $0.41\,\tau$, 75% of the survivors are single and a third of the material is gone. Even a loss ten times slower brings the halving 13% early. [Equation 5.2.2.5](#theory-5.2.2-eq5), in the check below, covers any other rate. So a halved count alone does not prove coagulation. Check the total mass, and for mixed sizes the size distribution, because walls can take the smallest particles and hardly change the mass.

<details class="theory-proof">
<summary>Show a worked check · Solving for three kernels, and for a loss</summary>

<a id="theory-5.2.2-p11"></a>
The code solves Equation 5.2.2.1 for a constant kernel, the Fuchs kernel and the [turbulent kernel of Section 5.2.5](#theory-5.2.5-eq1). Here $\tau=2/(K_{11}N_0)$ is fixed by the kernel $K_{11}$ of two single spheres, so the count need not halve at exactly $\tau$. Divide by $N_0$ and use $\theta=t/\tau$ for time.

<a id="theory-5.2.2-eq4" tabindex="-1"></a>
[Equation 5.2.2.4](#theory-5.2.2-eq4)

$$
\frac{d}{d\theta}\frac{N_k}{N_0}=\sum_{i=1}^{k-1}\frac{K_{i,k-i}}{K_{11}}\frac{N_iN_{k-i}}{N_0^2}
-2\,\frac{N_k}{N_0}\sum_{j}\frac{K_{k,j}}{K_{11}}\frac{N_j}{N_0} .
$$

```python
import numpy as np
import particula as par
from scipy.integrate import solve_ivp

units = np.arange(1, 161)                     # up to 160 units per particle
size = 100e-9 * units ** (1 / 3)              # m, merged spheres
fuchs = par.dynamics.get_brownian_kernel_via_system_state(
    size / 2, 1000 * np.pi / 6 * size**3, 293.15, 101325)
shear = np.add.outer(size, size) ** 3         # Equation 5.2.5.1, scaled
constant = np.ones_like(shear)

def change(theta, share, kernel):             # Equation 5.2.2.1, doubled
    pairs = kernel * np.outer(share, share)
    gain = [np.trace(pairs[:n, :n][::-1]) for n in range(len(share))]
    return np.array(gain) - 2 * share * (kernel @ share)

def reach(kernel, left):                      # time and singles at a count
    stop = lambda theta, share, _: share.sum() - left
    stop.terminal = True
    run = solve_ivp(change, (0, 30), np.eye(len(units))[0], events=stop,
                    args=(kernel / kernel[0, 0],), rtol=1e-7, atol=1e-11)
    return run.t[-1], run.y[0, -1] / left

for name, kernel, left in [
    ("constant", constant, 0.5), ("Fuchs", fuchs, 0.5), ("shear", shear, 0.5),
    ("constant", constant, 0.1), ("Fuchs", fuchs, 0.1)]:
    time, single = reach(kernel, left)
    print(f"{name:8s} {left:.0%} left at {time:5.3f} tau, {single:.1%} single")
```

```text
constant 50% left at 1.000 tau, 50.0% single
Fuchs    50% left at 1.025 tau, 48.9% single
shear    50% left at 0.724 tau, 60.0% single
constant 10% left at 9.000 tau, 10.0% single
Fuchs    10% left at 10.304 tau, 5.8% single
```

<a id="theory-5.2.2-p12"></a>
The constant kernel returns the exact answers, $\theta=1$ and $\theta=9$. The first column is the kernel and the second is the count left.

<a id="theory-5.2.2-p14"></a>
Now let dilution remove a fraction $\lambda$ of all particles per unit time, with a constant kernel. The total obeys the first equation below, so $N_0/N$ grows at the rate $1/\tau+\lambda N_0/N$. Integrate from $N_0/N=1$ to 2 for the halving time $t_\text{half}$.

<a id="theory-5.2.2-eq5" tabindex="-1"></a>
[Equation 5.2.2.5](#theory-5.2.2-eq5)

$$
\frac{dN}{dt}=-\frac{KN^2}{2}-\lambda N,
\qquad
t_\text{half}=\frac1\lambda\ln\frac{1+2\lambda\tau}{1+\lambda\tau} .
$$

<a id="theory-5.2.2-p15"></a>
For $\lambda\tau=1$ this is $\ln(3/2)\,\tau=0.41\,\tau$, and for $\lambda\tau=0.1$ it is $0.87\,\tau$. The material falls by $e^{-\lambda t}$, to two thirds in the first case. Singles are lost at $KN+\lambda$ and the count at $KN/2+\lambda$, so the share of singles falls at $KN/2$. Integrated, that share is $(1+2\lambda\tau)/(2+2\lambda\tau)$ at the half count, or three quarters for $\lambda\tau=1$.

</details>

<a id="theory-5.2.3"></a>
## 5.2.3 Discrete and stochastic descriptions

<a id="theory-5.2.3-p1"></a>
The equations above hold for a very large population. A small box holds a whole number of particles, and each collision happens at a random moment. The wait for the next collision has an exponential distribution with mean $2V/[KM(M-1)]$, one over the summed rate of all pairs [[3]](#tb "Topping & Bane (2022) · §5.2.1, pp. 189–190, Algorithm 5.1 · Pair rate K/V and exponentially distributed waiting times."). Does a small box halve sooner or later than the equation says?

<a id="theory-5.2.3-p2"></a>
Neither, on average. Start $M_0$ particles in the box, an even number, with a constant kernel. Adding the mean waits down to $M_0/2$ gives exactly $\tau$, even for two particles. The box-to-box standard deviation $s$ of the halving time does depend on the count.

<a id="theory-5.2.3-eq1"></a>
[Equation 5.2.3.1](#theory-5.2.3-eq1) · Halving time of a small box

$$
\text{mean}=\tau=\frac{2V}{K M_0},
\qquad
\frac{s}{\tau}\approx\sqrt{\frac{7}{3M_0}} .
$$

<details class="theory-proof">
<summary>Show full derivation · Why the mean is exact</summary>

<a id="theory-5.2.3-p3"></a>
The mean waits telescope, because $1/[M(M-1)]=1/(M-1)-1/M$. The waits are independent and an exponential wait has a variance equal to its squared mean. For large $M_0$ the sum of variances approaches an integral.

<a id="theory-5.2.3-eq2" tabindex="-1"></a>
[Equation 5.2.3.2](#theory-5.2.3-eq2)

$$
\begin{aligned}
\text{mean}&=\frac{2V}{K}\sum_{M=M_0/2+1}^{M_0}\left(\frac{1}{M-1}-\frac1M\right)
=\frac{2V}{K}\left(\frac{2}{M_0}-\frac{1}{M_0}\right)=\tau,\\
\frac{s^2}{\tau^2}&=\sum_{M=M_0/2+1}^{M_0}\frac{M_0^2}{M^2(M-1)^2}
\approx M_0^2\int_{M_0/2}^{M_0}\frac{dM}{M^4}=\frac{7}{3M_0}.
\end{aligned}
$$

<a id="theory-5.2.3-p4"></a>
The exact sum gives 100% for 2 particles, 38% for 16, 15% for 100 and 4.8% for 1000. The approximation is within 0.2% of the exact spread from 16 particles up.

</details>

<a id="theory-5.2.3-fig1"></a>
![Two panels of count against time in halving times, each with twelve random runs as thin lines and the average equation as a thick dashed curve. Boxes of 16 particles scatter widely in steps. Boxes of 1000 stay close to the curve. Marks at the half count show a standard deviation of 38 percent for 16 particles and 4.8 percent for 1000.](../../images/coagulation-statistics/boxes.svg)

<a id="theory-5.2.3-p5"></a>
[**Figure 5.2.3.1.**](#theory-5.2.3-fig1) Twelve random boxes at the same concentration, with 16 and with 1000 starting particles. The dashed curve is Equation 5.2.1.1. The bar shows the spread in the time to reach half the count, one standard deviation either way.

<a id="theory-5.2.3-p6"></a>
A simulation that follows individual particles has the same scatter. To bring the spread of one halving time to 5%, start with about 930 particles. With a constant kernel, averaging the halving times of smaller boxes does as well if they start with 930 particles in total, such as 58 boxes of 16.

<a id="theory-5.2.4"></a>
## 5.2.4 Material conservation

<a id="theory-5.2.4-p1"></a>
What survives a collision unchanged? Give every particle of $k$ units a property $f(k)$. A merger of $i$ and $j$ units removes $f(i)$ and $f(j)$ and adds $f(i+j)$. Sum over all pairs.

<a id="theory-5.2.4-eq1"></a>
[Equation 5.2.4.1](#theory-5.2.4-eq1) · Change of any total under coagulation

$$
\frac{d}{dt}\sum_k f(k)\,N_k
=\frac12\sum_{i}\sum_{j}K_{ij}N_iN_j\,\bigl[f(i+j)-f(i)-f(j)\bigr].
$$

<a id="theory-5.2.4-p2"></a>
Put the count, $f=1$, into the bracket and it equals −1, so number falls. Put in the mass, $f=k$, and it is zero for every kernel. The square, $f=k^2$, gives $2ij$, which is always positive. For identical starting spheres and a constant kernel, the sum of $k^2N_k$ grows steadily as $N_0(1+2\theta)$ and has tripled by the halving time. That sum matters for light. Spheres far smaller than the wavelength scatter in proportion to [the square of their volume](../optics/sphere-limits.md#theory-8.2.2-p1), so while the particles merge into spheres and stay that small, the same mass scatters three times as much.

<a id="theory-5.2.4-p3"></a>
Each material is conserved as well, because a merger adds those amounts too. But a material can end up in new company. Suppose half of the smoke spheres are soot and half are salt, with equal mass and equal kernels. At the half count one third of the survivors are mixed, and they hold five ninths of the mass. In your own simulation, [check each material’s total](brownian-coagulation.md#what-a-merge-must-conserve) as well as the count.

<details class="theory-proof">
<summary>Show a worked check · Soot and salt in 200 random boxes</summary>

<a id="theory-5.2.4-p4"></a>
A survivor of $k$ units holds one material only with probability $2^{1-k}$, the chance that every other unit matches the first. Multiply by the share of survivors $1/2^k$, or by the share of material $k/2^{k+1}$, and add over $k$.

<a id="theory-5.2.4-eq2" tabindex="-1"></a>
[Equation 5.2.4.2](#theory-5.2.4-eq2)

$$
\text{mixed survivors}=1-\sum_{k=1}^{\infty}\frac{2}{4^k}=\frac13,
\qquad
\text{mass in them}=1-\sum_{k=1}^{\infty}\frac{k}{4^k}=\frac59 .
$$

<a id="theory-5.2.4-p5"></a>
The code follows boxes of 1000 particles to the half count. It adds each material on its own and also tests the halving time and spread from Section 5.2.3.

```python
import numpy as np

rng = np.random.default_rng(52)
start, boxes = 1000, 200                      # particles per box, boxes
times, single, mixed, held = [], [], [], []
for _ in range(boxes):
    soot = [1] * (start // 2) + [0] * (start // 2)
    salt = [0] * (start // 2) + [1] * (start // 2)
    clock = 0.0                               # in units of tau
    while len(soot) > start // 2:
        count = len(soot)
        clock += rng.exponential(start / (count * (count - 1)))
        i, j = sorted(rng.choice(count, 2, replace=False))
        soot[i] += soot.pop(j)                # add each material separately
        salt[i] += salt.pop(j)
    a, b = np.array(soot), np.array(salt)
    both = (a > 0) & (b > 0)
    assert a.sum() == b.sum() == start // 2   # material is conserved
    times.append(clock)
    single.append(np.mean(a + b == 1))
    mixed.append(np.mean(both))
    held.append((a + b)[both].sum() / start)
print(f"Halving time   {np.mean(times):.3f} tau")
print(f"Box to box     {np.std(times, ddof=1):.3f} tau")
print(f"Still single   {np.mean(single):.3f} of survivors")
print(f"Mixed          {np.mean(mixed):.3f} of survivors")
print(f"Mass in mixed  {np.mean(held):.3f}")
```

```text
Halving time   1.001 tau
Box to box     0.046 tau
Still single   0.500 of survivors
Mixed          0.334 of survivors
Mass in mixed  0.556
```

<a id="theory-5.2.4-p6"></a>
Neither material gained or lost a unit. The shares match $1/2$, $1/3$ and $5/9$, and the spread matches 4.8% within sampling error.

</details>

<a id="theory-5.2.5"></a>
## 5.2.5 Turbulent droplet collisions and the Ayala kernel

<a id="theory-5.2.5-p1"></a>
The next three sections change the kernel itself. First, the air can move. Turbulence brings particles together because the air speed differs between two nearby points. For particles small enough to follow the air, the kernel depends on the rate $\varepsilon$ at which turbulence dissipates energy, in m² s⁻³, and on the kinematic viscosity of air $\nu$, here $1.5\times10^{-5}$ m² s⁻¹ [[1]](#sp "Seinfeld & Pandis (2016) · §13A.2, pp. 560–561, Eq. 13A.2 · Turbulent shear kernel. They put its match with Brownian motion near 5 µm where (ε/ν)^½ is about 10 per second. There our two kernels cross at 3.6 µm.").

<a id="theory-5.2.5-eq1"></a>
[Equation 5.2.5.1](#theory-5.2.5-eq1) · Contact kernel for particles carried by turbulent air

$$
K=\left(\frac{\pi\varepsilon}{120\,\nu}\right)^{1/2}(D_1+D_2)^3 .
$$

<a id="theory-5.2.5-p2"></a>
The cube makes size decisive. These are contact kernels, before the droplets disturb the air around each other.

**Equal pairs at $\varepsilon=0.01$ m² s⁻³.** Turbulence overtakes Brownian motion near 2.7 µm.

| Equal pair | Brownian kernel (m³ s⁻¹) | Turbulent kernel (m³ s⁻¹) | Turbulent / Brownian |
| --- | ---: | ---: | ---: |
| 100 nm | 1.43 × 10⁻¹⁵ | 3.3 × 10⁻²⁰ | 0.00002 |
| 1 µm | 6.76 × 10⁻¹⁶ | 3.3 × 10⁻¹⁷ | 0.05 |
| 2.7 µm | 6.2 × 10⁻¹⁶ | 6.6 × 10⁻¹⁶ | 1.1 |
| 10 µm | 6.0 × 10⁻¹⁶ | 3.3 × 10⁻¹⁴ | 56 |

<a id="theory-5.2.5-p5"></a>
Turbulence does nothing for our smoke. For equal 10 µm droplets it does nearly everything. When both act we add the two kernels, a common approximation.

<a id="theory-5.2.5-p4"></a>
The same cube breaks the constant-kernel picture. The kernel doubles when both partners double in volume. That growth nearly makes up for the lost partners, so at the half count each droplet still collides at 91% of its starting rate. If turbulent shear alone brings them together and every contact merges, identical droplets reach half their count in $0.72\,\tau$, with $\tau$ from the starting kernel ([check in Section 5.2.2](#theory-5.2.2-p11)), and 60% of the survivors are still single. More stay single than for a constant kernel because the merged droplets find each other first.

<a id="theory-5.2.5-p3"></a>
Cloud droplets need more than this equation. Gravity pulls a large droplet through the slower ones below it. Once two 10 µm droplets merge, they fall through their neighbors and touch them about 15 times as often as this turbulence would bring. For 10 µm and 20 µm water droplets in still air, the area they sweep times their difference in [settling speed](../properties/drag-inertia-settling.md#theory-3.3.3-p1) is 6.4 × 10⁻¹² m³ s⁻¹, 57 times the turbulent value from Equation 5.2.5.1. The [Ayala kernel](cloud-droplet-coagulation/droplet-coagulation-kernel-ayala2008.md#geometric-collision-kernel) combines settling with turbulence, including the lag of heavy droplets behind the eddies and their gathering in some regions.

<a id="theory-5.2.5-p6"></a>
All of these are contact kernels, also called geometric kernels. They count how often two spheres would touch if neither disturbed the air around the other. To get growth, multiply by a [collision efficiency](../clouds/droplet-spectra-warm-rain.md#theory-6.2.3-p2) for that disturbance and then by the fraction of encounters that end in a merger. A droplet that settles past another does not come back. In Brownian motion a bounced pair can.

<a id="theory-5.2.6"></a>
## 5.2.6 First contact, repeated encounters and sticking

<a id="theory-5.2.6-p1"></a>
Second, a touch may not be final. Suppose instead that each contact sticks with probability $\alpha=0.25$. Does coagulation run four times slower? For 10 nm particles, almost. For 1 µm particles it slows by only 9%. The difference lies in what happens after a bounce.

<a id="theory-5.2.6-p2"></a>
A pair that bounces is still close together. Large particles lose their direction within a small fraction of their own size, so they often wander back and touch again. Tiny ones fly straight off. Let $\beta$ be the average number of further contacts after the first, if none ever stuck. More returns mean more chances to stick.

<a id="theory-5.2.6-eq1"></a>
[Equation 5.2.6.1](#theory-5.2.6-eq1) · Kernel with sticking probability $\alpha$

$$
\frac{K(\alpha)}{K(1)}=\frac{\alpha\,(1+\beta)}{1+\alpha\beta},
\qquad
\beta=\frac{K_\text{b}}{K_\text{d}}=\frac{K_\text{b}}{K(1)}-1 .
$$

<a id="theory-5.2.6-p9"></a>
Two kernels set $\beta$. $K_\text{b}$ is for flying straight into contact, and $K_\text{d}$ is for diffusing to within one short flight of it.

**One contact in four sticks, Brownian motion only.** The smallest particles slow almost fourfold. Larger ones hardly slow while Brownian motion alone brings them together.

| Equal pair | Further contacts $\beta$ | $K(0.25)/K(1)$ |
| --- | ---: | ---: |
| 10 nm | 0.032 | 0.26 |
| 100 nm | 3.3 | 0.59 |
| 1 µm | 28 | 0.91 |
| 10 µm | 103 | 0.97 |

<a id="theory-5.2.6-p10"></a>
To get $K(\alpha)$ at any size, add `alpha_collision_efficiency=0.25` to the call in Section 5.2.1. It returns $K(\alpha)$ itself. Despite its name, that argument is the sticking probability, not the collision efficiency of Section 5.2.5.

<a id="theory-5.2.6-p6"></a>
To find $\beta$ by hand for equal spheres, multiply the target area $\pi D^2$ by their [mean relative speed](brownian-coagulation.md#two-relative-motion-quantities), 0.198 m s⁻¹ at 100 nm. That gives $K_\text{b}=6.23\times10^{-15}$ m³ s⁻¹, and at the same density and temperature it grows as $D^{1/2}$. Meanwhile $K_\text{d}$ falls with size and levels off near 1 µm, so $\beta$ climbs steeply. For two 200 nm spheres, $K_\text{b}=8.8\times10^{-15}$ and $K(1)=1.02\times10^{-15}$ m³ s⁻¹, so $\beta=7.6$ and the ratio is 0.74.

<a id="theory-5.2.6-p7"></a>
The table is for Brownian motion, where $\alpha$ counts single touches and returns add chances. For turbulence, let 0.25 instead be the fraction of whole encounters that end in a merger, however many touches each includes. That fraction multiplies the turbulent part directly. For two 10 µm droplets in the air of Section 5.2.5, the sum of the two kernels falls to $(0.25\times3.34+0.97\times0.06)/3.40=0.26$ of its value, not 0.97, with kernels in 10⁻¹⁴ m³ s⁻¹. This takes the collision efficiency as one. A lower efficiency shrinks the turbulent part and moves the ratio back toward 0.97.

<details class="theory-proof">
<summary>Show full derivation · Counting the returns</summary>

<a id="theory-5.2.6-p3"></a>
Draw a sphere around one particle, a short flight outside contact. Diffusion delivers partners to it with kernel $K_\text{d}$, and straight flight carries partners from it to contact with kernel $K_\text{b}$. For two 100 nm spheres $\beta=6.233/1.433-1=3.35$. By diffusion, partners leave the sphere for good in proportion to $K_\text{d}$, just as they arrive, while they fly into contact in proportion to $K_\text{b}$. The [flux balance](brownian-coagulation.md#matching-diffusion-to-ballistic-motion) therefore sets the odds of a touch before escape at $\beta=K_\text{b}/K_\text{d}$ to one, a chance $p=\beta/(1+\beta)$. A bounce returns the partner to the same sphere. If nothing sticks, the mean number of further contacts is $p/(1-p)=\beta$.

<a id="theory-5.2.6-p8"></a>
With sticking, a pair that has touched once sticks at the first contact, or bounces, returns and tries again. Sum those chances.

<a id="theory-5.2.6-eq2" tabindex="-1"></a>
[Equation 5.2.6.2](#theory-5.2.6-eq2)

$$
\frac{K(\alpha)}{K(1)}=\alpha+\alpha(1-\alpha)p+\alpha(1-\alpha)^2p^2+\cdots
=\frac{\alpha}{1-(1-\alpha)p}
=\frac{\alpha(1+\beta)}{1+\alpha\beta}.
$$

<a id="theory-5.2.6-p4"></a>
The same result follows from $1/K(\alpha)=1/K_\text{d}+1/(\alpha K_\text{b})$. Fuks obtains that form by balancing the two flows and explains it by repeated contacts [[2]](#fuks "Fuks (1958 translation) · §49, pp. 337–338, Eqs. 49.23–49.25 · Sticking probability in the flux balance and repeated contacts.").

</details>

<a id="theory-5.2.6-p5"></a>
A bounced pair’s many returns limit what an experiment can tell. A measured rate that agrees with theory to 10% does not show that 1 µm particles stick every time [[2]](#fuks "Fuks (1958 translation) · §49, p. 337 · Agreement of measured and calculated constants does not prove full sticking."). The rate for 10 nm particles responds almost in proportion to $\alpha$. Even there, attraction between the particles raises the rate and can hide poor sticking. For particles below 50 nm, van der Waals attraction may do so by up to a factor of five [[4]](#mafor "Karl et al. (2022) · §2, p. 3981 · Van der Waals enhancement below 50 nm.").

<a id="theory-5.2.7"></a>
## 5.2.7 Aggregate restructuring and sintering

<a id="theory-5.2.7-p1"></a>
Third, merged particles need not be spheres. Soot forms open clusters of small beads, and then two sizes matter. The target width sets how close the centers must come. The mobility diameter, the size of a sphere with the same drag, sets the diffusion. Models take the target as either the mobility diameter or an outer width [[4]](#mafor "Karl et al. (2022) · §2, p. 3981, Eqs. 9–12 · Collision radius and mobility radius of soot clusters in the Fuchs kernel.").

<a id="theory-5.2.7-p2"></a>
A typical soot cluster of 100 nm mobility diameter weighs 0.267 fg (2.67 × 10⁻¹⁹ kg) and holds about 52 beads, each 17.8 nm across [[5]](#sipkens "Sipkens et al. (2023) · Table 2, row for 100 nm · Mass 0.267 fg, 17.8 nm beads, 51.7 beads, radius of gyration 69 nm, solid sphere 65.0 nm."). Melted into one solid sphere of density 1860 kg m⁻³ it would be 65 nm across. How wide is the open cluster? A simple rule used in one model gives 163 nm, while the spread of its mass about the center puts the outer edge near 201 nm. We put each width into the Fuchs kernel.

**Equal pairs of soot particles with the same mass.** Whether the open cluster is slower or faster depends on the target we choose. The times use the starting kernel, which changes as clusters grow.

| Shape of a 0.267 fg soot particle | Target width | Mobility diameter | Kernel (m³ s⁻¹) | $2/(KN_0)$ at 10¹² m⁻³ |
| --- | ---: | ---: | ---: | ---: |
| Open cluster, mobility as target | 100 nm | 100 nm | 1.50 × 10⁻¹⁵ | 22 min |
| Open cluster, simple rule | 163 nm | 100 nm | 2.57 × 10⁻¹⁵ | 13 min |
| Open cluster, outer edge | 201 nm | 100 nm | 3.21 × 10⁻¹⁵ | 10 min |
| Solid sphere | 65 nm | 65 nm | 1.63 × 10⁻¹⁵ | 20 min |

<a id="theory-5.2.7-p3"></a>
An open shape widens the target and adds drag. The two effects pull the kernel in opposite directions, so the cluster coagulates 0.9 to 2.0 times as fast as the sphere for these three targets. Until an experiment settles the target, even the direction is uncertain.

<details class="theory-proof">
<summary>Show a worked check · Widths and kernels of a typical soot cluster</summary>

<a id="theory-5.2.7-p7"></a>
The number of beads in a flame soot cluster grows as its width to the power 1.78, its **fractal dimension** [[5]](#sipkens "Sipkens et al. (2023) · Table 1 · Typical fractal dimension of soot, 1.78."). The rule in the MAFOR model takes the proportionality factor as one [[4]](#mafor "Karl et al. (2022) · §2, p. 3981, Eq. 10 · Outer radius from the number of beads."). The first width below follows. The second starts from the source’s radius of gyration, 69 nm, the root-mean-square distance of the mass from the center. If the mass inside a distance $r$ of the center grows as $r^{1.78}$ out to an edge, the mean of $r^2$ is the edge radius squared times $1.78/3.78$. The solid sphere follows from the mass and density.

<a id="theory-5.2.7-eq1" tabindex="-1"></a>
[Equation 5.2.7.1](#theory-5.2.7-eq1)

$$
\begin{aligned}
\text{simple rule}&=17.8\ \text{nm}\times 51.7^{1/1.78}=163\ \text{nm},\\
\text{outer edge}&=2\times69\ \text{nm}\times\left(\frac{3.78}{1.78}\right)^{1/2}=201\ \text{nm},\\
\text{solid sphere}&=\left(\frac{6\times2.67\times10^{-19}\ \text{kg}}{\pi\times1860\ \text{kg m}^{-3}}\right)^{1/3}=65\ \text{nm}.
\end{aligned}
$$

<a id="theory-5.2.7-p8"></a>
The function `get_brownian_kernel` takes the target size apart from the diffusivity, so each can have its own width. The overshoot in the Fuchs kernel, `over`, uses the mobility diameter.

```python
import numpy as np
import particula as par

mass, temperature = 2.67e-19, 293.15          # kg, K
bead, beads, spread = 17.8e-9, 51.7, 69e-9    # m, count, radius of gyration
rule = bead * beads ** (1 / 1.78)             # outer width, factor of one
edge = 2 * spread * np.sqrt((1.78 + 2) / 1.78)
solid = (6 * mass / (np.pi * 1860)) ** (1 / 3)

def fuchs(target, mobility):                  # equal pair, widths in m
    spreading = par.particles.get_diffusion_coefficient_via_system_state(
        mobility / 2, temperature, 101325)
    speed = par.particles.get_mean_thermal_speed(mass, temperature)
    jump = 8 * spreading / (np.pi * speed)
    over = ((mobility + jump) ** 3 - (mobility**2 + jump**2) ** 1.5) / (
        3 * mobility * jump) - mobility
    pair = par.dynamics.get_brownian_kernel(
        *(np.array([x]) for x in (target / 2, spreading, over, speed)))
    return pair.item()

ball = fuchs(solid, solid)
for name, target, mobility in [
    ("mobility", 100e-9, 100e-9), ("simple rule", rule, 100e-9),
    ("outer edge", edge, 100e-9), ("solid", solid, solid)]:
    kernel = fuchs(target, mobility)
    print(f"{name:11s} {target * 1e9:3.0f} nm  {kernel:.2e} m3/s  "
          f"{kernel / ball:.2f}  {2 / (kernel * 1e12) / 60:.0f} min")
```

```text
mobility    100 nm  1.50e-15 m3/s  0.92  22 min
simple rule 163 nm  2.57e-15 m3/s  1.57  13 min
outer edge  201 nm  3.21e-15 m3/s  1.97  10 min
solid        65 nm  1.63e-15 m3/s  1.00  20 min
```

<a id="theory-5.2.7-p9"></a>
The columns are the target width, the kernel, its ratio to the solid sphere and the halving time. The mass and the bead size come from separate fits, so 52 beads of 17.8 nm weigh 7% more than 0.267 fg. Like the source, we take the imaged size and the mobility diameter as equal.

</details>

<a id="theory-5.2.7-p6"></a>
A cluster can change shape without a collision. Liquid that condenses on soot can pull the beads together, a change called **restructuring**, and the measured mobility diameter can then fall [[5]](#sipkens "Sipkens et al. (2023) · §4.1 · Condensed liquid restructures an aggregate and can lower its mobility diameter."). In **sintering**, heat makes touching beads fuse. If the dry mass stays the same and nothing else condenses, complete fusion ends at the solid sphere in the last row. Neither change alters the particle count at that moment. Both alter how fast the count falls next.

> Collisions lower the count and keep the mass of every material. If identical spheres start out and every pair shares one kernel, halving takes $2/(KN_0)$ and leaves half of the survivors single, because each collision uses two particles and removes only one. Before trusting one kernel, check that the sizes present share it and that dilution and loss to walls are much slower than the halving. Then ask how often a bounced pair returns, whether turbulence or settling matters at that size, and what shape the merged particle takes.

<a id="theory-5.2.7-p5"></a>
Collisions move material between sizes without adding any. Growth from vapor, new particles and losses act at the same time. How do we keep account of all of them on one size axis? [Section 5.3](general-dynamic-equation.md#theory-5.3.2) takes up the general dynamic equation.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781119221166](https://books.google.com/books?vid=ISBN9781119221166). §13.3, pp. 547–555, Eqs. 13.50–13.71 and Tables 13.1–13.3, and §13A.2, pp. 560–561, Eq. 13A.2. Return to [unequal pairs](#theory-5.2.1-p1), [gain and loss](#theory-5.2.2-p1), [the constant-kernel solution](#theory-5.2.2-p8) or [turbulent shear](#theory-5.2.5-p1).

<a id="fuks"></a>
[2] N. A. Fuks (1958), also spelled Fuchs. *The Mechanics of Aerosols*. Translated by E. Lachowicz from the 1955 original, CWL Special Publication 4-U. [DTIC AD0227876](https://archive.org/download/DTIC_AD0227876/DTIC_AD0227876.pdf). §49, pp. 332–344, Eqs. 49.10–49.12 and 49.23–49.25. Return to [pair counting](#theory-5.2.1-p10), [measured aerosols](#theory-5.2.1-p9), [the sticking derivation](#theory-5.2.6-p4) or [what a rate can show](#theory-5.2.6-p5).

<a id="tb"></a>
[3] David Topping and Michael Bane, eds. (2022). *Introduction to Aerosol Modelling*. Wiley. [ISBN 9781119625650](https://books.google.com/books?vid=ISBN9781119625650). §5.2.1, pp. 189–190, Algorithm 5.1. Return to [random waits](#theory-5.2.3-p1).

<a id="mafor"></a>
[4] Matthias Karl and coauthors (2022). *Description and evaluation of the community aerosol dynamics model MAFOR v2.0*. Geoscientific Model Development 15, 3969–4026. [DOI 10.5194/gmd-15-3969-2022](https://doi.org/10.5194/gmd-15-3969-2022). P. 3981, Eqs. 9–12. Return to [attraction](#theory-5.2.6-p5), [two sizes of a cluster](#theory-5.2.7-p1) or [the simple rule](#theory-5.2.7-p7).

<a id="sipkens"></a>
[5] Timothy A. Sipkens, Adam Boies, Joel C. Corbin, Rajan K. Chakrabarty, Jason Olfert and Steven N. Rogak (2023). *Overview of methods to characterize the mass, size, and morphology of soot*. Journal of Aerosol Science 173, 106211. [Accepted manuscript](https://par.nsf.gov/servlets/purl/10485891). Tables 1–2 and §4.1. Return to [the typical cluster](#theory-5.2.7-p2), [the fractal dimension](#theory-5.2.7-p7) or [restructuring](#theory-5.2.7-p6).
