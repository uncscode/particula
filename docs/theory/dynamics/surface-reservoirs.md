---
theorySection: true
theorySymbols:
  F: local-upward-flux@theory-5.4.1-p4
  A: local-surface-area@theory-5.4.1-p4
  V: local-air-volume@theory-5.4.2-p1
  S: local-number-tendency@theory-5.4.2-p2
  N: number-concentration@theory-5.4-p2
  i: bin-index@theory-5.4.1-p2
  m: local-grain-mass@theory-5.4.1-p3
  D: diameter@theory-5.4.1-p3
  ρ: local-grain-density@theory-5.4.1-p3
  π: local-circle-constant@theory-5.4.1-p3
  E: local-emission-factor@theory-5.4.1-p4
  a: local-activity-pace@theory-5.4.1-p4
  x: local-mass-share@theory-5.4.1-p4
  t: local-time@theory-5.4.2-p3
  λ: local-air-change-rate@theory-5.4.2-p3
  k: local-settling-loss-rate@theory-5.4.2-p3
  w: local-settling-speed@theory-5.4.2-p3
  B: local-floor-inventory@theory-5.4-p2
  r: local-return-rate@theory-5.4-p2
  T: local-release-duration@theory-5.4.2-p5
  G: local-concentration-gap@theory-5.4.2-p8
  τ: local-sweeping-time@theory-5.4.2-p8
  f: local-loose-share@theory-5.4.4-p15
  L: local-loose-stock@theory-5.4.4-p11
  q: local-loose-return-share@theory-5.4.4-p11
description: Turn a measured release into a source for each particle size, then follow dust that settles on a floor and comes back after the first source has stopped.
---

# 5.4 Primary particle emissions and surface reservoirs

<a id="theory-5.4"></a>
<a id="theory-5.4-fig1"></a>
![A room with dust along its floor. On the left, coarse grains rise in an arc and drop back to the floor, labeled coarse, 20 micrometres, 97 percent of lifted falls back. On the right, fine grains rise and pass out through an opening in the wall, labeled fine, 1 micrometre, 91 percent of lifted leaves.](../../images/surface-reservoirs/toc.svg)

<a id="theory-5.4-p1"></a>
Someone sweeps a dusty floor for six minutes, and people go on walking about the room. Is the source gone? The sweeping is, but the floor is not. Every footstep lifts a little of the dust that lies there. Take a room with a 2.5 m ceiling, one change of clean, well-mixed air an hour and 0.1 g of dust on each square metre of floor. Let footsteps lift between 2 and 40 of every 100,000 grains on the floor each hour, rates that we chose, like the strength of the sweeping, and did not measure. Then 13 minutes after the sweeping ends, footsteps supply half of the coarse grains (20 µm across) in the air. For the finest grains (1 µm) that takes eight hours. From then on, most of the grains of that size in the air were lifted by footsteps, not left over from the sweeping. If freshly settled dust lifts much more easily than old dust, the two times could shorten to about 5 minutes and 6 hours. Yet lifting hardly clears the floor. Here 97% of the coarse grains lifted settle again, while 91% of the finest leave by the exhaust. So the floor loses its coarse dust far more slowly than it releases it.

## Knowledge graph

<a id="theory-5.4-fig2"></a>
![Concept map. A release, flux times emitting area divided by air volume, feeds the air with one source for each size. Bars show where airborne grains go. At 1 micrometre 91 percent reach the exhaust and 9 percent the floor. At 5 micrometres it is 31 and 69 percent, and at 20 micrometres 3 and 97 percent. The exhaust leads out of the room. The floor holds B grains per square metre, gains what settles and gives back a fraction r per hour. In the long run, once the released dust has settled, it loses what the exhaust takes. Adhesion limits r, which can drop as loose grains go first. The shares hold for one air change an hour under a 2.5 metre ceiling.](../../images/surface-reservoirs/graph.svg)

<a id="theory-5.4-p2"></a>
Follow one grain. It enters the air from a surface. The *flux* counts how many grains of its size leave each square metre each second. Multiply by the area that emits and divide by the air volume, and you have the *source* for that size: how fast its concentration $N$ in the air rises. A grain leaves by one of two doors: the exhaust, which takes it out of the room, or settling, which puts it on the floor. Size and ventilation decide which. With one air change an hour (the exhaust draws one room volume each hour) under a 2.5 m ceiling, most 1 µm grains go out, most 20 µm grains go down, and of the 5 µm grains about a third go out and two thirds go down. On the floor a grain joins an inventory of $B$ grains per square metre, and footsteps lift a fraction $r$ of them each hour, as far as *adhesion*, the grip that holds a grain to the surface, lets go. So keep two accounts, air and floor, for every size. Whatever one loses to the other must appear there. The floor gains while dust settles faster than footsteps lift it, as it does just after the sweeping. Once the first source’s dust is down, the floor’s net loss is close to what the exhaust catches.

<a id="theory-5.4.1"></a>
## 5.4.1 Size spectra and emission factors

<a id="theory-5.4.1-p1"></a>
A release can be reported as one number, such as milligrams per hour. Two releases with the same mass can still behave differently, because size decides how fast a grain settles and where it ends up.

<a id="theory-5.4.1-p2"></a>
So divide the release into size bins, numbered $i$. Each bin needs its own amount. Our sweeping sends up 2,000,000 grains of 1 µm, 200,000 of 5 µm and 2,000 of 20 µm from each square metre every second. These are chosen for the example, not measured.

<a id="theory-5.4.1-p3"></a>
Number and mass tell different stories. The mass $m_i$ of a sphere grows with its density $\rho$ and with the cube of its diameter $D_i$.

<a id="theory-5.4.1-eq1"></a>
[Equation 5.4.1.1](#theory-5.4.1-eq1) · Mass of one grain

$$
m_i=\frac{\pi}{6}\,\rho D_i^3 .
$$

<a id="theory-5.4.1-p5"></a>
At 2000 kg m⁻³, one 20 µm grain weighs as much as 8000 grains of 1 µm. The 1 µm grains are 91% of our release by count and 5% by mass. The 20 µm grains are 0.1% by count and 37% by mass. So state whether a source counts grains or mass, and the size range it covers.

<a id="theory-5.4.1-p4"></a>
An **emission factor** $E$ is an amount released per unit of activity, such as grams per kilogram burned or per metre swept. It becomes a rate only when you multiply it by the pace of the activity, $a$. To reach grains of one size, take that bin’s share of the mass, $x_i$, and divide by the mass of a grain and by the emitting area $A_\text{e}$. The result is the flux $F_i$, the grains that leave each square metre each second. For a fire, [the activity is the mass of dry fuel consumed](fire-emissions.md#theory-13.1.1-p2).

<a id="theory-5.4.1-eq2"></a>
[Equation 5.4.1.2](#theory-5.4.1-eq2) · From an emission factor to a flux of grains

$$
F_i=\frac{E\,a\,x_i}{m_i\,A_\text{e}} .
$$

<a id="theory-5.4.1-p7"></a>
Our sweeping releases 1.8 mg per metre at 30 metres a minute, which is 0.9 mg s⁻¹. The 1 µm bin holds 4.65% of that mass, a grain of it weighs 1.05 × 10⁻⁹ mg, and we sweep 20 m². The flux is $0.9\times0.0465/(1.05\times10^{-9}\times20)$, or 2,000,000 grains m⁻² s⁻¹, as above.

<a id="theory-5.4.1-p6"></a>
Vapor needs a separate account, because a gas carries no size and does not settle. [Section 1.2](../thermodynamics/residence-times.md#theory-1.2.3) follows such a tracer into and out of a sofa. Do not add its mass to a particle bin until it has condensed.

<a id="theory-5.4.2"></a>
## 5.4.2 Surface flux, dilution and volume sources

<a id="theory-5.4.2-p1"></a>
A flux $F_i$ counts grains leaving each square metre each second. The air asks a different question: how fast does the concentration $N_i$ rise? Multiply by the area that emits, $A_\text{e}$, to get grains per second for the whole patch. Then divide by the volume $V$ of well-mixed air that receives them. Outdoors, ask how much air shares the emissions as the [mixed layer deepens](boundary-layer.md#theory-7.2.3).

<a id="theory-5.4.2-eq1"></a>
[Equation 5.4.2.1](#theory-5.4.2-eq1) · From surface flux to a source in air

$$
S_i=\frac{F_iA_\text{e}}{V} .
$$

<a id="theory-5.4.2-p2"></a>
$S_i$ is in grains m⁻³ s⁻¹. It is the source term of the balance in [Section 5.3](general-dynamic-equation.md#theory-5.3.2), summed over one bin. We leave out growth and collisions, so each size keeps its own account. Our room holds 50 m³ of air over 20 m² of floor, all of it swept, so 2,000,000 grains m⁻² s⁻¹ becomes 800,000 grains m⁻³ s⁻¹. Some sources need no area. A candle or a smoke outlet gives grains per second directly, so divide that by $V$ alone.

<a id="theory-5.4.2-p4"></a>
**Use the area that emits.** Suppose someone sweeps a strip of 20 m² in a hall with 100 m² of floor, and the flux was measured over the strip. Multiply it by 20 m². If the report has already spread the release over the hall, its flux is five times smaller, and the matching area is 100 m². Mixing the two is a common error: a hall-average flux times the strip area counts the 20% twice and gives a source five times too small. A strip flux times the hall area makes it five times too large. The same trap appears at sea, where a flux can refer to [whitecaps](../marine/wave-breaking.md#theory-11.1.2) or to the whole surface.

```python
import numpy as np

volume, floor, swept = 50.0, 20.0, 20.0       # m³ of air, m², m²
diameter = np.array([1e-6, 5e-6, 20e-6])      # m, one size per bin
density = np.full(3, 2000.0)                  # kg/m³, mineral grains
grain_mass = density * np.pi / 6 * diameter**3               # kg
flux = np.array([2e6, 2e5, 2e3])              # grains/m²/s while sweeping

source = flux * swept / volume                # Equation 5.4.2.1, grains/m³/s
for size, number in zip(diameter, source):
    print(f"{size * 1e6:3.0f} um {number:9.0f} grains per m3 per s")
share = source * grain_mass / (source @ grain_mass)
print("share of mass:", " ".join(f"{part:.0%}" for part in share))
print("share of count:", " ".join(f"{part:.1%}" for part in source / source.sum()))
```

```text
  1 um    800000 grains per m3 per s
  5 um     80000 grains per m3 per s
 20 um       800 grains per m3 per s
share of mass: 5% 58% 37%
share of count: 90.8% 9.1% 0.1%
```

<a id="theory-5.4.2-p3"></a>
Two losses act while the source runs. The exhaust draws air out at a rate $\lambda$, its flow divided by the room volume, here 1 h⁻¹, and clean air replaces it. Grains also settle, at speed $w_i$: 0.069, 1.5 and 24 mm s⁻¹ for our three sizes, calculated for [spheres falling through still air](../properties/drag-inertia-settling.md). In this range the speed grows with the density of the grain and roughly as the diameter squared. A 10 µm grain falls at about 6 mm s⁻¹ here, and at 4.5 mm s⁻¹ if its density is 1500 kg m⁻³.

<a id="theory-5.4.2-p9"></a>
In a short time $dt$, well-stirred air loses the grains in a layer of height $w_i\,dt$ above the floor. Dust lands on the whole floor, swept or not, and a little lands on furniture and walls, which we leave out. So the loss rate uses the full floor area $A$: $k_i=w_iA/V$. For 5 µm grains, 1.53 mm s⁻¹ times 3.6 is 5.5 m h⁻¹, and times $A/V=0.4$ m⁻¹ that gives 2.2 h⁻¹. The three sizes give 0.10, 2.2 and 34 h⁻¹.

<a id="theory-5.4.2-eq2"></a>
[Equation 5.4.2.2](#theory-5.4.2-eq2) · Air with a steady source and two losses

$$
\frac{dN_i}{dt}=S_i-(\lambda+k_i)N_i .
$$

<a id="theory-5.4.2-p5"></a>
Start from clean air and sweep for a time $T$. The concentration rises toward $S_i/(\lambda+k_i)$, then fades once the source stops. We restart the clock at that moment, so $t$ counts from the end of the sweeping. The fade follows the same law as [Equation 1.2.3.1](../thermodynamics/residence-times.md#theory-1.2.3-eq1).

<a id="theory-5.4.2-eq3"></a>
[Equation 5.4.2.3](#theory-5.4.2-eq3) · Peak when the source stops, and the fade at time $t$ afterwards

$$
N_{i,\text{peak}}=\frac{S_i}{\lambda+k_i}\left(1-e^{-(\lambda+k_i)T}\right),
\qquad
N_i(t)=N_{i,\text{peak}}\,e^{-(\lambda+k_i)t} .
$$

<a id="theory-5.4.2-p6"></a>
Match the time units first. $S_i$ is per second and the losses are per hour, so multiply $S_i$ by 3600. For 1 µm grains, 2.88 × 10⁹ m⁻³ h⁻¹ over 1.10 h⁻¹ would reach 2.6 × 10⁹ m⁻³ if the sweeping went on for hours. Six minutes, $T=0.1$ h, gets to about a tenth of that, 2.7 × 10⁸ m⁻³.

<details class="theory-proof">
<summary>Show full derivation · From a steady source to the peak</summary>

<a id="theory-5.4.2-p8" tabindex="-1"></a>
In this derivation only, $\tau$ counts from the start of the sweeping. While the source runs, let $G_i=S_i/(\lambda+k_i)-N_i$ be the gap below the level that would balance it. Equation 5.4.2.2 then says that the gap closes at the rate $\lambda+k_i$, so it shrinks by an exponential from its first value, $S_i/(\lambda+k_i)$ in clean air.

<a id="theory-5.4.2-eq4" tabindex="-1"></a>
[Equation 5.4.2.4](#theory-5.4.2-eq4)

$$
\frac{dG_i}{d\tau}=-(\lambda+k_i)G_i,
\qquad
N_i(T)=\frac{S_i}{\lambda+k_i}-G_i(0)\,e^{-(\lambda+k_i)T} .
$$

This is the peak, at $\tau=T$. Afterwards $S_i=0$ and the concentration itself decays at the same rate. If the room starts with dust in it, begin with the smaller gap $G_i(0)=S_i/(\lambda+k_i)-N_i(0)$.

</details>

<a id="theory-5.4.2-p7"></a>
At every moment settling takes $k_iN_i$ and the exhaust takes $\lambda N_i$. However $N_i$ changes, grains leave the air in that same ratio, so the share of each stay in the air that finishes on the floor is $k_i/(\lambda+k_i)$: 9% at 1 µm, 69% at 5 µm and 97% at 20 µm. If those grains are lifted again, the same shares apply to the next stay. In the hall with the swept strip, the source uses 20 m² and the settling loss uses 100 m². A taller room with the same floor and the same $\lambda$ has a smaller $k_i$, so more of its dust leaves by the exhaust.

<a id="theory-5.4.3"></a>
## 5.4.3 Resuspension and the surface inventory

<a id="theory-5.4.3-p1"></a>
The floor now needs its own account. Let $B_i$, the floor’s stock, be the grains of size $i$ on each square metre, averaged over the whole floor. Let people walk over all of it, and let their footsteps lift a fraction $r_i$ of them per unit time and mix them into the room air. Lifting settled material back into the air is **resuspension**.

<a id="theory-5.4.3-eq1"></a>
[Equation 5.4.3.1](#theory-5.4.3-eq1) · Air and floor, coupled by settling and return

$$
\begin{aligned}
\frac{dN_i}{dt}&=S_i+\frac{r_iB_iA}{V}-(\lambda+k_i)N_i,\\
\frac{dB_i}{dt}&=w_iN_i-r_iB_i .
\end{aligned}
$$

<a id="theory-5.4.3-p2"></a>
Use one time unit throughout, here the hour: multiply $S_i$ by 3600 and give $w_i$ in m h⁻¹. Then check the books. Multiply the first line by $V$ and the second by $A$, then add them. Settling and return cancel, because each only moves grains between accounts. (For settling, $k_iV=w_iA$.) What is left is the source $S_iV$ minus the exhaust $\lambda VN_i$. If the **primary** release, the one that started it all, itself comes from this floor, as in sweeping, subtract $S_iV/A$ from the second line while it runs. The source then cancels too, and the room as a whole loses only what the exhaust takes. The two accounts have the same form as the air and the sofa in [Equation 1.2.2.1](../thermodynamics/residence-times.md#theory-1.2.2-eq1), now with one pair for each size. Here $VN_i$ and $AB_i$ play the parts of the air and sofa masses, $k_i$ of uptake, $r_i$ of return and $S_iV$ of the source.

### The air after the source stops

<a id="theory-5.4.3-p3"></a>
Suppose that once the swept dust has settled, the floor holds 0.1 g of dust per square metre: 5% of its mass at 1 µm, 25% at 5 µm and 70% at 20 µm. Most of it the broom never lifted. Only 0.012 g is swept dust that came back. Let footsteps lift 2 × 10⁻⁵, 8 × 10⁻⁵ and 4 × 10⁻⁴ of each per hour. We chose these rates to show the effect and have not compared them with measured ones. Every floor-fed level below is in proportion to them: ten times the rate gives ten times the level. Real rates depend on the floor, the grains and the walking, and [below](#theory-5.4.3-p13) we say how to measure them. We assume two more things about them. They stay constant, as if people walked about at a steady pace, and dust that has just settled lifts no more easily than old dust. [Section 5.4.4](#theory-5.4.4-p4) drops both.

<a id="theory-5.4.3-p4"></a>
The floor changes slowly and the air quickly, because $r_i$ is far smaller than $\lambda+k_i$. With no other source, the air reaches the level where return balances loss after a few times $1/(\lambda+k_i)$, which is a grain’s [residence time in the air](../thermodynamics/residence-times.md#theory-1.2.3). In Section 1.2 the sofa gave its tracer back as fast as the exhaust took it, so air and sofa drained together. This floor returns dust 2,500 to 50,000 times more slowly than that sofa, depending on the size, so the level is nearly flat.

<a id="theory-5.4.3-eq2"></a>
[Equation 5.4.3.2](#theory-5.4.3-eq2) · Air fed only by the floor

$$
N_{i,\text{fed}}\approx\frac{r_iB_i}{\lambda+k_i}\,\frac{A}{V} .
$$

<a id="theory-5.4.3-p16"></a>
Work it once for 5 µm. The floor holds 0.025 g m⁻² of them at 1.3 × 10⁻¹⁰ g each, which is 1.9 × 10⁸ grains m⁻². Multiply by 8 × 10⁻⁵ h⁻¹ and by $A/V=0.4$ m⁻¹, then divide by 3.2 h⁻¹. The floor maintains 1900 grains m⁻³.

<a id="theory-5.4.3-p11"></a>
Now let people walk before, during and after the sweeping, and hold $B_i$ fixed. A day of footsteps lifts less than 1% of it, and during and after the sweep the exhaust removes at most 14% of any size. (While the swept dust is still in the air the floor holds less, but the burst then hides the return altogether.)

<a id="theory-5.4.3-p21"></a>
With $B_i$ fixed, the return is a constant source that keeps the air at the level of Equation 5.4.3.2. The sweeping adds a burst that rises and fades by Equation 5.4.2.3, as if the floor gave nothing back. So the two parts add. Call the moment when the burst has faded to the floor-fed level the **crossover**. The two then contribute equally. Here $N_{i,\text{peak}}$ is the burst’s own peak, above that level.

<a id="theory-5.4.3-eq3"></a>
[Equation 5.4.3.3](#theory-5.4.3-eq3) · Fading burst over a floor-fed level, and the crossover time after the source stops

$$
N_i(t)\approx N_{i,\text{fed}}+N_{i,\text{peak}}\,e^{-(\lambda+k_i)t},
\qquad
t_i^{\times}=\frac{\ln\left(N_{i,\text{peak}}/N_{i,\text{fed}}\right)}{\lambda+k_i} .
$$

```python
import particula as par

air_change = 1.0                              # 1/h, exhaust flow over volume
fall = 3600 * par.particles.get_particle_settling_velocity_via_system_state(
    diameter / 2, density, 298.15, 101325)    # takes a radius, gives m/s; ×3600 is m/h
settling = fall * floor / volume              # 1/h, air to floor
total = air_change + settling                 # 1/h, every way out of the air
duration = 0.1                                # h, six minutes of sweeping
# 3600 turns the source from per second to per hour, to match the losses
peak = 3600 * source / total * (1 - np.exp(-total * duration))

dust = 1e-4 * np.array([0.05, 0.25, 0.70])    # kg/m² once the swept dust settles
stock = dust / grain_mass                     # grains/m², held fixed here
lift_rate = np.array([2e-5, 8e-5, 4e-4])      # 1/h, chosen for this example
fed = lift_rate * stock * floor / volume / total      # Equation 5.4.3.2
crossover = np.log(peak / fed) / total        # Equation 5.4.3.3, h after sweeping
for row in zip(diameter * 1e6, settling / total, peak, fed, crossover):
    print("{:3.0f} um  to floor {:4.0%}  peak {:.1e}  fed {:.1e} per m3"
          "  crossover {:.2f} h".format(*row))
```

```text
  1 um  to floor   9%  peak 2.7e+08  fed 3.5e+04 per m3  crossover 8.16 h
  5 um  to floor  69%  peak 2.5e+07  fed 1.9e+03 per m3  crossover 2.95 h
 20 um  to floor  97%  peak 7.9e+04  fed 3.8e+01 per m3  crossover 0.22 h
```

<a id="theory-5.4.3-p5"></a>
Just after sweeping, the air holds thousands of times more dust than footsteps can maintain ([Figure 5.4.3.1](#theory-5.4.3-fig1)). For 5 µm grains the ratio is 13,000, its logarithm is 9.5, and dividing by 3.2 h⁻¹ gives a crossover at 3 hours. The return rate moves that time only through a logarithm. A tenth of the rate gives a tenth of the level, 190 m⁻³, but delays the crossover by $\ln(10)/3.2$, or 0.7 hours. If the floor-fed level is above the burst’s own peak, there is no crossover and the floor leads from the beginning. With people still walking about, a sampler opened the next morning measures dust coming off the floor, some of it raised by the broom the day before.

<a id="theory-5.4.3-fig1"></a>
![Grains per cubic metre against hours after sweeping ends, on a logarithmic axis. All three sizes peak as the sweeping stops. The 20 micrometre curve drops to its floor-fed level within half an hour, the 5 micrometre curve in about four hours and the 1 micrometre curve in about ten. Thin horizontal lines mark the floor-fed levels. Circles mark the crossovers, where the dotted burst meets the thin line, at 13 minutes, 3.0 hours and 8.2 hours. Dotted curves without footsteps keep falling in straight lines.](../../images/surface-reservoirs/air.svg)

[**Figure 5.4.3.1.**](#theory-5.4.3-fig1) The burst fades and the floor takes over. Thick curves show the total, dotted lines the burst alone and thin lines the level that footsteps maintain. Open circles mark the crossovers, where the dotted and thin lines meet. People were already walking before the sweeping. We chose the rates $r_i$ and hold them constant, with the floor at its stock after the swept dust has settled. If the loose grains run out, the flat levels sink. If fresh dust lifts more easily, they start higher and the crossovers come sooner ([Section 5.4.4](#theory-5.4.4-p13)).

<a id="theory-5.4.3-p10"></a>
The coarse numbers are the least certain. A 20 µm grain falls the 2.5 m height of the room in under two minutes, and from ankle height it lands in seconds. Many would come down before they mixed into the room. Those grains never enter the air account, so $r_i$ must count only the ones that do mix.

### Is it really the floor?

<a id="theory-5.4.3-p14"></a>
Two rivals could hold a steady level as well. Our supply air is clean, but 38,000 grains of 1 µm in each cubic metre of incoming air would match the floor’s share. To tell them apart, sample again when nobody is walking: the floor’s share fades and the supply’s stays. People are the other rival. They shed particles from skin and clothing, and that stops with the walking too. A freshly cleaned floor separates the two.

<a id="theory-5.4.3-p13"></a>
Equation 5.4.3.2 also runs backwards, as a way to measure $r_i$ with a counter that sorts grains by size. The result belongs to the floor as it is that day. After a sweep it includes the fresh dust, which [may lift far more easily](#theory-5.4.4-p13). For an undisturbed floor, take steps 2 to 4 before anyone sweeps, and read the fade of step 1 after them.

1. While the burst is still far above its final level, read $\lambda+k_i$ from how fast it fades. It is the downward slope of $\ln N_i$ against time, and it includes the walls and furniture that we left out.
2. With people walking, wait for the steady level. In our room the burst has faded to 5% of that level or less 20 minutes after the sweeping for 20 µm, 4 hours for 5 µm and 11 hours for 1 µm. Count about 100 grains, for a counting error near 10%. That takes 0.05 m³ of air for 5 µm but 2.6 m³ for 20 µm. Draw at most a tenth of what the exhaust does, or the sampler itself changes $\lambda$. Here that is 80 litres a minute, so the 20 µm count takes about half an hour. Then count again. Two counts of 100 agree if they differ by less than about 30.
3. Keep the same people walking and take the level again some hours later. It shows whether $r_i$ is [falling](#theory-5.4.4-p14). Do this before any cleaning.
4. Wipe a measured patch and count its grains to get $B_i$.
5. Clean the whole floor with wet cloths, not a broom. Let the dust that this raised settle, then wipe again. Now let the same people walk and take a last level. It holds the supply air and what the people shed. Subtract it from the earlier levels to get $N_{i,\text{fed}}$. If a wiped patch still finds dust, use the drop in $B_i$ in place of $B_i$ below. That assumes that the grains left behind lift as easily as the old ones did.

<a id="theory-5.4.3-p22"></a>
Why not a broom? Dust that it raises comes back down fresh, and fresh dust [may lift far more easily](#theory-5.4.4-p13). Suppose that you measure an undisturbed floor, only 0.1% loose, and that cleaning raises 1% as much 5 µm dust as our sweeping did. If what settles again lies loose, it feeds the air 2.6 times as much as the old floor did. The last level then comes out above the earlier ones, and the subtraction gives a negative $r_i$. With less than about a third of a percent, $r_i$ comes out positive but still too small.

<a id="theory-5.4.3-p19"></a>
Then $r_i=N_{i,\text{fed}}(\lambda+k_i)V/(AB_i)$. For our 5 µm grains, that is $1900\times3.2\times2.5/(1.9\times10^8)$, or 8 × 10⁻⁵ h⁻¹.

### Three spectra from one floor

<a id="theory-5.4.3-p6"></a>
Coarse grains are 70% of the mass on the floor, 93% of what footsteps lift and 52% of what the air holds ([Figure 5.4.3.2](#theory-5.4.3-fig2)). The 5 µm grains swing the other way, from 25% to 6.6% and up again to 41%. Lifting favours the coarse grains, because each is lifted five times as often. The air then loses them 11 times as fast. So the air is a poor picture of the release: each size stays up for a different time.

```python
lifted = lift_rate * dust                     # kg/m²/h leaving the floor
airborne = fed * grain_mass                   # kg/m³ held in the air
print("share of mass lifted:  ", " ".join(f"{x:.1%}" for x in lifted / lifted.sum()))
print("share of mass airborne:", " ".join(f"{x:.0%}" for x in airborne / airborne.sum()))
print(f"airborne in total: {airborne.sum() * 1e9:.2f} ug per m3")
```

```text
share of mass lifted:   0.3% 6.6% 93.0%
share of mass airborne: 6% 41% 52%
airborne in total: 0.60 ug per m3
```

<a id="theory-5.4.3-fig2"></a>
![Share of dust mass in three sizes. Coarse 20 micrometre grains are 70 percent of the floor dust, 93 percent of the lifted dust and 52 percent of the airborne dust. The 5 micrometre grains are 25, 6.6 and 41 percent. The 1 micrometre grains are 5, 0.3 and 6 percent.](../../images/surface-reservoirs/shares.svg)

[**Figure 5.4.3.2.**](#theory-5.4.3-fig2) The same dust has three spectra: on the floor, as it is lifted, and in the air.

### How fast the floor clears

<a id="theory-5.4.3-p7"></a>
With no primary source and no cleaning, dust leaves this room only through the exhaust, which catches a share $\lambda/(\lambda+k_i)$ of what is lifted. The rest settles again.

<a id="theory-5.4.3-eq4"></a>
[Equation 5.4.3.4](#theory-5.4.3-eq4) · How fast the floor clears: lifting rate times the share that reaches the exhaust

$$
\frac{dB_i}{dt}\approx-\frac{r_i\lambda}{\lambda+k_i}\,B_i .
$$

<a id="theory-5.4.3-p15"></a>
**A size clears at its lifting rate times the share that reaches the exhaust.** With our starting rates the middle size clears fastest. The floor loses its 5 µm grains at 2.5 × 10⁻⁵ h⁻¹, because they are lifted four times as often as the finest and a third of them reach the exhaust. The 20 µm grains are lifted 20 times as often as the 1 µm grains, yet clear more slowly, at 1.1 × 10⁻⁵ against 1.8 × 10⁻⁵ h⁻¹. Nearly every coarse grain that rises falls back. That share does not depend on the rates we chose, but the order does: lifted at 9 × 10⁻⁴ h⁻¹ or more, the 20 µm grains would clear fastest. All these are fractions of each stock. At such rates the floor would take years to clear, and no $r_i$ stays constant for that long ([Section 5.4.4](#theory-5.4.4-p10)).

<details class="theory-proof">
<summary>Show full derivation · From two accounts to the slow clearing rate</summary>

<a id="theory-5.4.3-p8" tabindex="-1"></a>
With no primary source, put Equation 5.4.3.2 into the floor account. Settling returns $w_iN_{i,\text{fed}}=r_iB_ik_i/(\lambda+k_i)$, because $w_iA/V=k_i$. Subtract the amount lifted.

<a id="theory-5.4.3-eq5" tabindex="-1"></a>
[Equation 5.4.3.5](#theory-5.4.3-eq5)

$$
\frac{dB_i}{dt}\approx-r_iB_i\left(1-\frac{k_i}{\lambda+k_i}\right)=-\frac{r_i\lambda}{\lambda+k_i}B_i .
$$

This holds while $r_i$ is constant and much smaller than $\lambda+k_i$, so that the air follows the floor. To test the second condition, follow both accounts for 1000 hours without the shortcut. The rates marked *lost* come from that solution, and those marked *rule* from the equation.

```python
from scipy.linalg import expm

for size, back, out, down in zip(diameter, lift_rate, total, settling):
    # Equation 5.4.3.1 for whole-room counts V*N and A*B, over 1000 h
    rates = np.array([[-out, back], [down, -back]])
    air, ground = expm(rates * 1000) @ [0, 1]
    exact = -np.log(air + ground) / 1000
    print(f"{size * 1e6:3.0f} um  lifted {back:.1e}  lost {exact:.2e}"
          f"  rule {back * air_change / out:.2e} per h")
```

```text
  1 um  lifted 2.0e-05  lost 1.82e-05  rule 1.82e-05 per h
  5 um  lifted 8.0e-05  lost 2.49e-05  rule 2.49e-05 per h
 20 um  lifted 4.0e-04  lost 1.13e-05  rule 1.13e-05 per h
```

</details>

### Other rooms

<a id="theory-5.4.3-p12"></a>
More ventilation helps the coarse grains most. At 5 air changes an hour the exhaust catches 13% of those lifted. They then clear 2.6 times as fast as the 1 µm grains and almost level with the 5 µm ones, which still lead.

<a id="theory-5.4.3-p18"></a>
If people keep to one path, use the walked area and the stock on it in Equation 5.4.3.2. Settling still uses the whole floor. For a path over a quarter of our floor, the 5 µm level drops from 1900 to about 480 m⁻³, if each square metre of the path is walked as often as before. If the same people take all their steps there, $r_i$ on the path rises, up to four times if it follows the footfalls. The level then stays near 1900 and the path empties faster. Many of the coarse grains lifted there land beside the path, so with our rates they leave the path fastest. They have not left the room. The exhaust still takes only 3% of each lift.

<details class="theory-proof">
<summary>Show full derivation · When people keep to one path</summary>

<a id="theory-5.4.3-p20" tabindex="-1"></a>
Call the walked area $A_\text{w}$, and let $B_i$ now be the stock on it. Of the grains lifted, only the share $(A_\text{w}/A)\,k_i/(\lambda+k_i)$ lands back on the path, so the stock on it falls faster than Equation 5.4.3.4 says.

<a id="theory-5.4.3-eq6" tabindex="-1"></a>
[Equation 5.4.3.6](#theory-5.4.3-eq6)

$$
\frac{dB_i}{dt}\approx-r_i\left(1-\frac{A_\text{w}}{A}\,\frac{k_i}{\lambda+k_i}\right)B_i .
$$

With $r_i$ unchanged, on a path over a quarter of our floor 20 µm grains leave the path at 3.0 × 10⁻⁴ h⁻¹, against 1.1 × 10⁻⁵ when people walk everywhere, and 5 µm grains at 6.6 × 10⁻⁵. The coarse grains lead on any path that covers less than 96% of the floor. In [Equation 5.4.4.1](#theory-5.4.4-eq1), the bracket here takes the place of $\lambda/(\lambda+k_i)$.

</details>

### A return traced with dye

<a id="theory-5.4.3-p9"></a>
A surface has been watched giving its dust back. In an industrial spray dryer, powder collects on the walls. Researchers dyed that deposit and then sprayed undyed slurry, so any dye in the product had to come from the wall. There, flying particles knocked the sticky clusters loose [[1]](#francia "Francia et al. (2015) · p. 1812 · Detachment triggered by impacts of airborne particles; nothing left when the tower was empty."), so the percentages do not carry over to a room. In the first sample, wall material was at least 20 ± 1% of the production rate. As undyed powder renewed the wall over the next 100 seconds or so, the dyed share fell to 12 ± 1% [[1]](#francia "Francia et al. (2015) · p. 1811 and Fig. 8; Table 2, p. 1815 · Dyed, wall-borne share of the product: 20 ± 1% in the first sample, called an underestimate, falling to 12 ± 1% during the fill-up period of 100 s."). Meanwhile the weight of a wall plate stayed level while its color changed [[1]](#francia "Francia et al. (2015) · p. 1810 and Figs. 6–7, p. 1811 · Constant weight of the plate and deposit during a color change."). A steady weight did not mean that nothing moved: deposition and return were both running, and they matched.

<a id="theory-5.4.4"></a>
## 5.4.4 Adhesion, rebound and intermittent detachment

<a id="theory-5.4.4-p1"></a>
One number $r_i$ hides the hardest part. **Adhesion** holds a grain to the surface through molecular attraction, a film of water and sometimes electric charge [[2]](#survey "Fuks (1968 translation) · Ch. 8, p. 164 · Capillary share of adhesion from the adsorbed water film.") [[3]](#fuks "Fuks (1958 translation) · §57, p. 413 · Humidity and electric charge change how grains stick."). For real, rough grains no simple size law is reliable. But from a large grain to a small one, weight drops faster than adhesion does. Small grains are therefore held tightly for their weight [[3]](#fuks "Fuks (1958 translation) · §57, pp. 402 and 412 · The force falls more slowly than the cube of radius, and adherence improves as particles get smaller.").

<a id="theory-5.4.4-p2"></a>
In one tube experiment, air carried corundum grains off iron most easily when they were about 100 µm across. Smaller and larger grains both needed faster air [[3]](#fuks "Fuks (1958 translation) · Table 36, p. 400 · Mean air speed that carries corundum grains from iron and glass walls, given by radius."). Adhesion holds the small ones and weight the large ones. All the dust in our room is on the small side, where adhesion decides, which is why we gave the larger grains the larger $r_i$. Whatever their size, grains usually slide or roll before they leave, which breaks some of the contacts [[3]](#fuks "Fuks (1958 translation) · §57, pp. 399 and 411–412 · Sliding or rolling comes before detachment."). They also do not leave together. Even grains of one size come off over a range of speeds, and removing the last takes several times the speed that moves the first [[2]](#survey "Fuks (1968 translation) · Ch. 8, p. 163 · Share of dust blown off against flow speed, even for grains of one size.").

<a id="theory-5.4.4-p5"></a>
Can a landing grain **rebound**? Not usefully in this room: at 24 mm s⁻¹ even a perfect bounce would lift a 20 µm grain less than 0.03 mm. Where grains strike fast, as in wind or at the bend of a duct, multiply the deposition term by the share that sticks, in both accounts.

<a id="theory-5.4.4-p8"></a>
Detachment is also **intermittent**. A footfall pushes hard for a moment and then not at all, so grains leave in spikes. Our $r_i$ averages over many of them.

### Does the return rate stay constant?

<a id="theory-5.4.4-p4"></a>
Probably not, so measure $r_i$ again after a few hours of walking. Suppose that only 0.1% of the 20 µm grains on an undisturbed floor lie loose. If those few supply the whole return, each is lifted not 4 × 10⁻⁴ but 0.4 times an hour. If every grain then sticks where it lands, ten hours of walking leave only $e^{-4}$, or 2%, of the loose grains, and the return falls by 98%. If grains land loose instead, nearly all of them come back to be lifted again. The exhaust takes only 3% of each lift, the exponent shrinks from 4 to 0.11, and the return falls by just 11%.

<a id="theory-5.4.4-p15"></a>
For any size, restart the clock: $t$ now counts hours of walking from the first steady level you measure, with no more sweeping. Let $f_i$ be the share of the stock that is loose then, fresh dust included, and let $r_i(t)$ be the return divided by the whole stock $B_i$, which hardly changes. We treat all loose grains as equally easy to lift, and the rest as stuck. Each loose grain is then lifted at the rate $r_i(0)/f_i$.

<a id="theory-5.4.4-eq1"></a>
[Equation 5.4.4.1](#theory-5.4.4-eq1) · Return rate after a time $t$ of walking, from its first value $r_i(0)$

$$
\frac{r_i(t)}{r_i(0)}\approx
\begin{cases}
e^{-r_i(0)\,t/f_i} & \text{landed grains stick,}\\
e^{-[r_i(0)\,t/f_i]\,\lambda/(\lambda+k_i)} & \text{landed grains stay loose.}
\end{cases}
$$

<a id="theory-5.4.4-p18"></a>
This holds while no fresh dust arrives and $r_i(0)/f_i$ stays much smaller than $\lambda+k_i$. It also assumes that every lifted grain mixes into the air. Coarse grains that hop and stick at once use up loose dust that $r_i$ does not count, so their return falls faster than this.

<details class="theory-proof">
<summary>Show full derivation · From a loose stock to a falling return rate</summary>

<a id="theory-5.4.4-p11" tabindex="-1"></a>
Let $L_i$ be the loose grains per square metre, at first $f_iB_i$. They supply the whole return, $r_i(0)B_i$, so each one is lifted at the rate $r_i(0)/f_i$. A share $q_i$ of the lifted grains comes back loose: none if they stick, and $k_i/(\lambda+k_i)$ if they stay loose.

<a id="theory-5.4.4-eq2" tabindex="-1"></a>
[Equation 5.4.4.2](#theory-5.4.4-eq2)

$$
\frac{dL_i}{dt}\approx-\frac{r_i(0)}{f_i}\,(1-q_i)\,L_i .
$$

The return is proportional to $L_i$, so it falls by the same exponential. Three things are assumed: the total $B_i$ barely changes, no fresh dust arrives, and $r_i(0)/f_i$ is much smaller than $\lambda+k_i$, so that the air keeps up.

</details>

<a id="theory-5.4.4-p12"></a>
**Table 5.4.4.1.** Fall in the return rate after ten hours of walking, on an undisturbed floor, if 0.1% of the grains of every size are loose at the start.

| Size | Fall if landed grains stick | Fall if landed grains stay loose |
| --- | ---: | ---: |
| 1 µm | 18% | 17% |
| 5 µm | 55% | 22% |
| 20 µm | 98% | 11% |

<a id="theory-5.4.4-p10"></a>
**Trust a constant $r_i$ for only about a tenth of the time $f_i/r_i(0)$.** If landed grains stick, the return falls by about 10% in that tenth, and by 63% in the whole time. For 1 µm here the whole time is 50 hours, so trust the rate for 5 hours. For 20 µm it is 2.5 hours, so trust the rate for 15 minutes. If landed grains stay loose, the coarse return lasts longest instead.

<a id="theory-5.4.4-p21"></a>
The order of clearing changes too. If landed grains stick, the 5 µm grains lead for only about 5 hours, and then the 1 µm grains clear faster. In this model footsteps can remove at most the loose stock $f_iB_i$, not the whole of $B_i$, so clearing slows as the return falls.

### Test the return for a decline

<a id="theory-5.4.4-p14"></a>
Use the two levels that you took with people walking, a time $t$ apart. Subtract the last level, taken after cleaning, from both. If the walking, the ventilation and the background stayed the same, the ratio of the later to the earlier is $r_i(t)/r_i(0)$. If the background is negligible, two counts of 100 grains leave that ratio uncertain by about 14%, so a fall of less than about 30% needs more counts or a longer wait. A background that you have to subtract makes the ratio less certain still.

<a id="theory-5.4.4-p19"></a>
For our 5 µm grains, 1900 and then 860 m⁻³ ten hours later would mean a return that fades by a factor $e$ every $10/\ln(1900/860)$, or 13 hours. The first $r_i$ then serves for an hour or so, not for days.

<details class="theory-proof">
<summary>Show full derivation · From two readings to the loose share</summary>

<a id="theory-5.4.4-p16" tabindex="-1"></a>
Solve Equation 5.4.4.1 for $f_i$.

<a id="theory-5.4.4-eq3" tabindex="-1"></a>
[Equation 5.4.4.3](#theory-5.4.4-eq3)

$$
f_i\approx\frac{r_i(0)\,t}{\ln\left[r_i(0)/r_i(t)\right]}\times
\begin{cases}
1 & \text{landed grains stick,}\\
\lambda/(\lambda+k_i) & \text{landed grains stay loose.}
\end{cases}
$$

The 5 µm readings give 0.1% or 0.03%, and one pair cannot say which. To decide, repeat the test from the same start with more ventilation, which speeds up the fall only if grains land loose. A third reading checks the model itself. After ten more hours the return should fall by the same factor again. If it clearly falls by less, something was not constant. First check that people walked as much and that the losses did not change. If they held steady, unequal grip is a likely cause: some loose grains hold on harder than others, and no single $f_i$ describes them.

</details>

### Fresh dust brings the crossover forward

<a id="theory-5.4.4-p13"></a>
Fresh dust works the other way, and it is the largest doubt about the times in Figure 5.4.3.1. Suppose that all the swept dust that settles again lies loose and lifts as easily as the loose grains already there. Once it is down, the return is higher by a factor of about one plus the fresh share of the stock divided by the share that was loose before the sweeping. We hold that higher rate constant. The crossover comes earlier by the logarithm of that factor over $\lambda+k_i$.

<a id="theory-5.4.4-p17"></a>
Take 5 µm. Our sweeping lifts $F_iTA_\text{e}/A$, or 7.2 × 10⁷ grains from each square metre, and 69% of them settle again. They make up 26% of the stock of 1.9 × 10⁸. If 0.1% was loose before, the return rises 260 times, and the crossover comes $\ln(260)/3.2$, or 1.7 hours, earlier. So measure $r_i$ again after any disturbance.

<a id="theory-5.4.4-p22"></a>
**Table 5.4.4.2.** Crossover time after the sweeping, if the swept dust that settles again lies loose.

| Size | Fresh share of the stock | Fresh dust lifts like old | 0.1% loose before | 1% loose before |
| --- | ---: | ---: | ---: | ---: |
| 1 µm | 1.4% | 8.2 h | 5.7 h | 7.4 h |
| 5 µm | 26% | 3.0 h | 1.2 h | 1.9 h |
| 20 µm | 8.4% | 13 min | 5 min | 9 min |

<a id="theory-5.4.4-p20"></a>
The floor-fed levels rise by the same factors: 15, 260 and 85 times from fine to coarse, if 0.1% was loose before. At first the floor then maintains about 500,000 grains of 5 µm in each cubic metre instead of 1900. The airborne dust then has a different leader from the one in Figure 5.4.3.2: 70% of its mass is in the 5 µm grains and 29% in the 20 µm ones. These levels sink as the fresh dust sticks or leaves.

### Wind instead of footsteps

<a id="theory-5.4.4-p6"></a>
Outdoors, wind takes the place of footsteps, and it lifts almost nothing until it passes a threshold. [Wind-driven emission](surface-emission.md) gives that law. It counts mass, not grains, and its $E_i$ is the coefficient that sets the flux, not our emission factor. Its bed runs out, because what settles does not refill it.

> A release becomes a source in air when you multiply its flux by the emitting area and divide by the air volume, one size at a time. After the source stops, keep an account of the surface. The air then holds steady at the level where return balances loss: the grains given back each hour, divided by the air volume and by the rate at which air loses them. Measure the return more than once, because the loose grains can run out. Dust that is lifted and falls again has not left.

<a id="theory-5.4.4-p7"></a>
Everything here kept each grain whole. What if a collision or a gust breaks one into many, so that the count rises with no new material? [Section 5.5](breakup-fragments.md) takes up breakup.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="francia"></a>
[1] Víctor Francia, Luis Martín, Andrew E. Bayly and Mark J. H. Simmons (2015). *The Role of Wall Deposition and Re-Entrainment in Swirl Spray Dryers*. AIChE Journal 61(6), 1804–1821. [DOI 10.1002/aic.14767](https://doi.org/10.1002/aic.14767). Return to [the dyed wall](#theory-5.4.3-p9).

<a id="survey"></a>
[2] N. A. Fuks (1968). *Advances in the Mechanics of Aerosols*. Edited machine translation of the 1961 original, Foreign Technology Division. [DTIC AD0682062](https://archive.org/details/DTIC_AD0682062). Ch. 8, pp. 159–167. Return to [adhesion and size](#theory-5.4.4-p1) or [a range of speeds](#theory-5.4.4-p2).

<a id="fuks"></a>
[3] N. A. Fuks (1958), also spelled Fuchs. *The Mechanics of Aerosols*. Translated by E. Lachowicz from the 1955 original, CWL Special Publication 4-U. [DTIC AD0227876](https://archive.org/download/DTIC_AD0227876/DTIC_AD0227876.pdf). §57, pp. 399–413. Return to [adhesion](#theory-5.4.4-p1), [the easiest size](#theory-5.4.4-p2) or [rolling first](#theory-5.4.4-p2).
