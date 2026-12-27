---
theorySection: true
theorySymbols:
  F: local-number-flux@theory-11.3.1-p2
  W: local-white-area-fraction@theory-11.3.1-p2
  f: local-source-per-white-area@theory-11.3.1-p2
  j: local-white-area-type@theory-11.3.1-p2
  q: local-share-reaching-height@theory-11.3.1-p4
  z: local-height-above-sea@theory-11.3.1-p3
  v: local-downward-velocity@theory-11.3.1-p9
  R: local-transport-resistance@theory-11.3.1-p9
  κ: local-von-karman-constant@theory-11.3.1-p16
  u: local-friction-velocity@theory-11.3.1-p16
  U: local-wind-speed-at-ten-meters@theory-11.3.3-p9
  A: local-mode-amplitude@theory-11.3.3-p19
  b: local-mode-shape-factor@theory-11.3.3-p19
  K: local-eddy-diffusivity@theory-11.3.1-p9
  c: local-number-concentration@theory-11.3.2-p5
  I: local-particle-inventory@theory-11.3.2-p2
  t: local-elapsed-time@theory-11.3.2-p2
  r: local-radius-at-80-percent-humidity@theory-11.3.3-p8
description: Follow sea spray from its release past a measurement height, see why the net flux can point down while the sea still emits, and match source functions before comparing them.
---

# 11.3 Production and effective sea-spray flux

<a id="theory-11.3"></a>
<a id="theory-11.3-fig1"></a>
![Two solid arrows cross the same 10 m line above a breaking wave. The effective flux counts first arrivals upward. The net flux points down because downward crossings outnumber upward crossings. One older drop turns back up before reaching the sea.](../../images/spray-flux/toc.svg)

<a id="theory-11.3-p1"></a>
How much spray gets through a plane 10 m above the sea? Imagine that each square meter of sea releases 1,000 coarse particles every second. Of these, 600 fall back before they get that high. The other 400 reach the plane for the first time, giving an *effective flux* of 400 particles per square meter per second. Wind also carries spray from farther upwind into the air above 10 m. Below that plane no spray enters or leaves through the sides. In this steady example, 500 particles that have already reached that height return to each square meter of sea every second. The number of those older particles below the plane stays constant, so downward crossings must outnumber upward crossings by 100. The *net flux*, upward crossings minus downward crossings, is −100 particles per square meter per second. It points down even as the sea sends fresh spray up.

## Knowledge graph

<a id="theory-11.3-fig2"></a>
<img src="../../images/spray-flux/graph.svg" width="360" alt="Coarser spray in this example returns sooner and deposits faster. At fixed release stronger mixing can help fresh spray reach 10 m and also carry older spray toward the sea. With a steady inventory of older spray below 10 m, net flux equals first arrivals minus deposition. Compare both fluxes per sea area at the same height and dry size. Raising the plane can turn an arrival into an immediate return.">

<a id="theory-11.3-p2"></a>
The map keeps the sides of the layer closed below 10 m. Start at the top with particle size. In our example, coarser drops are more likely to fall back before reaching 10 m and also deposit faster. Mixing acts on both paths. At a fixed release rate it can help *new* spray reach 10 m while carrying *old* spray back toward the sea. A particle becomes old as soon as it reaches the plane. If it dips below and rises again, those two crossings cancel in the net count and neither counts as a first arrival. Compare both fluxes over the same sea area, at the same height and for one size class at a time. How many new particles get through?

<a id="theory-11.3.1"></a>
## 11.3.1 Gross production and immediate return

<a id="theory-11.3.1-p1"></a>
[Section 11.2](spray-drops.md#theory-11.2.3-p11) left the drops at the surface, with the warning that large ones soon fall back. We now follow two sizes upward, a *fine* one with a dry radius of 0.15 µm and a *coarse* one with a dry radius of 6 µm. Sorting by dry radius helps because a drop keeps its salt while its water evaporates. A particle therefore stays in its class on the way up. It still falls as a wet drop, and at 80% humidity the coarse one has a radius of about 12 µm.

<a id="theory-11.3.1-p2"></a>
The first number is the *release*, also called gross or interfacial flux. It counts every particle that leaves the water. As in [Section 11.1](wave-breaking.md#theory-11.1.2-p17), let $F$ be the number released per area of *sea* and per second, in m⁻² s⁻¹. Breaking waves release spray from white water. Let $W_j$ be the fraction of the sea covered by white area of kind $j$, and $f_j$ the number released per area of that white water and per second, also in m⁻² s⁻¹. Their product covers only the spray that comes from that white area. Drops that the wind tears from wave crests need a term of their own, and our example has none. Suppose one kind of white water accounts for the whole release. For $W_j$ and $f_j$ matched over the same area and time,

<a id="theory-11.3.1-eq1"></a>
[Equation 11.3.1.1](#theory-11.3.1-eq1)

$$
F=W_j\,f_j .
$$

<a id="theory-11.3.1-p12"></a>
If you measure breaking crests and decaying foam separately, add their contributions without overlap. For example, 700 from the crests and 300 from the foam give 1,000 m⁻² s⁻¹. A [lifetime yield credited to the active area](wave-breaking.md#theory-11.1.2-p32) already includes both. Adding the foam again would give 1,300.

<a id="theory-11.3.1-p17"></a>
For our example take one kind of white water covering 1% of the sea, so we can write plain $W$. That white water releases $10^6$ fine and $10^5$ coarse particles m⁻² s⁻¹. Then $F$ is 10,000 for the fine and 1,000 for the coarse class. The white area has now been used. Every flux from here on is per area of sea, so multiplying by $W$ again would make it 100 times too small. All inputs for the two classes, here and below, are chosen to make the arithmetic clear.

### When does a particle count as having passed?

<a id="theory-11.3.1-p3"></a>
Let $z$ be the height above mean sea level, in m, and choose a *reference height* $z_\text{r}$, here 10 m. A released particle has two possible futures. It reaches the sea again before it has ever been at $z_\text{r}$, or it arrives at $z_\text{r}$. The first kind is the *immediate return* $F_\text{ret}$ and the second is the *effective flux* $F_\text{eff}$. A review by de Leeuw and colleagues defines the effective flux as the particles produced at the surface that attain a given height, typically 10 m [[1]](#leeuw "de Leeuw et al. (2011) · paragraph 16, p. 5 · Interfacial flux of particles leaving the surface, and effective flux of those that attain a given height, typically 10 m.").

<a id="theory-11.3.1-p4"></a>
Let $q$ be the share of released particles that ever reach $z_\text{r}$, a pure number between 0 and 1. When the release and the mixing are steady,

<a id="theory-11.3.1-eq2"></a>
[Equation 11.3.1.2](#theory-11.3.1-eq2)

$$
\begin{aligned}
F_\text{eff}&=q\,F, \\[4pt]
F_\text{ret}&=(1-q)\,F .
\end{aligned}
$$

<a id="theory-11.3.1-p5"></a>
We read “attain” as *first arrival*. Eddies can carry one particle up through 10 m, down again and up again. It still counts once, the first time. Counting every upward crossing would measure how restless the air is, and the total would grow with every small eddy we resolved. “Immediate” needs the same care. It means before reaching $z_\text{r}$, however long that takes. It is not a time limit.

<a id="theory-11.3.1-p6"></a>
Give the fine class $q=0.990$ and the coarse class $q=0.400$. Of 10,000 fine particles, 100 return and 9,900 reach 10 m. Of 1,000 coarse ones, 600 return and 400 reach it. The release alone would have told us that fine particles outnumber coarse ones by 10 to 1. At 10 m, the new arrivals differ by almost 25 to 1.

### What sets the share?

<a id="theory-11.3.1-p7"></a>
Size matters first. For radii at 80% humidity, the review gives rough ranges. Below about 1 µm the effective flux is practically equal to the release. From 1 to 25 µm it falls further and further behind. Above that it is essentially zero, because such drops rarely rise more than a few meters [[1]](#leeuw "de Leeuw et al. (2011) · paragraph 17, p. 5 · Approximate size ranges in which effective and interfacial flux agree, separate, or in which the effective flux vanishes."). The limits are approximate and come without a stated wind or stability. We have not found a data set that measures release, effective flux and deposition together by size, so we use illustrative shares. Our 0.400 makes immediate return easy to see and may overstate the loss.

<a id="theory-11.3.1-p8"></a>
A simple model shows what else enters. Suppose eddies mix the particles upward while gravity pulls them down, and the surface captures some of those that touch it.

<a id="theory-11.3.1-p9"></a>
Three quantities describe this. The *settling velocity* $v_\text{s}$ is the speed at which a particle falls through still air, in m s⁻¹, positive downward. The *uptake velocity* $v_0$, in m s⁻¹, is the rate at which the surface removes particles divided by their concentration just above it. We assume it includes settling and is at least $v_\text{s}$. The *resistance* $R$, in s m⁻¹, is large when the air mixes weakly. It adds up $dz/K$ from just above the sea, where $v_0$ applies, to $z_\text{r}$. Here $K$ is the *eddy diffusivity* of the particles, in m² s⁻¹. We prescribe a finite $R$. The share is then

<a id="theory-11.3.1-eq3"></a>
[Equation 11.3.1.3](#theory-11.3.1-eq3)

$$
q=\left[1+\frac{v_0}{v_\text{s}}\left(e^{v_\text{s}R}-1\right)\right]^{-1} .
$$

<details class="theory-proof">
<summary>Show full derivation · The share that reaches the reference height</summary>

<a id="theory-11.3.1-p10"></a>
Follow only the new particles. They leave this group when they arrive at $z_\text{r}$, so their number concentration $c_\text{new}$ in m⁻³ is zero there. In a steady layer with no sideways transport, the same net number per unit area and time crosses every level between the bottom of the layer, just above the sea, and $z_\text{r}$. That number is $F_\text{eff}$. Mixing carries particles from high to low concentration and settling carries them down. Replace the height by the resistance up to it, $R'$, so that $dR'=dz/K$.

<a id="theory-11.3.1-eq4" tabindex="-1"></a>
[Equation 11.3.1.4](#theory-11.3.1-eq4) · Steady flux of new particles and their concentration

$$
\begin{aligned}
F_\text{eff}&=-\frac{dc_\text{new}}{dR'}-v_\text{s}\,c_\text{new}, \\[4pt]
c_\text{new}&=\frac{F_\text{eff}}{v_\text{s}}\left(e^{v_\text{s}(R-R')}-1\right) .
\end{aligned}
$$

<a id="theory-11.3.1-p11"></a>
The second line solves the first and is zero at $R'=R$, as required. At the bottom, $R'=0$, the release splits into what the surface takes back and what goes on to arrive.

<a id="theory-11.3.1-eq5" tabindex="-1"></a>
[Equation 11.3.1.5](#theory-11.3.1-eq5) · Balance at the surface

$$
\begin{aligned}
F&=F_\text{eff}+v_0\,c_\text{new}(0) \\[4pt]
&=F_\text{eff}\left[1+\frac{v_0}{v_\text{s}}\left(e^{v_\text{s}R}-1\right)\right] .
\end{aligned}
$$

<a id="theory-11.3.1-p13"></a>
Divide $F_\text{eff}$ by $F$ to get [Equation 11.3.1.3](#theory-11.3.1-eq3). Two limits help to read it. When $v_\text{s}$ goes to zero, $q$ becomes $1/(1+v_0R)$. A particle that hardly falls can still be lost at the surface. When the surface takes up particles by settling alone, $v_0=v_\text{s}$ and $q=e^{-v_\text{s}R}$.

</details>

<a id="theory-11.3.1-p14"></a>
The share falls when particles settle faster, when the surface takes up more or when the air mixes less. Slow settling alone does not save a particle, because eddies can still bring it down to a surface that captures it. If the surface took up particles only as fast as they settle, the share would be $e^{-v_\text{s}R}$. For our coarse class we chose $v_\text{s}=0.020$ m s⁻¹, $v_0=0.0325$ m s⁻¹ and $R=32.7$ s m⁻¹. We chose these inputs to match both the share of 0.400 and the coarse deposition velocity in [Section 11.3.2](#theory-11.3.2-p18). For the fine class in the same air, $v_\text{s}=2.0\times10^{-5}$ and $v_0=3.03\times10^{-4}$ m s⁻¹ give 0.990.

<a id="theory-11.3.1-p16"></a>
A greater height also lowers the share, because the way to 20 m leads through 10 m. How much is lost on the extra 10 m? In *neutral* air, where heating or cooling by the sea is too weak to matter, $K=\kappa u_*z$ if we assume that eddies mix particles as efficiently as momentum. Here we use the von Kármán constant $\kappa=0.4$. For a friction velocity $u_*$ of 0.36 m s⁻¹, our value [for a wind of 10 m s⁻¹](wave-breaking.md#theory-11.1.1-p6), going from 10 to 20 m adds $\ln 2/(\kappa u_*)=4.8$ s m⁻¹. The coarse share drops to 0.355 and the effective flux from 400 to 355 m⁻² s⁻¹. The fine share changes only from 0.990 to 0.989. We use this law only above 10 m. Continued down to zero height it would make $R$ infinite and $q$ zero, which is why $R$ below 10 m has to be prescribed.

<a id="theory-11.3.1-p15"></a>
The model shows which way $q$ moves. It cannot predict $q$ at sea, because it starts every particle just above a flat sea with no upward throw and keeps its wet size fixed. It does show why an effective flux without its height is incomplete. With a height, the answer to our question looks simple. In the coarse class, 400 of 1,000 particles pass 10 m. Will an instrument there find 400?

<a id="theory-11.3.2"></a>
## 11.3.2 Reference height and net flux

<a id="theory-11.3.2-p1"></a>
Not directly. Nothing about a particle at 10 m shows whether it has been there before. So first count all crossings, including those of older particles. Some left this patch of sea earlier. Others came from elsewhere. In our example a whiter sea lies upwind, and its spray arrives above 10 m as steadily as ours leaves. It enters the air below only by coming down through the plane, never through the sides. Nothing in this air changes with time.

<a id="theory-11.3.2-p2"></a>
Sort the particles below $z_\text{r}$ into the two groups. Let the *inventory* $I$ be the number below $z_\text{r}$ per area of sea, in m⁻², with $I_\text{new}$ and $I_\text{old}$ for the groups, and let $t$ be time, in s. The *deposition* $F_\text{dep}$ is the rate at which old particles reach the sea. The *net flux* $F_\text{net}$ is everything that crosses $z_\text{r}$, upward minus downward, and is positive upward. The release, the return, the effective flux and the deposition are amounts and never negative. Old particles that move down through the plane on balance either reach the sea or increase the inventory below. Suppose neither group has any net sideways transport and no particles form, merge, change class or rain out in the layer. Then

<a id="theory-11.3.2-eq1"></a>
[Equation 11.3.2.1](#theory-11.3.2-eq1)

$$
F_\text{net}=F_\text{eff}-F_\text{dep}-\frac{dI_\text{old}}{dt} .
$$

<details class="theory-proof">
<summary>Show full derivation · Two groups of particles below one height</summary>

<a id="theory-11.3.2-p3"></a>
New particles come from the release. They leave their group by returning or by arriving at $z_\text{r}$. Old particles enter the layer only through $z_\text{r}$ and leave it through $z_\text{r}$ or at the sea. All first arrivals go up through $z_\text{r}$ and make up $F_\text{eff}$. The total through $z_\text{r}$ is $F_\text{net}$, so the old particles must bring down the difference, $F_\text{eff}-F_\text{net}$.

<a id="theory-11.3.2-eq2" tabindex="-1"></a>
[Equation 11.3.2.2](#theory-11.3.2-eq2) · Budgets of new and old particles

$$
\begin{aligned}
\frac{dI_\text{new}}{dt}&=F-F_\text{ret}-F_\text{eff}, \\[4pt]
\frac{dI_\text{old}}{dt}&=\left(F_\text{eff}-F_\text{net}\right)-F_\text{dep} .
\end{aligned}
$$

<a id="theory-11.3.2-p4"></a>
Rearrange the second line to get [Equation 11.3.2.1](#theory-11.3.2-eq1). Add the two lines and $F_\text{eff}$ cancels, which leaves the budget of the whole layer, release minus return, deposition and net flux. Check two cases. With no release and steady inventories, $F_\text{net}=-F_\text{dep}$, which is plain deposition. With no return, no old particles coming down and steady inventories, $F_\text{net}=F$.

</details>

<a id="theory-11.3.2-p5"></a>
Let $c$ be the number concentration of the class at the reference height, in m⁻³. Deposition is often written with a [*deposition velocity*](../clouds/dry-deposition.md#theory-6.5.1-p3) $v_\text{d}$, in m s⁻¹ and positive downward. It is the deposition divided by the concentration at $z_\text{r}$, so $F_\text{dep}=v_\text{d}\,c$. At $z_\text{r}$ itself every particle has arrived, so all of $c$ is old. The deposition velocity is not a fall speed. It already includes settling, along with mixing and capture at the surface, and it belongs to the height at which $c$ is taken.

<a id="theory-11.3.2-p6"></a>
Put in the numbers. The table is steady, so the storage term $dI_\text{old}/dt$ is zero. Fluxes are in m⁻² s⁻¹.

| At 10 m, steady | Fine | Coarse |
| --- | ---: | ---: |
| Dry radius (µm) | 0.15 | 6 |
| Concentration, $c$ (m⁻³) | 10,000,000 | 20,000 |
| Deposition velocity, $v_\text{d}$ (m s⁻¹) | 0.00030 | 0.025 |
| Settling velocity, $v_\text{s}$ (m s⁻¹) | 0.000020 | 0.020 |
| Release, $F$ | 10,000 | 1,000 |
| Immediate return, $F_\text{ret}$ | 100 | 600 |
| Effective flux, $F_\text{eff}$ | 9,900 | 400 |
| Deposition, $F_\text{dep}=v_\text{d}c$ | 3,000 | 500 |
| Net flux, $F_\text{net}$ | +6,900 | −100 |

<a id="theory-11.3.2-p7"></a>
The coarse net flux is $400-500=-100$. The sea still emits, and 400 of its particles still pass 10 m. More come down only because the air holds spray that this patch did not supply. The fine net flux is upward, but 30% below the effective flux. Being fine does not make the two equal. A net upward flux in a steady layer also says something about the air above, which must carry those particles away.

### Zero net flux with a steady source

<a id="theory-11.3.2-p8"></a>
Take away the spray from upwind and wait until the coarse class is steady again. If the air above loses none and carries none away, whatever goes up must come down, and the net flux is zero. By [Equation 11.3.2.1](#theory-11.3.2-eq1) deposition then equals the effective flux, 400, which needs a concentration of $400/0.025=16{,}000$ m⁻³. The concentration fell by a fifth and the net flux went from −100 to 0. The release, the return and the effective flux did not change at all. Here, at steady state, a net flux of zero means that arrivals and deposition balance. It does not mean that the sea has stopped emitting.

### Up by number, down by mass

<a id="theory-11.3.2-p9"></a>
Return to the table with upwind spray and 20,000 coarse particles per cubic meter. Add the two classes. The net number flux is $6{,}900-100=+6{,}800$, upward. The salt goes the other way. Dry radii of 6 and 0.15 µm differ by a factor of 40, so one coarse particle holds $40^3=64{,}000$ times the salt of a fine one. With the [density of sodium chloride](spray-drops.md#theory-11.2.2-p11), 2160 kg m⁻³, the fine class carries 0.21 ng m⁻² s⁻¹ up and the coarse class 195.4 ng m⁻² s⁻¹ down. A total number flux therefore cannot be turned into a mass flux with one average particle. Convert each class first, then add.

<a id="theory-11.3.2-p10"></a>
The code repeats the calculation in plain Python. Its last column gives the upward transport by eddies. With no mean vertical wind, recover this turbulent flux by adding the downward settling magnitude back to the net flux. First set the coarse concentration to 16,000 m⁻³, where we know the net flux is zero, and predict the sign of the combined salt flux. Then try 10,000 m⁻³, a case we have not worked out. Predict its deposition, its net flux and the direction of the salt before you run it.

```python
import math

white_fraction = 0.010
salt_density = 2160.0  # kg m-3, sodium chloride
# Name, release per white area (m-2 s-1), share reaching 10 m, concentration
# (m-3), deposition and settling velocity (m s-1), dry radius (m).
size_classes = (
    ("fine", 1.0e6, 0.990, 1.0e7, 3.0e-4, 2.0e-5, 0.15e-6),
    ("coarse", 1.0e5, 0.400, 2.0e4, 0.025, 0.020, 6.0e-6),
)

net_number = net_salt = 0.0
print("class   release  return  effective  deposition    net  turbulent")
for (
    name,
    source,
    share,
    concentration,
    deposition_velocity,
    settling_velocity,
    dry_radius,
) in size_classes:
    release = white_fraction * source  # per sea area from here on
    effective = share * release
    deposition = deposition_velocity * concentration
    net = effective - deposition  # steady inventories
    turbulent = net + settling_velocity * concentration
    salt_mass = 4 / 3 * math.pi * dry_radius**3 * salt_density
    net_number += net
    net_salt += net * salt_mass
    print(
        f"{name:6}  {release:7.0f}  {release - effective:6.0f}"
        f"  {effective:9.0f}  {deposition:10.0f}  {net:5.0f}"
        f"  {turbulent:9.0f}"
    )
print(f"net number {net_number:+.0f} m-2 s-1")
print(f"net salt {net_salt * 1e12:+.2f} ng m-2 s-1")
```

```text
class   release  return  effective  deposition    net  turbulent
fine      10000     100       9900        3000   6900       7100
coarse     1000     600        400         500   -100        300
net number +6800 m-2 s-1
net salt -195.22 ng m-2 s-1
```

<a id="theory-11.3.2-p11"></a>
At 10,000 m⁻³ the coarse deposition is only 250, so the net flux is $400-250=+150$ and the combined salt flux turns upward, +293 ng m⁻² s⁻¹. At 16,000 m⁻³ the coarse row ends in a deposition of 400, a net flux of 0 and a turbulent flux of 320. The fine particles then carry the entire net salt flux, +0.21 ng m⁻² s⁻¹. Why does the last column still show 320 for the coarse particles when their net flux is zero?

### What does the sensor see?

<a id="theory-11.3.2-p12"></a>
Neither the effective nor the net flux reaches the instrument directly. [*Eddy covariance*](../measurements/turbulent-fluxes.md#theory-10.34.1-p3) pairs a fast wind sensor with a fast particle counter and asks whether rising air holds more particles than sinking air. The *gradient method* compares concentrations at several heights and estimates the flux as $-K\,\Delta c/\Delta z$, with an assumed eddy diffusivity $K$. The minus sign makes the flux upward when the concentration falls with height. With $K=1$ m² s⁻¹, a drop of 100 m⁻³ over 2 m gives +50 m⁻² s⁻¹. Both methods estimate the *turbulent flux* $F_\text{turb}$, what the eddies carry, positive upward. Neither sees that particles also fall *through* the air, at a rate $v_\text{s}c$. If the mean vertical wind is zero, the net flux is the turbulent flux minus settling. Put that into [Equation 11.3.2.1](#theory-11.3.2-eq1) and solve for the effective flux,

<a id="theory-11.3.2-eq3"></a>
[Equation 11.3.2.3](#theory-11.3.2-eq3)

$$
\begin{aligned}
F_\text{net}&=F_\text{turb}-v_\text{s}\,c, \\[4pt]
F_\text{eff}&=F_\text{turb}+(v_\text{d}-v_\text{s})\,c+\frac{dI_\text{old}}{dt} .
\end{aligned}
$$

<a id="theory-11.3.2-p13"></a>
For one size class, start from the turbulent flux, add $(v_\text{d}-v_\text{s})\,c$ and then add the rise of old particles below the plane. The flux, the concentration and both velocities must belong to the same height. Check whether the concentration represents [one level or an average over a layer](../measurements/column-representativeness.md#theory-10.4-p2). Without the storage term, this is the correction in the review by de Leeuw and colleagues [[1]](#leeuw "de Leeuw et al. (2011) · Eq. 6 and paragraph 35, p. 8 · Effective flux from an eddy covariance flux, with the difference between deposition and settling velocity."). Back at 20,000 coarse particles per cubic meter, the eddies carry $-100+0.020\times20{,}000=300$ upward. The effective flux is $300+0.005\times20{,}000=400$, as it should be. The difference $v_\text{d}-v_\text{s}$ is there because settling must be counted exactly once. The turbulent flux leaves it out and $v_\text{d}$ includes it. Adding the full deposition directly to the turbulent flux skips the subtraction of settling. That gives $300+500=800$, too high by one settling flux of 400. With no upwind supply the same mistake gives $320+400=720$, too high by 320.

<a id="theory-11.3.2-fig1"></a>
<img src="../../images/spray-flux/plot.svg" width="640" alt="Bar charts of flux at 10 meters, upward positive, for the chosen example. Panel a, fine particles of 0.15 micrometers dry radius, in number per square meter per second. Effective 9,900 up, deposition 3,000 down, net 6,900 up, settling 200 down, turbulent 7,100 up. Panel b, coarse particles of 6 micrometers dry radius. Effective 400 up, deposition 500 down, net 100 down, settling 400 down, turbulent 300 up. Panel c, net number. Fine 6,900 up, coarse 100 down, both together 6,800 up. Panel d, net salt mass in nanograms per square meter per second. Fine 0.21 up, coarse 195.4 down, both together 195.2 down. The four vertical scales differ.">

[**Figure 11.3.2.1.**](#theory-11.3.2-fig1) One steady sea, several fluxes. Bars above zero point up and bars below point down, so deposition and settling are drawn as negative. The four panels have different scales. (a) and (b) Read from the left. The effective flux and the deposition add to the net flux. Read from the right. The turbulent flux and the settling add to the same net flux. In the fine class both routes end above zero. In the coarse class the net flux is downward while the turbulent flux is upward. (c) By number, the fine class decides the total and it points up. (d) By salt mass, the coarse class decides it and it points down. All inputs are chosen for illustration.

### Storage in a layer that is filling up

<a id="theory-11.3.2-p14"></a>
So far nothing changed with time. Let the fine concentration now rise by the same absolute amount at every height below 10 m, one million particles per cubic meter per hour. That is 10% of the reference concentration per hour. Keep release and mixing steady and assume the new particles have already reached a steady state. As many leave that group as join it, so $I_\text{new}$ stays the same and the whole rise belongs to the old ones. That is $10^6$ m⁻³ in 3600 s over a depth of 10 m, or 2,778 m⁻² s⁻¹. Look at the instant when the concentration passes $10^7$ m⁻³, and assume that the old particles deposit at 3,000 m⁻² s⁻¹ just then, as before. The net flux is $9{,}900-3{,}000-2{,}778=4{,}122$. It is 40% lower, and the sea has done nothing different.

<a id="theory-11.3.2-p26"></a>
Leave out the storage and you would report an effective flux of 7,122, which is 28% too low.

<a id="theory-11.3.2-p27"></a>
The deposition is a separate assumption, because a deposition velocity from a steady layer need not hold while the profile changes. With 2,500 instead of 3,000 and the same storage, the net flux would be 4,622. The rise alone cannot tell us which is right.

<a id="theory-11.3.2-p15"></a>
If the release or the mixing changes, $I_\text{new}$ can change too. A counter measures all particles together and cannot tell the groups apart, so the rise it sees is no longer $dI_\text{old}/dt$. One counter at 10 m cannot tell us how the concentration changes lower down, either. First arrivals can lag behind changes in release. Choose steady records or carry this as an error.

<a id="theory-11.3.2-p16"></a>
The code recovers the effective flux from the turbulent flux, then repeats the calculation with each mistake. Before running it, decide which error matters more for the rising fine class. What happens if you add the full deposition to the turbulent flux? What happens if you omit storage?

```python
height = 10.0  # m
# Case, turbulent flux (m-2 s-1), concentration (m-3), deposition and
# settling velocity (m s-1), hourly rise of old particles, the same number
# at every height, as a fraction of the concentration at 10 m.
cases = (
    ("fine, steady", 7100.0, 1.0e7, 3.0e-4, 2.0e-5, 0.0),
    ("fine, rising", 4322.2, 1.0e7, 3.0e-4, 2.0e-5, 0.10),
    ("coarse, steady", 300.0, 2.0e4, 0.025, 0.020, 0.0),
    ("coarse, no upwind", 320.0, 1.6e4, 0.025, 0.020, 0.0),
)

print("case                 net  effective  extra settling  no storage")
for (
    name,
    turbulent,
    concentration,
    deposition_velocity,
    settling_velocity,
    hourly_rise,
) in cases:
    storage = height * hourly_rise * concentration / 3600
    settling = settling_velocity * concentration
    deposition = deposition_velocity * concentration
    net = turbulent - settling
    effective = net + deposition + storage
    extra_settling = turbulent + deposition + storage
    no_storage = net + deposition
    print(
        f"{name:17}  {net:5.0f}  {effective:9.0f}"
        f"  {extra_settling:14.0f}  {no_storage:10.0f}"
    )
```

```text
case                 net  effective  extra settling  no storage
fine, steady        6900       9900           10100        9900
fine, rising        4122       9900           10100        7122
coarse, steady      -100        400             800         400
coarse, no upwind      0        400             720         400
```

<a id="theory-11.3.2-p17"></a>
For the rising fine class, leaving out the storage loses 2,778, while the extra settling term adds only 200. The coarse class shows the reverse danger. Adding the full deposition to the turbulent flux raises its estimate from 400 to 800 with upwind spray and to 720 without it. The net flux ran from 6,900 to 4,122 in one class and from −100 to 0 in the other, while the effective flux stayed put.

<a id="theory-11.3.2-p24"></a>
Now try a class that is not in the table. At 10 m the turbulent flux is +50 m⁻² s⁻¹ and the concentration 50,000 m⁻³. Take $v_\text{d}=0.012$ and $v_\text{s}=0.008$ m s⁻¹, and let the concentration of old particles increase uniformly below 10 m by 5% of that concentration per hour. Which way is the net flux, how large is the effective flux and which mistake matters more? Decide first, then add `("new class, rising", 50.0, 5.0e4, 0.012, 0.008, 0.05)` to `cases`.

<a id="theory-11.3.2-p25"></a>
Settling carries 400 down, so the net flux is −350. The effective flux is $50+0.004\times50{,}000+7=257$ m⁻² s⁻¹ upward. Including one extra settling term would give 657, while leaving out the storage would give 250. Here the settling matters far more.

### Can the share and the deposition velocity be chosen freely?

<a id="theory-11.3.2-p18"></a>
No. The same air and the same surface that decide how many particles get up also decide how fast they come down. In the steady transport model of [Section 11.3.1](#theory-11.3.1-p9), the settling velocity, the surface uptake and the resistance fix both numbers, and $q=(v_\text{d}/v_0)\,e^{-v_\text{s}R}$. For the coarse class, $v_\text{d}=0.025$ m s⁻¹ gives $(0.025/0.0325)\,e^{-0.654}=0.400$, the share we have used all along. With a different deposition velocity, that share would need a different surface or different air. The derivation also shows that [Equation 11.3.2.1](#theory-11.3.2-eq1) follows from the transport itself when the inventories are steady.

<details class="theory-proof">
<summary>Show full derivation · Deposition velocity and share from one transport model</summary>

<a id="theory-11.3.2-p19"></a>
Now follow only old particles, in a steady layer. They move down at the constant rate $F_\text{dep}$, and at the bottom of the layer $F_\text{dep}=v_0\,c_\text{old}(0)$. Let $R'$ be the resistance from just above the sea up to a level, with $dR'=dz/K$. The concentration follows from mixing and settling, with settling downward and mixing downward or zero.

<a id="theory-11.3.2-eq4" tabindex="-1"></a>
[Equation 11.3.2.4](#theory-11.3.2-eq4) · Steady deposition of old particles

$$
\begin{aligned}
F_\text{dep}&=\frac{dc_\text{old}}{dR'}+v_\text{s}\,c_\text{old}, \\[4pt]
c_\text{old}&=\frac{F_\text{dep}}{v_\text{s}}
+\left(\frac{F_\text{dep}}{v_0}-\frac{F_\text{dep}}{v_\text{s}}\right)e^{-v_\text{s}R'} .
\end{aligned}
$$

<a id="theory-11.3.2-p20"></a>
Set $R'=R$, where the concentration is $c=F_\text{dep}/v_\text{d}$, and divide by $F_\text{dep}$. Then compare the result with [Equation 11.3.1.3](#theory-11.3.1-eq3).

<a id="theory-11.3.2-eq5" tabindex="-1"></a>
[Equation 11.3.2.5](#theory-11.3.2-eq5) · Deposition velocity and its link to the share

$$
\begin{aligned}
\frac{1}{v_\text{d}}&=\frac{1-e^{-v_\text{s}R}}{v_\text{s}}+\frac{e^{-v_\text{s}R}}{v_0}, \\[4pt]
q&=\frac{v_\text{d}}{v_0}\,e^{-v_\text{s}R} .
\end{aligned}
$$

<a id="theory-11.3.2-p21"></a>
The transport is linear, so new and old particles add. The new ones carry $qF$ up through $z_\text{r}$ and the old ones carry $v_\text{d}c$ down, which gives $F_\text{net}=qF-v_\text{d}c$ for any $c$. Our table passes the test. With $R=32.7$ s m⁻¹, the coarse class needs $v_0=0.0325$ m s⁻¹ for both 0.400 and 0.025 m s⁻¹. Through the same air, the fine class with $v_0=3.03\times10^{-4}$ m s⁻¹ has $v_\text{d}=3.002\times10^{-4}$ m s⁻¹, which the table rounds to 0.00030, and $q=0.990$. Keep the extra digits when you go from $v_\text{d}$ to $q$. The rounded value would give 0.989.

<a id="theory-11.3.2-p22"></a>
**The coarse class at 20 m.** With the [larger resistance](#theory-11.3.1-p16), $q$ is 0.355 and $v_\text{d}$ is 0.0244 m s⁻¹. If the upwind spray enters above 20 m, the same net flux of −100 crosses both heights. The concentration at 20 m is then $(355+100)/0.0244=18{,}600$ m⁻³. The effective flux depends on the height we choose, while the net flux of this steady layer does not.

</details>

<a id="theory-11.3.2-p23"></a>
What happens to both numbers when we raise the plane from 10 to 20 m? Coarse first arrivals fall from 400 to 355 m⁻² s⁻¹. If the upwind spray enters above both planes, the deposition of old particles falls from 500 to 455, and the net flux stays at −100. The same 45 particles now count as immediate returns instead of later deposition. Mix the heights, taking 355 from 20 m and 500 from 10 m, and the net flux comes out as −145, which is wrong at both. A published effective flux therefore needs its height, and the deposition velocity used with it must belong to that height too. What else must agree before we compare two of them?

<a id="theory-11.3.3"></a>
## 11.3.3 Comparison of source functions

<a id="theory-11.3.3-p1"></a>
A *source function* gives the flux of spray by particle size, usually against wind speed. Papers do not all mean the same flux by it. The review above speaks of an effective flux. Grythe and colleagues describe the source function as the *net* particle flux through a reference plane, typically at 10 m [[2]](#grythe "Grythe et al. (2014) · section 2, p. 1278 · Source function as a net particle number flux through a plane, typically at 10 m."). The same page also calls production at height “effective production”. Read literally in our example, effective and net would give 400 and −100. Before comparing two functions, ask the same questions of both.

| Ask of both functions | What a mismatch does, coarse class unless stated |
| --- | --- |
| Which flux is it? | 1,000 released, 400 effective, 300 turbulent, −100 net |
| At what height? | Effective flux of 400 at 10 m, 355 at 20 m |
| Per which area? | 1,000 per area of sea is 100,000 per area of white water |
| Which size, and per what? | Smith function at 10 µm radius and 80% humidity, 35.9 per µm of radius is 826 per decade |
| Which processes are in it? | A laboratory bubble source has no drops torn off by the wind |
| How was deposition added? | 400 from net plus deposition, 800 from turbulence plus full deposition |

<a id="theory-11.3.3-p2"></a>
The two functions must also cover the same sizes. If one answer differs, convert it or do not compare. Some conversions are exact, such as the one between size axes. Others need information that a paper may not give. Going from a release to an effective flux needs $q$, and we found [no paired measurements](#theory-11.3.1-p7) for this calculation.

### Asking the same questions of two Baltic studies

<a id="theory-11.3.3-p3"></a>
Which flux is it, and at what height? Markuszewski and colleagues hung a particle counter on a ship’s lift and moved it between five heights from 8 to 20 m, for 30 minutes per flux. It counted particles 0.5 to 47 µm in *diameter*, and the results were converted to the size at 80% humidity [[3]](#baltic "Markuszewski et al. (2024) · sections 2.2 and 2.3, p. 11232 · Heights, sampling time, size range and conversion to 80 percent relative humidity."). This is the gradient method, so in our terms it gives a turbulent flux, although the paper calls it a net flux. One counter visited the heights in turn, so a change in time can look like a change with height. If the concentration rises equally at all heights during an upward pass, the top is sampled last and seems richer, which reads as a downward turbulent flux. A downward pass in the same air would suggest an upward one.

<a id="theory-11.3.3-p4"></a>
How was deposition added? The authors estimate emission by subtracting a *modeled* deposition flux from the gradient flux [[3]](#baltic "Markuszewski et al. (2024) · section 2.3, p. 11232, and Appendix C, p. 11246 · Emission from the gradient flux and the deposition model of Schack and colleagues."). We read that deposition flux as negative because it points down. Subtracting it then raises the estimate, just as adding our positive $F_\text{dep}$ does. But [Equation 11.3.2.3](#theory-11.3.2-eq3) adds only $(v_\text{d}-v_\text{s})\,c$ to a turbulent flux, because settling must be counted once. The paper says that impaction, in which particles strike the surface, and settling dominate the modeled deposition at these sizes [[3]](#baltic "Markuszewski et al. (2024) · section 2.3, p. 11232 · Impaction and sedimentation dominate the modeled deposition."). It does not say whether settling was counted once or twice. The answer matters most for the coarse sizes, as our 400 against 800 shows.

<a id="theory-11.3.3-p20"></a>
Height and size set two more limits. The correction needs a concentration and velocities from the height that the flux represents, and a fit through heights from 8 to 20 m does not by itself make that height 10 m. The review limits the gradient method to radii below a few micrometers at 80% humidity, where settling is small beside mixing [[1]](#leeuw "de Leeuw et al. (2011) · paragraph 36, p. 8 · Size limits of the gradient method."). The counter’s range ends at 23.5 µm in radius before the humidity conversion.

<a id="theory-11.3.3-p5"></a>
Was the air near neutral, as the flux formula assumes [[3]](#baltic "Markuszewski et al. (2024) · Appendix C, Eqs. C4 to C6, p. 11246 · Gradient flux with a near-neutral eddy diffusivity.")? The water ran from 2.6 °C colder to 4.8 °C warmer than the air, and the authors link steeper gradients in stable air, over colder water, to weaker mixing [[3]](#baltic "Markuszewski et al. (2024) · section 3.2.6, p. 11239 · Range of the difference between water and air temperature in the Baltic, and gradients in stable air."). We infer that a neutral formula, which assumes stronger mixing than there is, would turn such a gradient into too large a flux. A higher flux in stable air is then no proof of more spray.

<a id="theory-11.3.3-p6"></a>
Which data were kept? The study used only stations with sea air and a long fetch, which helps to keep out particles from land. It also dropped fits with a correlation below 0.4 [[3]](#baltic "Markuszewski et al. (2024) · Fig. 1, p. 11232, section 2.5, p. 11233, and Appendix C, p. 11246 · Selection of stations and fits."). We infer that this filter can also remove periods whose true gradient was close to zero. The record therefore supports statements about derived emission from 8 to 20 m in the air it sampled. It did not measure the release at the surface, so it cannot test $q$.

<a id="theory-11.3.3-p7"></a>
How large is deposition in practice? The second study, by Zinke and colleagues, used eddy covariance at 12 m for particles 0.25 to 2.5 µm in diameter. These were sized without drying, at an ambient humidity of about 80% [[4]](#zinke "Zinke et al. (2024) · p. 1898 and pp. 1902–1903 · Eddy covariance height, size range, and sizing at ambient relative humidity near 80 percent."). The median modeled deposition was about 1% of the median estimated emission, though more in the largest classes [[4]](#zinke "Zinke et al. (2024) · pp. 1900 and 1903 · Deposition model, and median deposition and emission."). Our 30% for the fine class is a choice that makes the term visible, not a typical value.

### From flux per micrometer to flux per decade

<a id="theory-11.3.3-p8"></a>
The size question can make one source look like two. Take the function of Smith and colleagues from 1993, which two later papers print in different forms. Let $r_{80}$ be the radius at 80% humidity, in µm. We interpret Equation A10 of Grythe and colleagues as flux per micrometer of $r_{80}$ [[2]](#grythe "Grythe et al. (2014) · Eq. A10, p. 1294 · Source function of Smith et al. (1993) per unit radius at 80 percent relative humidity."). The review gives it per decade of $r_{80}$ [[1]](#leeuw "de Leeuw et al. (2011) · paragraph 156, p. 34 · Source function of Smith et al. (1993) as an effective flux per decade of radius at 80 percent relative humidity."). For this conversion only, $F_\text{eff}$ is the cumulative effective flux of all particles up to radius $r_{80}$, instead of the flux of one class. A decade is $\ln 10=2.303$ units of $\ln r_{80}$, so, as for [the spectra of Section 11.2](spray-drops.md#theory-11.2.2-p22),

<a id="theory-11.3.3-eq1"></a>
[Equation 11.3.3.1](#theory-11.3.3-eq1)

$$
\frac{dF_\text{eff}}{d\log_{10}r_{80}}
=r_{80}\,\ln 10\;\frac{dF_\text{eff}}{dr_{80}} .
$$

<a id="theory-11.3.3-p9"></a>
At a wind of 10 m s⁻¹ and $r_{80}=10$ µm, the first form gives 35.881 m⁻² s⁻¹ per µm. Multiply this value by $10\times2.303$ to get 826 per decade. The second form gives 793. What looked like a disagreement by a factor of 22 was the axis. For a third estimate, take a function that Lewis and Schwartz based on the *steady dry deposition* method. This method combines measured concentrations with a modeled deposition velocity and takes $v_\text{d}c$ as the effective flux. The review lists the function as an effective flux per area of sea, $800\,U_{10}^{2.5}r_{80}^{-2.5}$ per decade with $U_{10}$ the wind at 10 m in m s⁻¹, uncertain by a factor of 4 either way [[1]](#leeuw "de Leeuw et al. (2011) · Appendix A, paragraphs 154 and 157, p. 34 · Effective source function of Lewis and Schwartz (2004), its range and its uncertainty.").

<a id="theory-11.3.3-p19"></a>
Each Smith form adds two *modes*, $A\exp[-b\ln^2(r_{80}/r_\text{m})]$, with amplitude $A$, shape factor $b$ and mode center $r_\text{m}$.

| Smith form and mode | $A$ (m⁻² s⁻¹ per unit shown) | $b$ | $r_\text{m}$ (µm) |
| --- | --- | ---: | ---: |
| Per µm, first | $10^{0.0676U_{10}+2.43}$ | 3.1 | 2.1 |
| Per µm, second | $10^{0.959\sqrt{U_{10}}-1.476}$ | 3.3 | 9.2 |
| Per decade, first | $1400\,e^{0.16U_{10}}$ | 3.1 | 2.5 |
| Per decade, second | $0.76\,e^{2.2\sqrt{U_{10}}}$ | 3.3 | 11 |

<a id="theory-11.3.3-p21"></a>
Two modes need not make two maxima. At 10 m s⁻¹ the sum per µm has only one, near 2.1 µm, and its second mode is a shoulder. Converted to a decade, the same flux has two, near 2.5 and 10.5 µm.

<a id="theory-11.3.3-p22"></a>
The code puts all three estimates in m⁻² s⁻¹ per decade. Compare the two Smith columns to check the conversion. Then ask whether the Lewis and Schwartz estimate lies within a factor of four of both, and whether a match would be independent evidence.

```python
from math import exp, log, sqrt


def mode(radius, center, width):
    return exp(-width * log(radius / center) ** 2)


wind = 10.0  # m/s at 10 m
print("radius (um)   Smith converted   Smith per decade   Lewis and Schwartz")
for radius in (3, 10, 20):  # micrometers at 80% relative humidity
    per_um = (
        10 ** (0.0676 * wind + 2.43) * mode(radius, 2.1, 3.1)
        + 10 ** (0.959 * sqrt(wind) - 1.476) * mode(radius, 9.2, 3.3)
    )
    converted = radius * log(10) * per_um
    per_decade = (
        1400 * exp(0.16 * wind) * mode(radius, 2.5, 3.1)
        + 0.76 * exp(2.2 * sqrt(wind)) * mode(radius, 11, 3.3)
    )
    dry_deposition = 800 * (wind / radius) ** 2.5
    print(f"{radius:11} {converted:17.1f} {per_decade:18.1f} {dry_deposition:20.1f}")
```

```text
radius (um)   Smith converted   Smith per decade   Lewis and Schwartz
          3            5947.7             6258.3              16228.8
         10             826.2              792.7                800.0
         20             226.8              245.5                141.4
```

<a id="theory-11.3.3-p10"></a>
The near match at 10 µm, 793 against 800, is not independent proof. Smith’s function rests on the steady dry deposition method too [[1]](#leeuw "de Leeuw et al. (2011) · paragraphs 26–27 and 29–30, pp. 6–7, and paragraphs 156–157, p. 34 · Steady dry deposition method, its useful range of about 3 to 25 µm, and its use in both functions."). The Lewis and Schwartz estimate also shares the units, wind speed, area basis and nominal flux type, and both Smith estimates fall within its factor-of-four uncertainty at each radius. That comparison alone cannot establish a common reference height.

<a id="theory-11.3.3-p23"></a>
The two Smith columns are one function, so they check our conversion and say nothing new about the sea. At these three radii they agree to about 8%, which fits rounding in the printed constants. The review gives Smith’s range as $r_{80}$ of 1 to 25 µm and winds below 34 m s⁻¹, with poor accuracy at about 3 µm and below. For Lewis and Schwartz it gives 3 to 25 µm and 5 to 20 m s⁻¹ [[1]](#leeuw "de Leeuw et al. (2011) · Appendix A, paragraphs 156–157, p. 34 · Size and wind ranges of the two functions."). The 3 µm row sits at the edge of both usable ranges.

<a id="theory-11.3.3-p11"></a>
What error could the two functions share? Return to our two size classes, where $F_\text{eff}$ is again the flux of one class. By [Equation 11.3.2.1](#theory-11.3.2-eq1), taking $v_\text{d}c$ as the effective flux works in a steady layer only at zero net flux. In our coarse class it would give 500 instead of 400, or 25% too much. In the fine class, which lies below the method’s range of about 3 to 25 µm in $r_{80}$, it would give 3,000 instead of 9,900. In a changing layer the net flux and the rate of change of the old inventory must sum to zero.

<a id="theory-11.3.3-p12"></a>
What if one function describes only whitecap spray? The whitecap function of Monahan and colleagues, from 1986, describes the release and not the effective flux. The review prints it per area of sea, with the white fraction already inside [[1]](#leeuw "de Leeuw et al. (2011) · paragraph 49, p. 10, and paragraphs 160–161, p. 34 · Source function of Monahan et al. (1986) as an interfacial flux that includes the white fraction."). Multiplying this printed function by $W$ would be the double count [we met at the start](#theory-11.3.1-p17). At 10 m s⁻¹, where the [wind-only law](wave-breaking.md#theory-11.1.1-p2) gives 0.99% white, it makes the flux 100 times too small. The function covers $r_{80}$ of 0.8 to 8 µm, so only the 3 µm row overlaps. The review treats release and effective flux as nearly equal up to about 10 µm. This is a looser approximation than the [size ranges given earlier](#theory-11.3.1-p7), where return losses can already matter above 1 µm. Even an exact $q$ for the whitecap source would leave out drops torn off by the wind.

### Which flux does a model need?

<a id="theory-11.3.3-p13"></a>
A model that removes particles by deposition needs a source that has not had deposition taken out already. Here is the coarse class, whose true net flux at 10 m is −100, in a model that holds the coarse concentration at 20,000 m⁻³ and removes $v_\text{d}c=500$.

| Flux supplied | Net flux in the model | What went wrong |
| --- | ---: | --- |
| Effective, 400 | −100 | Nothing |
| Release, 1,000 | +500 | Immediate return left out, wrong sign |
| Net, −100 | −600 | Deposition counted twice |

<a id="theory-11.3.3-p14"></a>
The effective flux and the deposition velocity must refer to the same height. A model that resolves the air below 10 m could start from the release instead, and would then have to calculate the return itself.

### Matching sizes in fresher water

<a id="theory-11.3.3-p15"></a>
The model also needs a size class. Will the same dry class track the same drops if the water is fresher? Keep the wind and change the salinity from 35 to 7 g kg⁻¹, as in Baltic water. Follow drops of one formation size, the size that dries to 6 µm in ocean water. At nearly equal solution densities, each fresher drop holds about [a fifth of the salt](spray-drops.md#theory-11.2.2-p15) and dries to 0.58 of that radius, 3.5 µm. The two drops start equally large. After evaporation to equilibrium at 80% relative humidity, salt particles of the same composition have the [same growth factor](spray-drops.md#theory-11.2.3-p2) relative to their dry radii. The fresher drop then has about 0.58 of the other drop’s wet radius. Matching dry radii instead would select different formation sizes.

<a id="theory-11.3.3-p16"></a>
Suppose the sea released the same number of these drops, into the same air. Even without a new settling speed we know that $q$ cannot exceed 1. The effective salt flux would therefore be at most $0.20\times1/0.400$, or half of what it was. If the smaller wet drops settle more slowly and surface uptake does not increase, our model predicts more first arrivals. For example, if $q$ rises from 0.400 to 0.600, 50% more particles reach 10 m with only 30% of the original salt flux. Holding the release fixed matters. Salinity also [changes the bubbles](spray-drops.md#theory-11.2.3-p4), so the number released need not stay the same, and we cannot say from this alone which way a whole sea would go.

### Back to 10 meters

<a id="theory-11.3.3-p17"></a>
How much of a release passes a measurement height? In our example, 99% of the fine particles and 40% of the coarse ones pass 10 m. Those shares were chosen, not measured, and at sea they change with size, height, mixing and the state of the drops. What we can take to a real record is the bookkeeping. It holds for a uniform layer. When the wind shifts, when air comes from land, when rain falls or when spray enters through the sides, more terms are needed.

> The effective flux counts each released particle once, when it first reaches a stated height. With zero mean vertical wind, start from the turbulent flux estimated by eddy covariance or a concentration gradient. Add $(v_\text{d}-v_\text{s})c$ and the rate of change of the old inventory below the plane. A net flux that is zero or downward does not mean that the sea has stopped emitting. Do each size class separately, because number and salt can move in opposite directions. Compare two source functions only when they describe the same flux, height, area, size and processes, and treat deposition in the same way.

<a id="theory-11.3.3-p18"></a>
We now know how to count the particles that a sea sends into the air above 10 m. At a coastal station, [why can’t we subtract that flux from a count per volume of air](../transportation/ship-plumes.md#theory-20.4.2-p9) to isolate a ship plume? If the number that can form cloud drops changes, [can sea spray alone take the credit?](marine-precursors.md#theory-11.4-p1)

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="leeuw"></a>
[1] Gerrit de Leeuw, Edgar L. Andreas, Magdalena D. Anguelova, C. W. Fairall, Ernie R. Lewis, Colin O’Dowd, Michael Schulz and Stephen E. Schwartz (2011). “Production flux of sea spray aerosol.” *Reviews of Geophysics* 49, RG2001. [doi:10.1029/2010RG000349](https://doi.org/10.1029/2010RG000349). Paragraphs 16 and 17, p. 5, paragraphs 26–27 and 29–30, pp. 6–7, Eq. 6 and paragraphs 35–36, p. 8, paragraph 49, p. 10, and Appendix A, paragraphs 154, 156–157 and 160–161, p. 34. The functions of Monahan and colleagues (1986), Smith and colleagues (1993) and Lewis and Schwartz (2004) are used here as printed there. Return to [the definition of the effective flux](#theory-11.3.1-p3), [its size ranges](#theory-11.3.1-p7), [the settling correction](#theory-11.3.2-p13), [the limit of the gradient method](#theory-11.3.3-p20), [the size and wind ranges](#theory-11.3.3-p23), [the function per decade](#theory-11.3.3-p8), [the function of Lewis and Schwartz](#theory-11.3.3-p9), [the dry deposition method](#theory-11.3.3-p10) or [the whitecap function](#theory-11.3.3-p12).

<a id="grythe"></a>
[2] H. Grythe, J. Ström, R. Krejci, P. Quinn and A. Stohl (2014). “A review of sea-spray aerosol source functions using a large global set of sea salt aerosol concentration measurements.” *Atmospheric Chemistry and Physics* 14, 1277–1297. [doi:10.5194/acp-14-1277-2014](https://doi.org/10.5194/acp-14-1277-2014). Section 2, p. 1278, and Eq. A10, p. 1294. Return to [the meaning of a source function](#theory-11.3.3-p1) or [the function per micrometer](#theory-11.3.3-p8).

<a id="baltic"></a>
[3] Piotr Markuszewski, E. Douglas Nilsson, Julika Zinke, E. Monica Mårtensson, Matthew Salter, Przemysław Makuch, Małgorzata Kitowska, Iwona Niedźwiecka-Wróbel, Violetta Drozdowska, Dominik Lis, Tomasz Petelski, Luca Ferrero and Jacek Piskozub (2024). “Multi-year gradient measurements of sea spray fluxes over the Baltic Sea and the North Atlantic Ocean.” *Atmospheric Chemistry and Physics* 24, 11227–11253. [doi:10.5194/acp-24-11227-2024](https://doi.org/10.5194/acp-24-11227-2024). Fig. 1 and sections 2.2 and 2.3, p. 11232, section 2.5, p. 11233, section 3.2.6, p. 11239, and Appendix C, p. 11246. Return to [the measurement](#theory-11.3.3-p3), [the deposition model](#theory-11.3.3-p4), [stability](#theory-11.3.3-p5) or [the selection of data](#theory-11.3.3-p6).

<a id="zinke"></a>
[4] Julika Zinke, Ernst Douglas Nilsson, Piotr Markuszewski, Paul Zieger, Eva Monica Mårtensson, Anna Rutgersson, Erik Nilsson and Matthew Edward Salter (2024). “Sea spray emissions from the Baltic Sea: Comparison of aerosol eddy covariance fluxes and chamber-simulated sea spray emissions.” *Atmospheric Chemistry and Physics* 24, 1895–1918. [doi:10.5194/acp-24-1895-2024](https://doi.org/10.5194/acp-24-1895-2024). Pp. 1898, 1900, 1902 and 1903. [Return to the size of deposition](#theory-11.3.3-p7).
