---
theorySection: true
theorySymbols:
  W: local-white-area-fraction@theory-11.1.1-p1
  U: local-ten-meter-wind-speed@theory-11.1.1-p1
  u: local-friction-velocity@theory-11.1.1-p6
  ν: local-kinematic-viscosity@theory-11.1.1-p26
  c: local-wave-crest-speed@theory-11.1.1-p4
  g: local-gravitational-acceleration@theory-11.1.1-p4
  T: local-peak-wave-period@theory-11.1.1-p4
  π: local-circle-constant@theory-11.1.1-p4
  β: local-wave-age@theory-11.1.1-p5
  C: local-drag-coefficient@theory-11.1.1-p6
  E: local-wave-energy-per-area@theory-11.1.1-p7
  ρ: local-fluid-density@theory-11.1.1-p6
  H: local-significant-wave-height@theory-11.1.1-p7
  S: local-wind-input@theory-11.1.1-p8
  D: local-wave-energy-dissipation@theory-11.1.1-p8
  t: local-elapsed-time@theory-11.1.1-p8
  x: local-fetch@theory-11.1.1-p8
  τ: local-area-time@theory-11.1.1-p19
  k: local-wavenumber@theory-11.1.1-p10
  ω: local-angular-frequency@theory-11.1.1-p10
  X: local-scaled-fetch@theory-11.1.1-p12
  κ: local-von-karman-constant@theory-11.1.1-p33
  z: local-height-above-sea@theory-11.1.1-p33
  α: local-charnock-parameter@theory-11.1.1-p33
  Λ: local-breaking-crest-length-distribution@theory-11.1.1-p19
  b: local-breaking-strength@theory-11.1.1-p19
  L: local-crest-length-per-area@theory-11.1.1-p22
  P: local-white-area-creation-rate@theory-11.1.2-p2
  A: local-area-of-one-whitecap@theory-11.1.2-p6
  i: local-whitecap-index@theory-11.1.2-p6
  F: local-surface-number-flux@theory-11.1.2-p17
  f: local-source-per-white-area@theory-11.1.2-p17
  j: local-white-area-type@theory-11.1.2-p17
  y: local-particle-yield@theory-11.1.2-p35
description: Find out why one wind speed can whiten different shares of the sea, then separate breaking crests from lingering foam and match the white area to a spray source.
---

# 11.1 Wave breaking and active source area

<a id="theory-11.1"></a>
<a id="theory-11.1-fig1"></a>
![Two patches of sea seen from above, both under a 10 meter per second wind. After the wind had been rising, 0.60 percent of the surface is white. After it had been falling, 1.01 percent is white. The rising-wind patch is drawn with three whitecaps and the falling-wind patch with four, whose foam trails are longer. A line below asks whether the cause is more breaking or longer-lived foam, and answers that the total cannot say. White areas are drawn ten times too large.](../../images/wave-breaking/toc.svg)

<a id="theory-11.1-p1"></a>
Can the same wind drive different amounts of white water? In one set of ship images from the North Atlantic, fits at a wind of 10 m s⁻¹ give 0.60% of the sea surface white when the wind had been rising and 1.01% when it had been falling. The white area differed by a factor of 1.7, so wind speed alone does not fix it. The sea offers two candidate reasons, the recent history of its waves and the life of its foam. The wind sets how fast energy arrives, but waves store that energy for minutes to hours and release it by breaking. Each breaking crest then leaves foam that lasts for seconds, and how long depends on the breaker and on what is in the water. Apart from the sea itself, the number also depends on what the camera counts as white. Published fits even disagree on whether a sea is whiter at a higher *wave age*, when its waves travel faster relative to the wind. The amount of white water matters because bubbles bursting in it release particles. To estimate how many, take a source, the number released each second per white area, and multiply it by the sea’s white area of the same kind. That kind may be breaking crests, the foam they leave, or both. The sea’s patches must also have the same *area-time*, a measure of how long they stay white, as the patches the source was measured on. White area that matches a source in both ways is its *active source area*, which need not be only the area that is breaking.

## Knowledge graph

<a id="theory-11.1-fig2"></a>
<img src="../../images/wave-breaking/graph.svg" width="360" alt="Concept map of what sets the white fraction of the sea. A 10 meter per second wind builds waves. Their stored energy divided by the loss rate is about 14 minutes for a young sea and 2 hours for a developed one, so waves can keep feeding breaking crests after the wind drops. At equal breaking strength, slower crests can sweep more area per joule. A breaking crest leaves foam, which decays in seconds. Surfactant tripled its life in a lab test, and a crossed link says wind alone cannot set foam life. Crests make white area and foam keeps it white. The large central panel says white fraction equals rate made times time white. In a block with 0.2 percent of the sea turning white each second, 1 second of active crest gives 0.2 percent and 4 seconds of foam give 0.8 percent. Four more seconds of foam raise the total from 1.0 to 1.8 percent at the same wind and breaking. A camera threshold sets what counts, merging active crests and bright foam into one number. The white fraction scales the average spray source, which must match the kind of white area and its time white.">

<a id="theory-11.1-p2"></a>
Follow the arrows from the wind. It builds waves, the waves store its energy, and they lose that energy at breaking crests. A breaking crest traps air and turns white, and leaves foam behind, which fades. We call the white patch a *whitecap* for its whole life, from the breaking crest to the last of its foam. The central block combines the two steps. Its height is the rate at which white area is made, its width is how long that area stays white, and the block’s area is the white fraction. Longer-lived foam therefore makes the sea whiter without any more breaking. The crossed link is a warning that wind alone does not set how long foam lasts. The breaking wave and the water both do. In the bottom row, the camera’s brightness threshold decides which white water is counted, and the average particle source must be matched to that white area, both in its kind and in how long it stays white. The waves were built by the wind of the past hours, so how much of that past does a wave field carry?

<a id="theory-11.1.1"></a>
## 11.1.1 Wave age and dissipation

<a id="theory-11.1.1-p1"></a>
To see whether the past matters, start with a rule that ignores it. The *white fraction* $W$ is the area of sea surface that is white in an image divided by the whole area viewed. It is a pure number. Equations use the fraction, and we quote values in percent. Papers often call it whitecap coverage. The wind speed $U_{10}$, in m s⁻¹, is measured or adjusted to 10 m above the sea. A widely used fit by Monahan and O’Muircheartaigh, as quoted by Albert and colleagues [[1]](#albert "Albert et al. (2016) · p. 13727, Eq. 3 and following text · The 1980 wind-only law and the data behind it."), is

<a id="theory-11.1.1-eq1"></a>
[Equation 11.1.1.1](#theory-11.1.1-eq1)

$$
W=3.84\times10^{-6}\,U_{10}^{3.41} .
$$

<a id="theory-11.1.1-p2"></a>
The coefficient applies when $U_{10}$ is a number in m s⁻¹. At 10 m s⁻¹ the law gives $W=0.0099$, or 0.99%, and at 5 m s⁻¹ it gives 0.093%. Doubling the wind multiplies the white area by $2^{3.41}=10.6$. Most of the data behind the law were taken in winds up to 12 m s⁻¹, with only a tenth of the points reaching up to 17 m s⁻¹, over water at 17 to 31 °C [[1]](#albert "Albert et al. (2016) · p. 13727, text around Eq. 3 · Wind and temperature range of the data."). Within that range the law still allows only one answer at each wind speed. Is there only one?

<a id="theory-11.1.1-p3"></a>
Callaghan and colleagues photographed the North Atlantic from a ship, averaged the white fraction over half-hour periods, and sorted the averages by whether the wind had risen or fallen over the previous 2.5 hours [[2]](#callaghan "Callaghan et al. (2008) · pp. 2–3, Eqs. 3 and 4 and Fig. 2 · White fraction for rising and falling wind."). In percent, their fits are $5.66\times10^{-4}(U_{10}+0.20)^3$ for rising wind and $5.86\times10^{-4}(U_{10}+2.00)^3$ for falling wind. At 10 m s⁻¹ they give 0.60% and 1.01%. Both fits start at 9.25 m s⁻¹. Below about that speed the authors saw no clear effect of wind history. [Figure 11.1.1.1a](#theory-11.1.1-fig1) draws these fits beside the wind-only law.

### How old is a wave field?

<a id="theory-11.1.1-p4"></a>
The wind history points to the waves, so we need a way to describe their state. In a steady wind, waves grow longer, taller and faster with time and with *fetch*, the distance of open water the wind has blown across. A crest travels at the *phase speed* $c$, in m s⁻¹. We assume *deep water*, deeper than about half a wavelength, where longer waves travel faster. A real sea is a mixture of waves of many periods. Its *spectrum* is the way the energy is shared among them, and its *peak* is the period with the most energy, the *peak period* $T_\text{p}$, in s. We write $c$ for the speed of any crest and $c_\text{p}$ for the speed of crests at the peak. With gravitational acceleration $g=9.81$ m s⁻² and $\pi$ the circle constant, the crests at the peak travel at

<a id="theory-11.1.1-eq2"></a>
[Equation 11.1.1.2](#theory-11.1.1-eq2)

$$
c_\text{p}=\frac{gT_\text{p}}{2\pi},\qquad
\beta=\frac{c_\text{p}}{U_{10}} .
$$

<a id="theory-11.1.1-p5"></a>
The ratio $\beta$ is the *wave age*, a pure number. In a *young* sea the crests travel much slower than the wind, and the waves are still growing. In a *fully developed* sea they have stopped growing at that wind. The spectrum that Pierson and Moskowitz fitted to such seas puts this near $\beta=1.2$, once their wind, measured at 19.5 m, is converted to 10 m [[3]](#pierson "Pierson & Moskowitz (1964) · p. 5186, Eq. 12, and pp. 5188–5189 for the 19.5 m wind height · Peak and energy of a fully developed spectrum. The conversion to 10 m is ours."). Wave age is not a time, and it does not say how long the wind has blown.

<a id="theory-11.1.1-p6"></a>
That conversion needs the drag of the wind on the sea, and so do several formulas below. The drag force per area is written $\rho_\text{a}u_*^2$, where $\rho_\text{a}$ is the density of air and $u_*$ is the [*friction velocity*](../dynamics/boundary-layer.md#theory-7.2.2-p16) of the air, in m s⁻¹. The *drag coefficient* $C_\text{D}$ links it to the wind through $u_*=\sqrt{C_\text{D}}\,U_{10}$. With the sea roughness of COARE, a widely used method for estimating the exchange of heat and momentum between air and sea, $C_\text{D}$ is about $1.3\times10^{-3}$ at 10 m s⁻¹ [[4]](#fairall "Fairall et al. (2003) · p. 577 · Charnock parameter of 0.011 at 10 m/s. The drag coefficient is our solution of the neutral log profile."), so $u_*$ is about 0.36 m s⁻¹. Another wind needs its own value, which [the last derivation of this subsection](#theory-11.1.1-p33) finds.

### Where does the wind’s energy go?

<a id="theory-11.1.1-p7"></a>
A wave field holds energy as raised water and as moving water. Let $E$ be this energy per area of sea, in J m⁻². It depends on the *significant wave height* $H_\text{s}$, in m, which is close to the average height of the highest third of the waves and is defined as four times the standard deviation of the surface height. With $\rho_\text{w}=1025$ kg m⁻³ for seawater,

<a id="theory-11.1.1-eq3"></a>
[Equation 11.1.1.3](#theory-11.1.1-eq3)

$$
E=\frac{\rho_\text{w}\,g\,H_\text{s}^2}{16} .
$$

<a id="theory-11.1.1-p8"></a>
The energy changes when the wind supplies more than breaking removes. Let $S$ be the energy the wind gives the waves and $D$ the energy they lose, the *dissipation*, each per area of sea and per time, in W m⁻². Let $t$ be time and $x$ the fetch. Energy travels with the wave groups at the *group speed* $c_\text{g}$, which is half the phase speed in deep water. The budget is

<a id="theory-11.1.1-eq4"></a>
[Equation 11.1.1.4](#theory-11.1.1-eq4)

$$
\frac{\partial E}{\partial t}+\frac{\partial (c_\text{g}E)}{\partial x}=S-D .
$$

<a id="theory-11.1.1-p9"></a>
The left side is growth, in time and along the fetch. We leave out currents, the sea floor and waves that arrive from elsewhere. Waves also pass energy among themselves, but that moves it between wavelengths and leaves the total unchanged. How large is growth beside dissipation? Compare two seas under the same 10 m s⁻¹ wind. One is young, with $\beta=0.6$ in a steady wind blowing off a coast. The other is fully developed, with $\beta=1.2$. The height of the young sea, 0.81 m, comes from fetch laws fitted to growing seas. The height of the developed sea, 2.40 m, comes from the spectrum fitted to fully developed seas.

| At $U_{10}=10$ m s⁻¹ | Young | Developed |
| --- | ---: | ---: |
| Wave age, $\beta$ | 0.6 | 1.2 |
| Peak phase speed (m s⁻¹) | 6 | 12 |
| Peak period (s) | 3.84 | 7.69 |
| Significant wave height (m) | 0.81 | 2.40 |
| Wave energy, $E$ (J m⁻²) | 415 | 3,620 |
| Growth along the fetch (W m⁻²) | 0.07 | 0 |

<details class="theory-proof">
<summary>Show full derivation · Speed, energy and growth of the two seas</summary>

<a id="theory-11.1.1-p10"></a>
**Speeds.** A small deep-water wave with wavenumber $k$, in rad m⁻¹, and angular frequency $\omega=2\pi/T$, in rad s⁻¹, obeys $\omega^2=gk$. Crests move at $\omega/k$ and energy at $d\omega/dk$.

<a id="theory-11.1.1-eq5" tabindex="-1"></a>
[Equation 11.1.1.5](#theory-11.1.1-eq5) · Phase and group speed in deep water

$$
\begin{aligned}
c&=\frac{\omega}{k}=\frac{g}{\omega}=\frac{gT}{2\pi}, \\[4pt]
c_\text{g}&=\frac{d\omega}{dk}=\frac{g}{2\omega}=\frac{c}{2} .
\end{aligned}
$$

<a id="theory-11.1.1-p11"></a>
**Energy.** Raising the surface by a height with variance $m_0$, in m², stores $\tfrac12\rho_\text{w}gm_0$ of potential energy per area. A small deep-water wave has as much kinetic energy, so $E=\rho_\text{w}gm_0$. By definition $H_\text{s}=4\sqrt{m_0}$, which gives $m_0=H_\text{s}^2/16$ and [Equation 11.1.1.3](#theory-11.1.1-eq3).

<a id="theory-11.1.1-p12"></a>
**The young sea.** Off the North Sea coast, the JONSWAP experiment fitted wave growth to the scaled fetch $X=gx/U_{10}^2$, a pure number [[5]](#jonswap "Hasselmann et al. (1973) · pp. 37–38, Eqs. 2.4.3 and 2.4.7 · Peak frequency and wave variance against scaled fetch.").

<a id="theory-11.1.1-eq6" tabindex="-1"></a>
[Equation 11.1.1.6](#theory-11.1.1-eq6) · Fetch laws for peak period and energy

$$
\begin{aligned}
\frac{U_{10}}{gT_\text{p}}&=3.5\,X^{-0.33}, \\[4pt]
\frac{g\,E}{\rho_\text{w}U_{10}^4}&=1.6\times10^{-7}\,X .
\end{aligned}
$$

<a id="theory-11.1.1-p13"></a>
By [Equation 11.1.1.2](#theory-11.1.1-eq2) the left side of the first line is $1/(2\pi\beta)$. For $\beta=0.6$ it gives $X=2{,}484$, a fetch of 25.3 km. The second line gives $E=415$ J m⁻² and $H_\text{s}=0.81$ m. Energy grows in proportion to fetch. By the first line, group speed grows as the 0.33 power of fetch, so $\partial(c_\text{g}E)/\partial x=1.33\,c_\text{g}E/x$. With $c_\text{g}=3$ m s⁻¹ at the peak, growth takes $1.33\times3\times415/25{,}300=0.065$ W m⁻².

<a id="theory-11.1.1-p14"></a>
**The developed sea.** The Pierson–Moskowitz spectrum has its peak at $c_\text{p}=1.14$ times the wind at 19.5 m, and $m_0=2.74\times10^{-3}$ times that wind to the fourth power, divided by $g^2$. A logarithmic wind profile with the [drag coefficient](#theory-11.1.1-p6) $1.3\times10^{-3}$ makes the wind at 19.5 m 1.06 times $U_{10}$. The results are $\beta=1.21$ and $H_\text{s}=0.0240\,U_{10}^2$, in m for $U_{10}$ in m s⁻¹. We use 1.2 and 2.40 m. Growth is zero by definition.

</details>

<a id="theory-11.1.1-p15"></a>
Dissipation is harder to pin down than stored energy. We use 0.5 W m⁻², because published estimates for these seas run from about 0.3 to 0.7. For wind-wave events longer than one hour, Hwang and Sletten give $3.7$ to $5.7\times10^{-4}$ times $\rho_\text{a}U_{10}^3$ [[6]](#hwang "Hwang & Sletten (2008) · abstract · Range of the dissipation coefficient for wind-wave events longer than one hour."). That is 0.44 to 0.68 W m⁻² for air of 1.2 kg m⁻³. A correction to that paper was published later, so we use its range only for the order of magnitude. Zhao and Toba give $D=2.36\times10^{-3}\rho_\text{w}u_*^3\ln(c_\text{p}/u_*)$ when a constant of order one is set to 1 [[7]](#zhao "Zhao & Toba (2001) · p. 605, Eq. 11 · Total dissipation from the friction velocity of the air and wave age. We set the constant r to 1."), which yields 0.32 W m⁻² for our young sea and 0.40 W m⁻² for the developed one. The methods differ by more than the seas do, so we cannot say which sea dissipates more.

<a id="theory-11.1.1-p32"></a>
Growth is small beside any of these values. The wind supplies growth and dissipation together, so in the young sea growth takes $0.065/(0.065+0.5)$, or 12%, of the supply. With the lower dissipation of 0.32 it takes 17%. Both seas lose most of what they receive.

### How long does the sea remember?

<a id="theory-11.1.1-p16"></a>
The two seas lose energy at similar rates, but the developed one stores almost nine times as much. Divide the store by the loss to get a time,

<a id="theory-11.1.1-eq7"></a>
[Equation 11.1.1.7](#theory-11.1.1-eq7)

$$
\tau_\text{wave}=\frac{E}{D} .
$$

<a id="theory-11.1.1-p17"></a>
At 0.5 W m⁻² this is about 14 minutes for the young sea and 2 hours for the developed one. If the wind stopped supplying energy, breaking at the old rate would empty the store in that time. Real breaking weakens as the waves shrink, and long waves can leave as *swell*, waves that have outrun or outlived the wind that made them. The ratio is therefore a scale and not a decay law.

<a id="theory-11.1.1-p30"></a>
This store may help to explain why a falling wind leaves a whiter sea. The waves at 10 m s⁻¹ were partly built by the stronger wind before it, and they may keep breaking for a while. The 2.5 hours used to sort the observations is of the same order as the developed sea’s time. Callaghan and colleagues inferred the state of the waves from the wind and did not measure it, so this explanation fits their result without proving it.

<a id="theory-11.1.1-p35"></a>
A drop in the wind also raises the wave age, because the waves keep their speed while $U_{10}$ falls. A sea developed at 14 m s⁻¹ has crests moving at $1.2\times14=16.8$ m s⁻¹. Once the wind is 10 m s⁻¹, its wave age is about 1.7. How long can its store last? At a fixed wave age, height grows as $U_{10}^2$ and the loss rate as $U_{10}^3$. The sea is therefore $2.40\times1.4^2=4.70$ m high and stores 13,900 J m⁻². At the loss rate of the old wind, $0.5\times1.4^3=1.37$ W m⁻², that lasts 2.8 hours. At our 0.5 W m⁻² for 10 m s⁻¹ it lasts 7.7 hours. Neither is a limit. Weakening breaking stretches the time, and energy that leaves as swell shortens the breaking here.

<a id="theory-11.1.1-p18"></a>
The code below repeats the period, energy and memory of both seas, starting from their wave ages and heights. Particula has no whitecap or wave-state model at this version, so the example uses plain Python. Before running it, decide what a dissipation of 0.3 W m⁻² would do to the two memory times.

```python
import math

gravity = 9.81  # m s-2
water_density = 1025.0  # kg m-3
wind_speed = 10.0  # m s-1, at 10 m height

# Name, wave age and significant wave height (m), from the table above.
seas = (("young", 0.6, 0.813), ("developed", 1.2, 2.40))
print("sea        period (s)  energy (J/m2)  memory (min) at 0.5, 0.3 W/m2")
for name, wave_age, wave_height in seas:
    peak_period = 2 * math.pi * wave_age * wind_speed / gravity
    energy = water_density * gravity * wave_height**2 / 16
    memory = [energy / dissipation / 60 for dissipation in (0.5, 0.3)]
    print(
        f"{name:9}  {peak_period:10.2f}  {energy:13.0f}"
        f"  {memory[0]:12.0f}  {memory[1]:8.0f}"
    )
```

```text
sea        period (s)  energy (J/m2)  memory (min) at 0.5, 0.3 W/m2
young            3.84            415            14        23
developed        7.69           3620           121       201
```

<a id="theory-11.1.1-p25"></a>
At 0.3 W m⁻² the times become 23 minutes and 3.4 hours. Both grow by two thirds, so the ratio between them stays the same. The heights and the 0.5 W m⁻² belong to a wind of 10 m s⁻¹. At another wind and the same wave ages, rescale both as [above](#theory-11.1.1-p35).

### Does an older sea look whiter?

<a id="theory-11.1.1-p19"></a>
The peak crests of the developed sea travel twice as fast as those of the young one. Does that make it more or less white? Neither follows, and counting the breaking crests shows why. Phillips did so [[8]](#phillips "Phillips (1985) · p. 527, text and Eq. 6.3, and p. 529 · Crest-length distribution, energy loss proportional to the fifth power of crest speed, and white fraction from a persistence time."). Let $\Lambda(c)\,dc$ be the length of breaking crest per area of sea that moves at speeds between $c$ and $c+dc$. Then $\Lambda$ has units of s m⁻². Let $\tau$ be the *area-time*, in s. For a swept patch of fixed size it is simply how long the patch stays white, and [§11.1.2](#theory-11.1.2-p2) extends it to patches that grow and fade. It has nothing to do with the energy time $\tau_\text{wave}$. Let $b$ be a pure number for the strength of breaking. The white fraction and the dissipation weight the same crests differently,

<a id="theory-11.1.1-eq8"></a>
[Equation 11.1.1.8](#theory-11.1.1-eq8)

$$
\begin{aligned}
W&=\int c\,\tau\,\Lambda(c)\,dc, \\[4pt]
D&=\frac{\rho_\text{w}}{g}\int b\,c^5\Lambda(c)\,dc .
\end{aligned}
$$

<a id="theory-11.1.1-p20"></a>
White area is weighted by the first power of crest speed and dissipation by the fifth. Meter for meter, a fast crest loses far more energy, while slow crests can sweep a large area for little energy. Suppose one sea breaks only at 4 m s⁻¹ and another only at 2 m s⁻¹, with equal $D$ and $b$. The slower crests must then sweep $2^4=16$ times the area per second. This is not a comparison of our young and developed seas, because breaking crests need not travel at the peak speed. Slow, short breakers may trap too little air to look white, and $b$ and $\tau$ can change with the waves. The example shows only that dissipation alone does not fix the white area.

<details class="theory-proof">
<summary>Show full derivation · Two weightings of the same crests</summary>

<a id="theory-11.1.1-p21"></a>
A crest of length $\ell$ moving at speed $c$ sweeps the area $\ell c\,dt$ in a time $dt$. Per area of sea, crests with speeds in $dc$ therefore sweep a fraction $c\,\Lambda\,dc$ of the surface each second. If each swept patch stays white for $\tau$, the fraction that is white at any moment is $c\,\tau\,\Lambda\,dc$. Add up all speeds to get the first line of [Equation 11.1.1.8](#theory-11.1.1-eq8). The patches must not overlap, so $W$ must be much smaller than 1.

<a id="theory-11.1.1-p22"></a>
Phillips takes the energy lost per length of crest and per time as $b\rho_\text{w}c^5/g$, in W m⁻¹. Multiply by $\Lambda\,dc$ and add up to get the second line. Now let all crests share one speed $c$, and let the crest length per area be $L$, in m⁻¹. Then $D=b\rho_\text{w}c^5L/g$, which gives the swept fraction per second.

<a id="theory-11.1.1-eq9" tabindex="-1"></a>
[Equation 11.1.1.9](#theory-11.1.1-eq9) · Area swept per second at a given dissipation

$$
cL=\frac{g\,D}{b\,\rho_\text{w}\,c^4} .
$$

<a id="theory-11.1.1-p23"></a>
The product $cL$ falls as the fourth power of speed when $D$ and $b$ are fixed. Halving $c$ multiplies it by 16. Check the units. $gD/(\rho_\text{w}c^4)$ is (m s⁻²)(kg s⁻³)/(kg m⁻³ · m⁴ s⁻⁴) = s⁻¹.

</details>

<a id="theory-11.1.1-p24"></a>
Do observations show that an older sea is whiter? Not consistently. The next table puts our two seas into three published fits, each made to data from many winds and seas. White water is *active* while its crest is still breaking, and the third fit counts only this actively breaking water.

| Fit, at $U_{10}=10$ m s⁻¹ | Young | Developed |
| --- | ---: | ---: |
| Zhao and Toba, wind drag and peak period | 0.44% | 0.95% |
| Brumer and colleagues, wind drag and wave height | 0.59% | 1.24% |
| Kraan and colleagues, wave age, actively breaking crests only | 0.28% | 0.065% |

<a id="theory-11.1.1-p27"></a>
Two fits make the developed sea about twice as white, and the third makes it about a quarter as white. One reason is that they count different white water, so the third does not simply contradict the others. A second reason is its measure of wave age, $c_\text{p}/u_*$, which has the wind in its denominator. In data where the wind varies more than the waves, a strong wind gives both a low wave age and a white sea, and the fit cannot tell the two apart. So wave age alone does not say which sea is whiter.

<details class="theory-proof">
<summary>Show full derivation · The three fits, their ranges and the drag at another wind</summary>

<a id="theory-11.1.1-p26"></a>
The table uses $\omega_\text{p}=2\pi/T_\text{p}$ and the kinematic viscosities of air and water, $\nu_\text{a}=1.5\times10^{-5}$ and $\nu_\text{w}=1.0\times10^{-6}$ m² s⁻¹. The left sides are in percent, and $W_\text{A}$ counts actively breaking crests only. The fits are by Zhao and Toba [[7]](#zhao "Zhao & Toba (2001) · Eq. 32, p. 607, and Fig. 5, p. 608 · White fraction in percent against the breaking-wave parameter, with the viscosity of air."), Brumer and colleagues [[9]](#brumer "Brumer et al. (2017) · Table 4, combined data · White fraction in percent against the wind-sea Reynolds number.") and Kraan and colleagues, whose law we take from Brumer’s table [[9]](#brumer "Brumer et al. (2017) · p. 2232, Table A3 · The active-whitecap law of Kraan et al. (1996), as tabulated there."). The first line below holds for $10^2<u_*^2/(\nu_\text{a}\omega_\text{p})<10^5$, the second for $1.25\times10^5<u_*H_\text{s}/\nu_\text{w}<4.29\times10^6$, and the third for $c_\text{p}/u_*$ from 11 to 34. Both seas lie inside all three ranges, but the developed one, at $c_\text{p}/u_*=33$, is near the last limit. The height $H_\text{s}$ in the second fit is that of the *wind sea* alone, the waves the local wind is driving. That fit explains only about a third of the variation in its data ($r^2=0.35$).

<a id="theory-11.1.1-eq10" tabindex="-1"></a>
[Equation 11.1.1.10](#theory-11.1.1-eq10) · White fraction from wind drag and waves

$$
\begin{aligned}
100\,W&=3.88\times10^{-5}\left(\frac{u_*^2}{\nu_\text{a}\,\omega_\text{p}}\right)^{1.09}, \\[4pt]
100\,W&=9.91\times10^{-5}\left(\frac{u_*H_\text{s}}{\nu_\text{w}}\right)^{0.69}, \\[4pt]
100\,W_\text{A}&=96\left(\frac{c_\text{p}}{u_*}\right)^{-2.08} .
\end{aligned}
$$

<a id="theory-11.1.1-p33"></a>
**Drag at another wind.** Suppose heating or cooling of the air by the sea is too weak to matter, a *neutral* profile. Then wind speed grows with the logarithm of the height $z$ above the sea, starting from the *roughness length* $z_0$. The first line below gives the drag coefficient at $z=10$ m, with the von Kármán constant $\kappa=0.4$. In the second line, the roughness has one part from the waves, set by the *Charnock parameter* $\alpha$, a pure number, and one from the viscosity of the air [[4]](#fairall "Fairall et al. (2003) · Eq. 6 and p. 577 · Roughness length of the sea surface and the Charnock parameter against wind speed.").

<a id="theory-11.1.1-eq11" tabindex="-1"></a>
[Equation 11.1.1.11](#theory-11.1.1-eq11) · Drag coefficient from the roughness of the sea

$$
\begin{aligned}
C_\text{D}&=\left[\frac{\kappa}{\ln(z/z_0)}\right]^2, \\[4pt]
z_0&=\frac{\alpha u_*^2}{g}+\frac{0.11\,\nu_\text{a}}{u_*} .
\end{aligned}
$$

<a id="theory-11.1.1-p34"></a>
Each line needs the other, because $u_*=\sqrt{C_\text{D}}\,U_{10}$. Start from $u_*=0.036\,U_{10}$, find $z_0$, then $C_\text{D}$, then a new $u_*$, and repeat until the values settle. At 10 m s⁻¹, $\alpha=0.011$ gives $z_0=1.5\times10^{-4}$ m and $C_\text{D}=1.3\times10^{-3}$. Do not keep that $\alpha$ in stronger wind. The same source raises it in a straight line from 0.011 at 10 m s⁻¹ to 0.018 at 18 m s⁻¹. At 15 m s⁻¹ that makes $\alpha=0.0154$, which gives $C_\text{D}=1.7\times10^{-3}$ and $u_*=0.62$ m s⁻¹. Its authors call the behavior above 10 m s⁻¹ controversial, so quote the choice of $\alpha$ with the result.

</details>

<a id="theory-11.1.1-fig1"></a>
<img src="../../images/wave-breaking/plot.svg" width="415" alt="Two panels. Panel a plots white fraction in percent, on a logarithmic axis, against wind speed at 10 meters. A wind-only curve runs from 5 to 17 meters per second and passes through 0.99 percent at 10. Curves for falling and rising wind run from 9.25 to 20 meters per second, with falling above rising throughout, at 1.01 and 0.60 percent at 10. The wind-only curve crosses the falling-wind curve near 10 and lies above it at higher winds. A side strip at 10 meters per second compares a young with a developed sea in three published laws. White fraction rises from 0.44 to 0.95 percent for Zhao and Toba and from 0.59 to 1.24 percent for Brumer and colleagues. It falls from 0.28 to 0.065 percent for Kraan and colleagues, who count actively breaking crests only. Panel b shows two bars for one creation rate. Active area is 0.2 percent in both. Foam is 0.8 percent for an area-time of 4 seconds and 1.6 percent for 8 seconds, for totals of 1.0 and 1.8 percent and active shares of 0.20 and 0.11.">

[**Figure 11.1.1.1.**](#theory-11.1.1-fig1) Two reasons why wind speed does not fix the white fraction. (a) White fraction, on a logarithmic axis, against wind speed. The wind-only law is drawn from 5 to 17 m s⁻¹. The fits for rising and falling wind begin at 9.25 m s⁻¹. They hold up to 23.09 and 21.88 m s⁻¹, but the axis stops at 20. At high wind the wind-only law lies above both, at 3.9% against 2.0% and 2.9% at 15 m s⁻¹. That gap is a difference between data sets and methods, not an effect of wind history. The side strip holds the marks for our young and developed seas, which show the three wave-state fits at 10 m s⁻¹. Two increase. The Kraan fit, for actively breaking crests only, decreases. They count different white water, so they are not a prediction range. (b) Calculated area of active crests and decaying foam for one creation rate, 0.0020 s⁻¹. Raising the area-time of foam from 4 to 8 s adds white area but no breaking. [§11.1.2](#theory-11.1.2) explains this panel. Its inputs are illustrative.

### When does wave age stop working?

<a id="theory-11.1.1-p28"></a>
Suppose the wind is 10 m s⁻¹ and a buoy reports a peak period of 12.8 s. Then $c_\text{p}=20$ m s⁻¹ and $\beta=2$. The present wind cannot have built waves that fast. Unless a stronger wind has only just dropped, they are swell. Whether a wave breaks depends on how steep it is [[10]](#garbe "Garbe et al. (2014) · p. 65, section 2.2.4 · Breaking depends on wave steepness, and wind sea and swell can coexist."), and swell is long and gentle. It adds stored energy without adding much breaking. So do not put swell energy into $E/D$ and expect a long memory of breaking or a whiter sea. Callaghan and colleagues report an earlier result, by Sugihara and co-workers, that swell reduces the white fraction [[2]](#callaghan "Callaghan et al. (2008) · pp. 2–3 · Reports the finding of Sugihara et al. (2007) that swell suppresses whitecap coverage.").

<a id="theory-11.1.1-p31"></a>
First separate the swell from the wind sea, the waves the local wind is still driving. Then use the height and peak period of the wind sea. Do not use the growth laws beyond $\beta$ of about 1.2, a limit that a sea can also pass when [the wind drops](#theory-11.1.1-p35). [Equation 11.1.1.2](#theory-11.1.1-eq2) also needs deep water. Our developed waves are 92 m long, so they need water at least about 46 m deep.

<a id="theory-11.1.1-p29"></a>
Stored wave energy gives the past a way to reach the present, but so far we have treated every white patch alike. The images behind the 1.01% held breaking crests and old foam together. How much of it was breaking?

<a id="theory-11.1.2"></a>
## 11.1.2 Active and decaying whitecaps

<a id="theory-11.1.2-p1"></a>
Watch one whitecap. A crest spills, and the white patch grows to a largest area. Then the crest moves on or stops breaking, and the foam it leaves thins and fades. White water at a breaking crest is called *stage A*, or active. The more diffuse foam left afterwards is *stage B*, or decaying [[11]](#white "Callaghan & White (2009) · section 4 · Stage A and stage B whitecaps, after Monahan and Lu (1990)."). We want the share of the sea in each stage.

<a id="theory-11.1.2-p2"></a>
The number of people in a shop is the number who enter each second times how long each one stays. White area works the same way. Let $P$ be the *creation rate*, the largest areas of all new whitecaps added up, per area of sea and per second, in s⁻¹. The stay needs care, because a patch changes size. Its *area-time* $\tau$, in s, the time we met in [Equation 11.1.1.8](#theory-11.1.1-eq8), is how long the patch would last if it stayed at its largest area and then vanished. Growth contributes $\tau_\text{form}$ and fading $\tau_\text{decay}$, and their sum is $\tau_\text{total}$ [[12]](#monahan "Monahan & Callaghan (2015) · section 5, Eqs. 5–8 · Formation, decay and total whitecap timescales, following Callaghan (2013)."). Write $W_\text{A}$ for the white fraction in stage A and $W_\text{B}$ for that in stage B. In a steady sea,

<a id="theory-11.1.2-eq1"></a>
[Equation 11.1.2.1](#theory-11.1.2-eq1)

$$
\begin{aligned}
W_\text{A}&=P\,\tau_\text{form}, \\[4pt]
W_\text{B}&=P\,\tau_\text{decay}, \\[4pt]
W&=P\,\tau_\text{total}=P\,(\tau_\text{form}+\tau_\text{decay}) .
\end{aligned}
$$

<a id="theory-11.1.2-p3"></a>
An area-time is shorter than the time you would read from a stopwatch. A patch that grows steadily for 2 s and then starts to fade has $\tau_\text{form}=1$ s, because on average it covered half its largest area. For foam that fades exponentially, $\tau_\text{decay}$ equals the time to fall to $1/\mathrm{e}$, or 37%. This is the *e-folding time*. The budget assumes a steady sea, a record much longer than any whitecap’s life, and patches that rarely overlap. In this budget, stage A is the whole growth phase, and $W_\text{A}$ is the area of all growing patches. A growing patch can already hold some foam behind its crest, so the crest area marked in an image can be smaller. The $W_\text{A}$ of Kraan and colleagues in [Equation 11.1.1.10](#theory-11.1.1-eq10) is such a narrower count. Do not divide it by $\tau_\text{form}$ to get $P$.

<a id="theory-11.1.2-p4"></a>
Choose round numbers to see how the budget works. Let $P=0.0020$ s⁻¹, so that each second new whitecaps cover 0.20% of the sea at their peaks. Take $\tau_\text{form}=1$ s and $\tau_\text{decay}=4$ s. Then 0.20% of the sea is active and 0.80% is fading foam. The total, 1.0%, is close to the falling-wind value, but it comes from our choice of inputs. Only a fifth of the white area is breaking.

<details class="theory-proof">
<summary>Show full derivation · White area from many short-lived patches</summary>

<a id="theory-11.1.2-p6"></a>
**Average over a record.** Film a sea area $A_\text{sea}$ for a time $\Delta t$ that is long compared with any whitecap’s life. The average white fraction is the area of every patch added up over time, divided by $A_\text{sea}\,\Delta t$. Let whitecap $i$ have area $A_i(t)$, in m², with largest value $A_{i,\text{max}}$. Its area-time $\tau_i$ is defined by the first line below. The second line is the average, and the third defines the creation rate.

<a id="theory-11.1.2-eq2" tabindex="-1"></a>
[Equation 11.1.2.2](#theory-11.1.2-eq2) · Area-times add up to the white fraction

$$
\begin{aligned}
\tau_i&=\frac{1}{A_{i,\text{max}}}\int A_i(t)\,dt, \\[4pt]
W&=\frac{\sum_i A_{i,\text{max}}\,\tau_i}{A_\text{sea}\,\Delta t}, \\[4pt]
P&=\frac{\sum_i A_{i,\text{max}}}{A_\text{sea}\,\Delta t} .
\end{aligned}
$$

<a id="theory-11.1.2-p7"></a>
Divide the second line by the third. The result is $W=P\tau$, where $\tau=\sum_i A_{i,\text{max}}\tau_i/\sum_i A_{i,\text{max}}$ is the average area-time weighted by largest area. Large patches count more. Split each integral at the moment of largest area to separate $\tau_\text{form}$ from $\tau_\text{decay}$ and recover [Equation 11.1.2.1](#theory-11.1.2-eq1). No shape of growth or decay was assumed.

<a id="theory-11.1.2-p8"></a>
**Two shapes.** If the area grows in proportion to time for a duration $t_\text{grow}$, its integral is $A_{i,\text{max}}t_\text{grow}/2$, so $\tau_\text{form}=t_\text{grow}/2$. Kleiss and Melville use the same factor of one half to go from the duration of breaking to the active fraction [[13]](#kinematics "Kleiss & Melville (2010) · Eqs. 15 and 16 and following text · White fraction from persistence time, and active fraction with a factor of 0.5 for uniform growth."). If the area falls as $\exp(-t/\tau_0)$, with $\tau_0$ the e-folding time, its integral is $A_{i,\text{max}}\tau_0$, so $\tau_\text{decay}=\tau_0$.

<a id="theory-11.1.2-p9"></a>
**Link to the crests.** In [Equation 11.1.1.8](#theory-11.1.1-eq8), crests sweep a fraction $\int c\,\Lambda\,dc$ of the sea each second. If only the crests that whiten are counted and all swept area is white at the peak, that integral is $P$.

</details>

### What if the foam lasts longer?

<a id="theory-11.1.2-p10"></a>
Keep the breaking the same and let the foam fade half as fast, so that $\tau_\text{decay}=8$ s. From here on, “8 s foam” means foam with this area-time, not foam that is gone after 8 s on a stopwatch. Before reading on, decide which of the three areas changes.

| Area-time of foam | Active, $W_\text{A}$ | Foam, $W_\text{B}$ | Total, $W$ | $W_\text{A}/W$ |
| --- | ---: | ---: | ---: | ---: |
| 4 s | 0.2% | 0.8% | 1.0% | 0.20 |
| 8 s | 0.2% | 1.6% | 1.8% | 0.11 |

<a id="theory-11.1.2-p11"></a>
[Figure 11.1.1.1b](#theory-11.1.1-fig1) draws these two rows. The sea is 80% whiter with no extra breaking. $P$ cancels from $W_\text{A}/W$, so in this budget the active share depends only on the two area-times. Does real foam last that long? Single whitecaps can, but a mean of 8 s is longer than one coastal site showed. Among 552 whitecaps there, decay times ran from 0.2 to 10.4 s, and averages weighted by area ran from 1.4 to 4.8 s between observing periods [[14]](#decay "Callaghan et al. (2012) · abstract · Decay times of individual whitecaps and area-weighted means."). Both the breaker and the water set the life of foam. In a laboratory channel, it was controlled by the time the *plume*, the cloud of bubbles a breaker carries under the surface, took to lose its bubbles. That time depended on the scale and slope of the breaking wave. Adding a *surfactant*, a substance that collects at bubble surfaces, made foam last about three times as long as in clean seawater [[15]](#surfactant "Callaghan, Deane & Stokes (2013) · abstract · Foam life controlled by plume degassing, which depends on wave scale and slope, and foam persistence with and without Triton X-100 at 204 µg/L.").

<a id="theory-11.1.2-p12"></a>
Now let breaking stop. Suppose foam fades exponentially with an e-folding time $\tau_0$. Once the last crests have finished growing, at $t=0$, no new foam arrives and

<a id="theory-11.1.2-eq3"></a>
[Equation 11.1.2.3](#theory-11.1.2-eq3)

$$
W_\text{B}(t)=W_\text{B}(0)\,\exp(-t/\tau_0) .
$$

<a id="theory-11.1.2-p13"></a>
A common value is $\tau_0=3.53$ s, which Albert and colleagues quote as a constant timescale [[1]](#albert "Albert et al. (2016) · p. 13727, text after Eq. 4 · Constant whitecap decay timescale of 3.53 s in the Monahan source function."). It is an e-folding time from laboratory tank experiments [[12]](#monahan "Monahan & Callaghan (2015) · sections 1 and 2.2 · Exponential decay time of laboratory whitecaps and its origin."). After 5 s, 24% of the foam is left. Even with an e-folding time of 10.4 s, the longest decay time above, only 0.3% is left after a minute. With decay times like these, old foam cannot keep a sea white for hours after the wind drops. Breaking must continue, and the stored wave energy of [§11.1.1](#theory-11.1.1-p17) can supply it. The sea has two memories. Its waves remember for minutes to hours and its foam for seconds.

<a id="theory-11.1.2-p25"></a>
Does a white fraction of 1.01% instead of 0.60% then prove that more crests broke? No. Stored wave energy may have fed more breaking, or each patch may have stayed white longer because the breakers or the water had changed. Either could give the factor of 1.7, since our own change of foam gave 1.8. Nor are the two independent, because larger or steeper breakers can raise both the breaking and [the life of the foam](#theory-11.1.2-p11). The two groups of images may also have differed in swell, in water temperature or in the stability of the air over the sea. And both numbers come from fits through scattered averages, not from paired images of one sea. Wind history does not choose among these causes. That takes the active area, or the area-time of the foam, as well as the total.

### What does the camera count?

<a id="theory-11.1.2-p14"></a>
Our budget knows which water is active. A photograph shows only brightness. Most methods choose a threshold and call every brighter pixel white. In one sample image, halving the threshold raised the white fraction of that image from 3.6% to 25% [[16]](#imagery "Kleiss & Melville (2011) · Fig. 3a and accompanying text · White fraction of one image against brightness threshold."). Automated methods can choose the threshold consistently. But fresh foam can be as bright as a breaking crest, so the method of Callaghan and White returns the total of both stages [[11]](#white "Callaghan & White (2009) · end of section 4 · Similar brightness of the two stages, so the method measures the total."). To isolate the active part, Kleiss and Melville also follow how patches move from image to image [[16]](#imagery "Kleiss & Melville (2011) · definitions of active and old foam coverage, and the kinematic method · Active breaking from image differences.").

<a id="theory-11.1.2-p15"></a>
Satellites face a similar choice. Foam changes the microwave emission of the sea, and a 37 GHz radiometer detects thinner foam than a 10 GHz one. Fits to the two channels give 1.54% and 0.84% at 10 m s⁻¹ [[17]](#salisbury "Salisbury et al. (2013) · paragraphs 39 and 45 and Eq. 10 · Surface emissivity including foam, detectable foam thickness, and white fraction in percent at 37 and 10 GHz."). But a limit on thickness is not a limit on stage.

<a id="theory-11.1.2-p16"></a>
What share of the white area is active in practice? Published shares, $W_\text{A}/W$, come from different definitions of active and of white. Monahan and Lu, as reported by Monahan and Callaghan, found the active area to be typically only slightly more than a tenth of the total [[12]](#monahan "Monahan & Callaghan (2015) · section 4 · Active area relative to decaying or total area, citing Monahan and Lu (1990)."). A pair of fits by Scanlon and Ward, as quoted by Malila and colleagues, gives 0.26 at 8 m s⁻¹ and 0.21 at 15 m s⁻¹ [[18]](#malila "Malila et al. (2022) · section 5.2.2, pp. 15–16 · Total and active fits of Scanlon and Ward (2016). The ratios are our calculation."). Kleiss and Melville counted every patch with an actively breaking edge, and their total above a brightness threshold was on average only 1.5 times that active area [[13]](#kinematics "Kleiss & Melville (2010) · section on whitecap coverage and wind speed · Ratio of thresholded to active coverage. The share is our calculation."). That is a share of about 0.67, but they note that the threshold misses dim old foam, so the share of all white water is smaller. Our 0.20 is a chosen input, not an average of these results. A single share cannot be carried from one method to another, so report the method along with the number. Which of these areas does a particle source need?

### Which white area feeds the air?

<a id="theory-11.1.2-p17"></a>
Bubbles that burst in white water throw droplets into the air. Let $F$ be the [number of particles released per area of sea and per second](../dynamics/surface-reservoirs.md#theory-5.4.2-p1), in m⁻² s⁻¹, averaged over white and dark water. Everything below applies to one range of particle sizes at a time. Suppose a laboratory measures $f$, the number released per *white* area and per second, also in m⁻² s⁻¹. Let the subscript $j$ name the kind of white area that was used, active, decaying or total. Then

<a id="theory-11.1.2-eq4"></a>
[Equation 11.1.2.4](#theory-11.1.2-eq4)

$$
F=W_j\,f_j .
$$

<a id="theory-11.1.2-p18"></a>
Both factors must carry the same subscript, and ocean foam must behave like the laboratory’s. This is the first method, a source per white area.

<a id="theory-11.1.2-p32"></a>
Here $f_j$ must credit the *whole* particle release of a whitecap, from the growing crest to the last bubble, to its white area of kind $j$. A source measured only while a crest is breaking misses what the foam releases later. Then $W_\text{A}f_\text{A}$ is only part of the flux, and the rest must be added.

<a id="theory-11.1.2-p35"></a>
A second method follows one laboratory whitecap until its bubbles are gone. It gives a yield $y$, the number of particles released over the whitecap’s whole life per unit of peak white area, in m⁻². The flux is that yield times the rate at which peak white area is created [[12]](#monahan "Monahan & Callaghan (2015) · section 1, Eq. 1, section 2.2, and sections 4–5 · Discrete whitecap method, the meaning of its timescale, and total white area paired with total lifetime."),

<a id="theory-11.1.2-eq5"></a>
[Equation 11.1.2.5](#theory-11.1.2-eq5)

$$
F=Py=\frac{W_\text{B}}{\tau_\text{decay}}\,y=\frac{W}{\tau_\text{form}+\tau_\text{decay}}\,y .
$$

<a id="theory-11.1.2-p19"></a>
Foam area with foam time, or total area with total time: either pair returns the same $P$. Here the time converts white area into a creation rate. It is not the time over which particles are released, which can continue after the foam has vanished. Compare the two methods to see what a source per white area contains. Both must give the same flux, so $W_jf_j=Py$. Since $W_j=P\tau_j$, with $\tau_j$ the area-time of the same kind of white area,

<a id="theory-11.1.2-eq6"></a>
[Equation 11.1.2.6](#theory-11.1.2-eq6)

$$
f_j=\frac{y}{\tau_j} .
$$

<a id="theory-11.1.2-p28"></a>
A source per white area therefore carries the area-time $\tau_j$ of the water in which it was measured. That is $\tau_\text{form}$ for a source per active area, $\tau_\text{decay}$ for one per foam area, and their sum for one per total area. We call white area that matches a source in both kind and area-time its *active source area*. Here “active” does not mean stage A. The area can be stage A, stage B or both. Matching it is necessary but not sufficient, because the yield $y$ must carry over too. If breakers at sea release twice as many particles per peak white area as the laboratory’s, the flux is twice $W_jf_j$.

<a id="theory-11.1.2-p29"></a>
To use a published source, take three steps for each range of particle sizes.

1. Find what kind of white area, and what area-time $\tau_j$, the source was built with. Check that it counts the whole particle release of a whitecap. If it does not, these steps give only part of the flux.
2. Measure or model the same kind of white fraction, $W_j$, and its area-time at sea. If the two area-times agree and the yield carries over, multiply: $F=W_j\,f_j$.
3. If the area-times differ, convert through the creation rate: $F=(W_j/\tau_{j,\text{sea}})\,y$. If only $f_j$ is published, use $y=f_j\,\tau_{j,\text{source}}$.

<a id="theory-11.1.2-p36"></a>
Either area-time may be missing. If the source’s is unpublished and only $f_j$ is given, the correction cannot be computed. Do not insert 3.53 s by default. Use $F=W_jf_j$ and state that you assume equal area-times. If the area-time at sea is unknown, compute the flux over a plausible range of it and report that range.

<a id="theory-11.1.2-p33"></a>
Try the third step with illustrative numbers. A source of $f=10^6$ m⁻² s⁻¹ per *total* white area was built with 4 s foam, so its area-time is $1+4=5$ s and $y=5\times10^6$ m⁻². The sea has 8 s foam, an area-time of 9 s and $W=1.8\%$. Then $P=0.018/9=0.0020$ s⁻¹ and $F=Py=1.0\times10^4$ m⁻² s⁻¹. Multiplying $W$ by $f$ directly gives $1.8\times10^4$, which is $9/5=1.8$ times too high. A surfactant that lengthens foam life may also change $y$, which must then be measured again.

<a id="theory-11.1.2-p30"></a>
What happens if a step is skipped? Test three mistakes. *Wrong area* applies a source per active area to the total area. *Foam time only* divides the total area by $\tau_\text{decay}$ alone. *Assumed lifetime* divides it by a fixed area-time of 5 s, whatever the foam really does.

<a id="theory-11.1.2-p20"></a>
Work the 4 s foam by hand, with $W_\text{A}=0.002$, $W=0.010$ and a true creation rate of 0.0020 s⁻¹. The wrong area gives $0.010/0.002=5$ times the right flux. Foam time only gives $0.010/4=0.0025$ s⁻¹, which is 25% too much. The assumed lifetime gives the right flux, but only because 5 s happens to equal the true total, $1+4$ s. Now let the foam last 2 s or 8 s while the assumed lifetime stays at 5 s. Which way will each flux err? The code prints each flux divided by the correct one.

```python
creation_rate = 0.0020  # s-1, largest white area per sea area per second
growth_area_time = 1.0  # s, area-time of the growing whitecap
assumed_lifetime = 5.0  # s, what the flux calculation believes

print("foam (s)  active share  wrong area  foam time only  assumed lifetime")
for decay_time in (2.0, 4.0, 8.0):  # s, what the foam really does
    active_fraction = creation_rate * growth_area_time
    total_fraction = active_fraction + creation_rate * decay_time
    active_share = active_fraction / total_fraction
    # Flux from each mismatched pair, divided by the correct flux.
    wrong_area = total_fraction / active_fraction
    foam_time_only = total_fraction / decay_time / creation_rate
    wrong_lifetime = total_fraction / assumed_lifetime / creation_rate
    print(
        f"{decay_time:8.0f}  {active_share:12.2f}  {wrong_area:10.2f}"
        f"  {foam_time_only:14.3f}  {wrong_lifetime:16.2f}"
    )
```

```text
foam (s)  active share  wrong area  foam time only  assumed lifetime
       2          0.33        3.00           1.500              0.60
       4          0.20        5.00           1.250              1.00
       8          0.11        9.00           1.125              1.80
```

<a id="theory-11.1.2-p24"></a>
With 8 s foam, the assumed lifetime repeats the error of 1.8 we met above. The calculation sees longer-lived foam and reads it as more breaking. With 2 s foam the same assumption errs low and gives only 0.6 of the right flux. The other two mistakes always err high, by an amount that changes with the foam.

<a id="theory-11.1.2-p31"></a>
Measured times carry the same risk. A decay time of 3.53 s used with a *total* white area leaves out the growth phase. Using 5.3 s instead, the average total area-time in a set of ocean whitecaps [[19]](#timescale "Callaghan (2013) · abstract · Area-weighted mean whitecap lifetime, growth plus decay, of 5.3 s."), multiplies the flux by 0.67 if $W$ and $y$ stay the same. The two times come from different whitecaps, so this shows sensitivity, not a correction.

<a id="theory-11.1.2-p21"></a>
Two limits remain. The steady budget needs a record that covers many whitecap lives but is shorter than the time in which the wind and waves change, and several minutes can satisfy both. Matching to the laboratory is harder. A review by de Leeuw and colleagues notes that no image threshold has been shown to give the same white area for which the laboratory flux was determined [[20]](#leeuw "de Leeuw et al. (2011) · paragraph 138, p. 31 · No established threshold links field white area to laboratory white area.").

### Back to 10 meters per second

<a id="theory-11.1.2-p22"></a>
The same wind can drive different amounts of white water. Rising and falling winds gave 0.60% and 1.01% in one campaign, and the sea’s two memories offer two candidate reasons. Its waves can keep breaking, and its foam may last longer in some water, or after some breakers. Published fits do not settle whether an older sea looks whiter, and they do not all count the same white water. Foam life matters for the particle source too, because longer-lived foam mistaken for extra breaking makes the estimated flux too high.

> Wind sets the energy supply, the waves decide when that energy goes into breaking, and the breaking wave and the water together decide how long the foam lasts. White fraction is the creation rate times the area-time, which is how long a patch would stay white if it kept its largest area and then vanished. Multiply a source per white area only by its active source area, white area of the same kind and area-time, and only if the yield carries over too. If just the area-time differs, convert through the creation rate. Without the wave state, the area-time and the counting method, a white fraction from wind speed alone is an average over seas, not a measurement of this one.

<a id="theory-11.1.2-p23"></a>
Once we know how much white water to count, [which drop sizes can its bubbles explain?](spray-drops.md#theory-11.2-p1)

[Part III opening and symbols](../parts/part-iii/index.md) · [Index for Part III](../parts/part-iii/subject-index.md)

## Sources

<a id="albert"></a>
[1] Monique F. M. A. Albert, Magdalena D. Anguelova, Astrid M. M. Manders, Martijn Schaap and Gerrit de Leeuw (2016). “Parameterization of oceanic whitecap fraction based on satellite observations.” *Atmospheric Chemistry and Physics* 16, 13725–13751. [doi:10.5194/acp-16-13725-2016](https://doi.org/10.5194/acp-16-13725-2016). P. 13727, Eqs. 3 and 4 and accompanying text. The wind-only law and the 3.53 s timescale are quoted there from E. C. Monahan and co-workers. Return to [the wind-only law](#theory-11.1.1-p1), [its data range](#theory-11.1.1-p2) or [the foam decay time](#theory-11.1.2-p13).

<a id="callaghan"></a>
[2] Adrian Callaghan, Gerrit de Leeuw, Leo Cohen and Colin D. O’Dowd (2008). “Relationship of oceanic whitecap coverage to wind speed and wind history.” *Geophysical Research Letters* 35, L23609. [doi:10.1029/2008GL036165](https://doi.org/10.1029/2008GL036165). Pp. 2–3, Eqs. 3 and 4 and Fig. 2. The swell result is reported there from Sugihara and co-workers (2007). Return to [rising and falling wind](#theory-11.1.1-p3) or [the effect of swell](#theory-11.1.1-p28).

<a id="pierson"></a>
[3] Willard J. Pierson Jr. and Lionel Moskowitz (1964). “A proposed spectral form for fully developed wind seas based on the similarity theory of S. A. Kitaigorodskii.” *Journal of Geophysical Research* 69, 5181–5190. [doi:10.1029/JZ069i024p05181](https://doi.org/10.1029/JZ069i024p05181). P. 5186, Eq. 12, and pp. 5188–5189. The conversion from 19.5 to 10 m is ours. [Return to the fully developed sea](#theory-11.1.1-p5).

<a id="fairall"></a>
[4] C. W. Fairall, E. F. Bradley, J. E. Hare, A. A. Grachev and J. B. Edson (2003). “Bulk parameterization of air–sea fluxes: Updates and verification for the COARE algorithm.” *Journal of Climate* 16, 571–591. [doi:10.1175/1520-0442(2003)016&lt;0571:BPOASF&gt;2.0.CO;2](https://doi.org/10.1175/1520-0442%282003%29016%3C0571:BPOASF%3E2.0.CO;2). Eq. 6 and pp. 577–578. Return to [the drag coefficient](#theory-11.1.1-p6) or [the drag at another wind](#theory-11.1.1-p33).

<a id="jonswap"></a>
[5] K. Hasselmann and co-authors (1973). *Measurements of Wind-Wave Growth and Swell Decay during the Joint North Sea Wave Project (JONSWAP)*. Ergänzungsheft zur Deutschen Hydrographischen Zeitschrift, Reihe A (8°), Nr. 12. Deutsches Hydrographisches Institut, Hamburg. [TU Delft repository](https://repository.tudelft.nl/record/uuid:f204e188-13b9-49d8-a6dc-4fb7c20562fc). Pp. 37–38, Eqs. 2.4.3 and 2.4.7. [Return to the fetch laws](#theory-11.1.1-p12).

<a id="hwang"></a>
[6] Paul A. Hwang and Mark A. Sletten (2008). “Energy dissipation of wind-generated waves and whitecap coverage.” *Journal of Geophysical Research: Oceans* 113, C02012. [doi:10.1029/2007JC004277](https://doi.org/10.1029/2007JC004277). Abstract, for wind-wave events longer than one hour. A [correction](https://doi.org/10.1029/2008JC005244) was published in 2009. [Return to the dissipation range](#theory-11.1.1-p15).

<a id="zhao"></a>
[7] Dongliang Zhao and Yoshiaki Toba (2001). “Dependence of whitecap coverage on wind and wind-wave properties.” *Journal of Oceanography* 57, 603–616. [doi:10.1023/A:1021215904955](https://doi.org/10.1023/A:1021215904955). The dissipation is Eq. 11, p. 605. The fit is Eq. 32, p. 607, and Fig. 5, p. 608. Eq. 2 only defines the breaking-wave parameter. Return to [the dissipation formula](#theory-11.1.1-p15) or [the white fraction fit](#theory-11.1.1-p26).

<a id="phillips"></a>
[8] O. M. Phillips (1985). “Spectral and statistical properties of the equilibrium range in wind-generated gravity waves.” *Journal of Fluid Mechanics* 156, 505–531. [doi:10.1017/S0022112085002221](https://doi.org/10.1017/S0022112085002221). P. 527, text and Eq. 6.3, and p. 529. Phillips writes the energy loss without the density of water. We include it to obtain W m⁻². [Return to the breaking crests](#theory-11.1.1-p19).

<a id="brumer"></a>
[9] Sophia E. Brumer, Christopher J. Zappa, Ian M. Brooks, Hitoshi Tamura, Scott M. Brown, Byron W. Blomquist, Christopher W. Fairall and Alejandro Cifuentes-Lorenzen (2017). “Whitecap coverage dependence on wind and wave statistics as observed during SO GasEx and HiWinGS.” *Journal of Physical Oceanography* 47, 2211–2235. [doi:10.1175/JPO-D-17-0005.1](https://doi.org/10.1175/JPO-D-17-0005.1). Table 4, and p. 2232, Table A3, which lists the law of Kraan and colleagues (1996). [Return to the two fits](#theory-11.1.1-p26).

<a id="garbe"></a>
[10] Christoph S. Garbe, Anna Rutgersson, Jacqueline Boutin, Gerrit de Leeuw and co-authors (2014). “Transfer across the air–sea interface.” In Peter S. Liss and Martin T. Johnson (eds), *Ocean–Atmosphere Interactions of Gases and Particles*. Springer, 55–112. [doi:10.1007/978-3-642-25643-1_2](https://doi.org/10.1007/978-3-642-25643-1_2). P. 65, section 2.2.4. [Return to wave steepness](#theory-11.1.1-p28).

<a id="white"></a>
[11] Adrian H. Callaghan and Martin White (2009). “Automated processing of sea surface images for the determination of whitecap coverage.” *Journal of Atmospheric and Oceanic Technology* 26, 383–394. [doi:10.1175/2008JTECHO634.1](https://doi.org/10.1175/2008JTECHO634.1). Section 4. Return to [the two stages](#theory-11.1.2-p1) or [the automated threshold](#theory-11.1.2-p14).

<a id="monahan"></a>
[12] Edward C. Monahan and Adrian H. Callaghan (2015). “The discrete whitecap method for estimating sea salt aerosol generation: A reassessment.” 17th Conference on Atmospheric Chemistry, American Meteorological Society 95th Annual Meeting, paper J1.4. [AMS record](https://ams.confex.com/ams/95Annual/webprogram/Paper260568.html). Section 1, Eq. 1, section 2.2, section 4, and section 5, Eqs. 5–8. Return to [the area-times](#theory-11.1.2-p2), [the laboratory decay time](#theory-11.1.2-p13), [the active share](#theory-11.1.2-p16) or [the whitecap method](#theory-11.1.2-p35).

<a id="kinematics"></a>
[13] Jessica M. Kleiss and W. Kendall Melville (2010). “Observations of wave breaking kinematics in fetch-limited seas.” *Journal of Physical Oceanography* 40, 2575–2604. [doi:10.1175/2010JPO4383.1](https://doi.org/10.1175/2010JPO4383.1). Eqs. 15 and 16 and following text. The section on whitecap coverage and wind speed gives the ratio of thresholded to active area. Return to [the factor of one half](#theory-11.1.2-p8) or [the active share](#theory-11.1.2-p16).

<a id="decay"></a>
[14] Adrian H. Callaghan, Grant B. Deane, M. Dale Stokes and Brian Ward (2012). “Observed variation in the decay time of oceanic whitecap foam.” *Journal of Geophysical Research: Oceans* 117, C09015. [doi:10.1029/2012JC008147](https://doi.org/10.1029/2012JC008147). Abstract. [Return to the observed decay times](#theory-11.1.2-p11).

<a id="surfactant"></a>
[15] Adrian H. Callaghan, Grant B. Deane and M. Dale Stokes (2013). “Two regimes of laboratory whitecap foam decay: Bubble-plume controlled and surfactant stabilized.” *Journal of Physical Oceanography* 43, 1114–1126. [doi:10.1175/JPO-D-12-0148.1](https://doi.org/10.1175/JPO-D-12-0148.1). Abstract. [Return to the surfactant experiment](#theory-11.1.2-p11).

<a id="imagery"></a>
[16] Jessica M. Kleiss and W. Kendall Melville (2011). “The analysis of sea surface imagery for whitecap kinematics.” *Journal of Atmospheric and Oceanic Technology* 28, 219–243. [doi:10.1175/2010JTECHO744.1](https://doi.org/10.1175/2010JTECHO744.1). Fig. 3a and accompanying text. [Return to the brightness threshold](#theory-11.1.2-p14).

<a id="salisbury"></a>
[17] Dominic J. Salisbury, Magdalena D. Anguelova and Ian M. Brooks (2013). “On the variability of whitecap fraction using satellite-based observations.” *Journal of Geophysical Research: Oceans* 118, 6201–6222. [doi:10.1002/2013JC008797](https://doi.org/10.1002/2013JC008797). Paragraphs 39 and 45 and Eq. 10. [Return to the satellite channels](#theory-11.1.2-p15).

<a id="malila"></a>
[18] M. P. Malila, J. Thomson, Ø. Breivik, A. Benetazzo, B. Scanlon and B. Ward (2022). “On the groupiness and intermittency of oceanic whitecaps.” *Journal of Geophysical Research: Oceans* 127, e2021JC017938. [doi:10.1029/2021JC017938](https://doi.org/10.1029/2021JC017938). Section 5.2.2, pp. 15–16, which quotes the fits of Scanlon and Ward (2016). [Return to the active share](#theory-11.1.2-p16).

<a id="timescale"></a>
[19] Adrian H. Callaghan (2013). “An improved whitecap timescale for sea spray aerosol production flux modeling using the discrete whitecap method.” *Journal of Geophysical Research: Atmospheres* 118, 9997–10010. [doi:10.1002/jgrd.50768](https://doi.org/10.1002/jgrd.50768). Abstract. [Return to the ocean lifetime](#theory-11.1.2-p31).

<a id="leeuw"></a>
[20] Gerrit de Leeuw, Edgar L. Andreas, Magdalena D. Anguelova, C. W. Fairall, Ernie R. Lewis, Colin O’Dowd, Michael Schulz and Stephen E. Schwartz (2011). “Production flux of sea spray aerosol.” *Reviews of Geophysics* 49, RG2001. [doi:10.1029/2010RG000349](https://doi.org/10.1029/2010RG000349). Paragraph 138, p. 31. [Return to the missing threshold](#theory-11.1.2-p21).
