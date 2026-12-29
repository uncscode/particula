---
theorySection: true
theorySymbols:
  e: local-vapor-pressure@theory-20.5.2-p1
  T: local-temperature@theory-20.5.2-p1
  h: local-humidity-over-ice@theory-20.5.2-p2
  G: local-mixing-slope@theory-20.5.2-p3
  n: local-plume-mass-per-fuel@theory-20.5.2-p5
  c: local-heat-capacity@theory-20.5.2-p5
  Q: local-fuel-heat@theory-20.5.2-p5
  η: local-propulsion-efficiency@theory-20.5.2-p5
  q: local-water-mass-fraction@theory-20.5.2-p5
  W: local-water-per-fuel@theory-20.5.2-p5
  p: local-pressure@theory-20.5.2-p5
  ε: local-molar-mass-ratio@theory-20.5.2-p5
  F: local-liquid-margin@theory-20.5.2-p11
description: Follow two matched aircraft plumes across liquid saturation, then see why the surrounding humidity over ice can shrink one trail and feed the other.
---

# 20.5 Aircraft particles and contrail persistence

<a id="theory-20.5"></a>
<a id="theory-20.5-fig1"></a>
![Two identical airliners, seen from above in separate patches of sky, leave matching pairs of young white ice trails. The upper pair fades a short way downstream. The lower pair spreads, merges and continues past the edge of view. Sizes and distances are schematic.](../../images/aircraft-contrails/toc.svg)

<a id="theory-20.5-p1"></a>
Two identical aircraft fly through air at 220 K. Each leaves a white line of ice, a *contrail*. As the exhaust thins, crystals in the first trail shrink. Those in the second can grow. What changed between the flights?

Only the humidity changed in this example. The first aircraft flies through air at 90% relative humidity over ice (RHi) and the second at 110%. That means the air holds nine tenths or eleven tenths of the vapor needed to balance the loss of water from an ice surface.

In both cases, mixing hot exhaust with cold air can bring the plume to saturation over *liquid* water. Droplets can then form on particles and freeze. As the exhaust disperses, the surrounding air takes over. Below saturation over *ice*, crystals lose water. Above it, they gain water. The two trails in the drawing illustrate possible shapes. To learn how much ice survives, we need to look again at a known age.

## Knowledge graph

<a id="theory-20.5-fig2"></a>
<img src="../../images/aircraft-contrails/map.svg" width="400" alt="Two linked stages of an aircraft ice trail. In the young trail, exhaust supplies particles, heat and water. In this example mixing with the surrounding air takes the plume above liquid saturation, allowing droplets to form and freeze. Later, similar young ice can shrink in air below ice saturation, grow in air above it, or grow and then shrink if the air becomes drier. The same surrounding air sets the cold end of the mixing line and drives loss or growth. Crystal size and number affect survival. One later sighting cannot show the humidity history.">

<a id="theory-20.5-p2"></a>
Start in the dark panel with crystals of the same size. Both trails are still rich in exhaust water. As that water disperses, follow the height of each path to see how the humidity around the crystals changes. Above the ice saturation line the hexagons grow. Below it they shrink. On the dashed branch, even ice that grew at first starts losing water. The dotted outlines mark its size when loss began. Size and time are schematic. Follow the slashed link back from a sighting. How could we tell whether a shrinking crystal had grown earlier? A single sighting cannot recover that history.

Now look up at the surrounding air. The open and filled dots mark our flights. Both are below liquid saturation, yet they lie on opposite sides of ice saturation. The air acts twice. It sets the cold end of the *mixing line*, the path that temperature and vapor pressure follow as the exhaust dilutes. Later it feeds or starves the ice.

In the small graph, follow the straight line down and left as the hot exhaust mixes with cold air. The shaded gap marks where the line rises above the liquid saturation curve. The map shows a third case for comparison. The line ends at 220 K and 100% RHi, midway between our flights. That dot still lies below the liquid curve. To see where the young ice comes from, start with the particles in the exhaust.

<a id="theory-20.5.1"></a>
## 20.5.1 Turbine particulate formation

<a id="theory-20.5.1-p1"></a>
Which particles should we count behind an aircraft? First come the exhaust particles. Water condenses on some of them to make droplets, and the droplets freeze into ice crystals. Later we count only the crystals that survive. Each count needs its own size limit and its own *plume age*, the time since the exhaust left the engine. Compare the [ship plume sampled at two ages](ship-plumes.md#theory-20.4.1-p10).

<a id="theory-20.5.1-p2"></a>
Soot leaves the engine as solid particles. Volatile particles form afterward, as sulfuric acid, water and organic vapors nucleate and condense in the cooling exhaust [[1]](#review "Zhu et al. (2026) · p. 18262 · Volatile particles distinguished from particles emitted at the engine exit."). Either kind can offer a place for water to condense, and so can particles already in the air. Whether a particle becomes a droplet depends on its size, its composition and how moist the plume gets, as in [cloud activation](../clouds/kohler-activation.md#theory-6.1.2-p1).

<a id="theory-20.5.1-p3"></a>
Why must the plume reach saturation over *liquid* if ice is the product? In the usual pathway, plume particles take up liquid water first and the droplets then freeze quickly. Aircraft soot showed little ability to start ice directly in laboratory tests, so growth of ice on dry soot should not be assumed to control a young contrail [[1]](#review "Zhu et al. (2026) · p. 18265 · Condensation followed by freezing, and the low ice activity of tested aviation soot.").

### When soot counts fall a thousandfold

<a id="theory-20.5.1-p4"></a>
Can the measured soot explain all the ice? Voigt and colleagues flew behind an A321neo whose engines can burn fuel in two modes [[2]](#lean "Voigt et al. (2026) · pp. 113–115, Figs. 1–2, and Extended Data Tables 1–2 · Jet A-1 particle and ice counts in both modes, with size limits."). In normal cruise these engines burn fuel with excess air, called lean burn. The researchers also forced a fuel-rich mode for comparison. The counts below are for conventional Jet A-1 fuel.

| Count per kg fuel | Statistic | Forced rich burn | Normal lean burn |
| --- | --- | ---: | ---: |
| Soot over 14 nm | Mean | 8.5 × 10¹⁴ | 6.7 × 10¹¹ |
| Ice over 0.6 µm | Mean | 1.4 × 10¹⁵ | 1.6 × 10¹⁵ |
| All particles over 5 nm, separate warmer flight | Median | 2.7 × 10¹⁵ | 2.1 × 10¹⁵ |

<a id="theory-20.5.1-p5"></a>
The mean soot count fell by a factor of about 1300 from rich to lean burn. The mean ice count stayed about the same. The two ice means differ by less than their standard deviations, 0.5 × 10¹⁵ in rich burn and 0.3 × 10¹⁵ in lean burn. Dividing the unrounded ice mean by the soot mean gives about 1.6 in rich burn and 2400 in lean burn. Even one crystal per measured soot particle would leave most of the lean-burn ice unexplained.

<a id="theory-20.5.1-p6"></a>
The last row comes from air at 228–232 K. It shows a large pool of candidate particles. The authors’ model points to volatile particles as the main source of droplets in lean burn. The composition of such small particles was not measured [[2]](#lean "Voigt et al. (2026) · pp. 114–116 · Volatile particles as candidate nuclei and the missing composition measurement.").

<a id="theory-20.5.1-p7"></a>
The ice-to-soot ratio of 2400 is approximate. The lean soot count lies just above the detection limit, and its standard deviation is about 73% of its mean. Soot and ice were also sampled separately. The particles were measured within seconds of leaving the engine and the ice 6–29 km downstream [[2]](#lean "Voigt et al. (2026) · Fig. 1 caption and p. 114, and Extended Data Table 2 footnote · Separate near-engine particle samples and distance of the ice samples."). Both ice means describe young contrails at 218 K, 300 hPa and 112% over ice. They cannot tell us how long the ice lasted.

<a id="theory-20.5.1-p8"></a>
Dividing by a tracer that dilutes with the particles lets us compare numbers per kilogram of fuel, as in [Section 20.1](exhaust-particles.md#theory-20.1.1-eq1). The airport counts there cannot stand in for ice at cruise, where the engine setting, temperature and moisture differ. For our two flights we give both plumes the same particles. That alone does not guarantee the same ice, because the number of particles that take up water also depends on how moist each plume becomes. So we make a second assumption, that the newly frozen crystals are alike in number and size. The calculation ahead tests whether droplets can form. It does not count them. Does each plume supply enough water?

<a id="theory-20.5.2"></a>
## 20.5.2 Mixing and persistence

### Same temperature, different vapor pressures

<a id="theory-20.5.2-p1"></a>
Let $T$ be temperature in K and $e$ the *vapor pressure*, the part of the air pressure in Pa that water vapor exerts. A flat surface of pure liquid water neither gains nor loses water when $e=e_\text{liq}$. For ice the balance is at $e_\text{ice}$, which is lower below 0 °C as explained in [Section 6.3](../clouds/mixed-phase-clouds.md#theory-6.3.1-p1). At 220 K, $e_\text{liq}=4.362$ Pa and $e_\text{ice}=2.655$ Pa.

<a id="theory-20.5.2-p2"></a>
Relative humidity therefore needs a named surface. Let $h$ be the vapor pressure of the surrounding air divided by $e_\text{ice}$ at its temperature $T_\text{air}$. The figures and code use RHi for this same humidity expressed as a percentage. Our flights have $h=0.90$ and $h=1.10$, or 90% and 110% RHi. Over liquid, the same air is at only 55% and 67%.

<a id="theory-20.5.2-p3"></a>
Exhaust adds heat and water together. As cold air dilutes the plume at constant pressure, both excesses shrink in step, so the plume follows a straight line toward the surrounding air. Let $G$ be the slope of that line in Pa K⁻¹. To test whether condensation can begin, first calculate the line as if all the water stayed vapor. The Schmidt–Appleman criterion compares this line with liquid saturation. In the [mixing example in §6.1](../clouds/kohler-activation.md#theory-6.1.4-p1), both air masses start saturated. Here we need the heat and water supplied by the engine.

<a id="theory-20.5.2-eq1"></a>
[Equation 20.5.2.1](#theory-20.5.2-eq1)

$$
e(T)=h\,e_\text{ice}(T_\text{air})+G\,(T-T_\text{air}).
$$

<a id="theory-20.5.2-p4"></a>
The first term is the cold end, set by the air. The slope comes from the fuel, the engine and the pressure. At fixed pressure, more water per unit of heat makes the line steeper. At 250 hPa we assume a water yield of 1.25 kg per kilogram of fuel and a propulsion efficiency of 40%. These give $G \approx 1.955$ Pa K⁻¹ for the fuel heat and air heat capacity in the derivation. The code calls it `SLOPE` and keeps the full precision.

<details class="theory-proof">
<summary>Show full derivation · Slope of the mixing line</summary>

<a id="theory-20.5.2-p5"></a>
Mix the exhaust of 1 kg of fuel into a plume with $n$ kilograms of mixture per kilogram of fuel. Burning releases heat $Q=43$ MJ kg⁻¹. A fraction $\eta=0.40$ propels the aircraft, and we let the rest warm the plume, whose specific heat capacity is $c=1004$ J kg⁻¹ K⁻¹. The fuel also yields $W=1.25$ kg of water per kg, which raises the water mass fraction $q$. At pressure $p=25{,}000$ Pa, $e\approx qp/\varepsilon$, where $\varepsilon=0.622$ is the molar mass of water divided by that of dry air. Heat and water are assumed to dilute equally.

<a id="theory-20.5.2-eq2" tabindex="-1"></a>
[Equation 20.5.2.2](#theory-20.5.2-eq2)

$$
\begin{aligned}
T-T_\text{air} &= \frac{Q(1-\eta)}{n\,c},\\
q-q_\text{air} &= \frac{W}{n},\\
G &= \frac{p}{\varepsilon}\,\frac{q-q_\text{air}}{T-T_\text{air}}
   = \frac{W\,c\,p}{\varepsilon\,Q(1-\eta)}.
\end{aligned}
$$

<a id="theory-20.5.2-p6"></a>
The mass ratio $n$ cancels, so dilution moves the plume along the line without bending it. The last form is the standard expression [[1]](#review "Zhu et al. (2026) · p. 18264, Eqs. 2–3 · Mixing slope and plume vapor pressure."). Substituting gives 1.955 Pa K⁻¹. At $T-T_\text{air}=10$ K the first line gives $n\approx2570$ kg of plume per kilogram of fuel. The units of $G$ reduce to pressure per temperature because J kg⁻¹ cancels.

</details>

### Compare the mixture with its surroundings

<a id="theory-20.5.2-p7"></a>
Read the ideal mixing line at 230 K. Ten kelvin above the surrounding air, the exhaust contribution is $10\times1.955=19.55$ Pa. Add it to the ambient vapor pressure. The table rounds only after adding the unrounded pressures. The last two columns give total vapor pressures, so subtract the saturation column to find the *margin*. A positive margin means the vapor pressure exceeds saturation.

| Compare | Saturation (Pa) | 90% flight (Pa) | 110% flight (Pa) |
| --- | ---: | ---: | ---: |
| Plume at 230 K, over liquid | 13.554 | 21.941 | 22.472 |
| Air at 220 K, over liquid | 4.362 | 2.389 | 2.920 |
| Air at 220 K, over ice | 2.655 | 2.389 | 2.920 |

<a id="theory-20.5.2-p8"></a>
Both plumes pass the liquid test with more than 8 Pa to spare. Both patches of surrounding air are below liquid saturation. Only the last row separates the flights, by 0.27 Pa on either side of ice saturation.

<a id="theory-20.5.2-fig1"></a>
![Two dot plots of vapor pressure minus saturation pressure, for surrounding air at 90% and 110% relative humidity over ice. In the 230 K plume mixture both margins over liquid are positive, +8.4 and +8.9 pascals. In the surrounding 220 K air the margins over ice have opposite signs, −0.27 and +0.27 pascals. The lower scale is expanded 15 times.](../../images/aircraft-contrails/mixing.svg)

**Figure 20.5.2.1.** The same plume test, but opposite ice margins. RHi is the relative humidity of the *surrounding* air over ice. Zero marks liquid saturation in the top panel and ice saturation in the bottom one. The top panel assumes all water remains vapor. Once droplets form, condensation reduces the vapor pressure. Neither panel is a measurement.

### One value can say yes, but it cannot say no

<a id="theory-20.5.2-p9"></a>
We checked the liquid test at a single temperature. Was that enough? For a yes, it was. At the cold end the line lies below liquid saturation. At 230 K it lies above. The line must cross the curve in between. Follow the cooling exhaust from hot to cold and this crossing is the **exit** from the shaded range on the ideal line. Entry comes earlier, on the warmer side. We need only show that the line reaches the shaded range. Once droplets take up water, the line no longer gives the actual vapor pressure.

A no needs more. Warm the surrounding air to 226.5 K and keep it at 110% over ice. At 230 K the plume now falls 0.20 Pa *short* of liquid saturation. At 233 K the same line is 0.60 Pa *above* it. Anyone who checked only 230 K would have ruled out a contrail that the calculation allows.

<a id="theory-20.5.2-p10"></a>
To rule out this route to ice, find where the line stands highest relative to the liquid saturation curve. For these flights the largest margin occurs where the curve becomes as steep as the line, near 233.1 K. For the 226.5 K case, the peak rounds to the same +0.60 Pa as the value at 233 K. A negative peak would rule out a crossing anywhere on the line.

<details class="theory-proof">
<summary>Show full derivation · Why one best point settles a no</summary>

<a id="theory-20.5.2-p11"></a>
Let $F$ be the plume's vapor pressure minus liquid saturation, in Pa. A contrail of this kind needs $F>0$ somewhere at or above $T_\text{air}$. Subtract the saturation curve from [Equation 20.5.2.1](#theory-20.5.2-eq1) and differentiate.

<a id="theory-20.5.2-eq3" tabindex="-1"></a>
[Equation 20.5.2.3](#theory-20.5.2-eq3)

$$
\begin{aligned}
F(T) &= h\,e_\text{ice}(T_\text{air})+G\,(T-T_\text{air})-e_\text{liq}(T),\\
\frac{dF}{dT} &= G-\frac{de_\text{liq}}{dT}=0 .
\end{aligned}
$$

<a id="theory-20.5.2-p12"></a>
The saturation curve steepens with temperature over the range used here. So $dF/dT$ falls steadily and can pass zero only once, and $F$ rises to a single peak and then drops. The peak lies where the curve is as steep as the line, at 233.1 K for $G=1.955$ Pa K⁻¹. If the surrounding air is warmer than that, the best point is the cold end itself.

At the peak, $F$ is 9.19 Pa for the 90% flight and 9.72 Pa for the 110% flight. With a negative margin at the cold end, any point with $F>0$ proves a crossing. Only a peak with $F<0$ excludes one. A peak of exactly zero is the threshold, where the line just touches the curve.

</details>

<a id="theory-20.5.2-p13"></a>
The code applies both tests with the Murphy and Koop fits from [Section 6.3](../clouds/mixed-phase-clouds.md#theory-6.3.1-eq2). It estimates the peak from the air temperature to 273.15 K in steps of 0.01 K. The grid resolves these examples. Very close to the threshold, locate the peak by matching slopes and keep the unrounded inputs. The last two columns give the largest liquid margin and the surrounding air’s ice margin, both in Pa.

**At 228 K and 110% RHi, what signs do you expect in those columns?** Warming the air from 226.5 to 228 K at 110% over ice gives the air 1.27 Pa more vapor pressure. But at a fixed mixture temperature, the exhaust contribution falls by $1.5\times1.955=2.93$ Pa. Start from the +0.60 Pa peak at 226.5 K.

Run the block, then try `show(air, percent)`. Enter 220–230 K in hundredths of a kelvin and ambient RHi in percent from 0 to 130. These bounds keep 230 K on the mixing path and the ambient air below liquid saturation.

```python
from math import exp, log, tanh


def ice(t):
    """Saturation vapor pressure over ice (Pa), t in K."""
    return exp(9.550426 - 5723.265 / t + 3.53068 * log(t) - 0.00728332 * t)


def liquid(t):
    """Saturation vapor pressure over supercooled liquid (Pa), t in K."""
    return exp(
        54.842763
        - 6763.22 / t
        - 4.210 * log(t)
        + 0.000367 * t
        + tanh(0.0415 * (t - 218.8))
        * (53.878 - 1331.22 / t - 9.44523 * log(t) + 0.014025 * t)
    )


# Water yield, heat capacity, pressure, molar mass ratio, heat, efficiency
SLOPE = 1.25 * 1004 * 25000 / (0.622 * 43e6 * (1 - 0.40))  # Pa/K


def margins(air, percent):
    """Return liquid margin at 230 K, best liquid margin and ice margin."""
    if not 220 <= air <= 230 or round(100 * air) / 100 != air:
        raise ValueError("Use 220 to 230 K on the 0.01 K grid")
    if not 0 <= percent <= 130:
        raise ValueError("Use ambient RHi from 0 to 130 percent for this example")
    vapor = percent / 100 * ice(air)

    def over_liquid(t):
        return vapor + SLOPE * (t - air) - liquid(t)

    steps = range(round(100 * air), 27316)
    best = max(over_liquid(step / 100) for step in steps)
    return over_liquid(230), best, vapor - ice(air)


def show(air, percent):
    """Print the three margins (Pa) for one flight."""
    at_230, best, over_ice = margins(air, percent)
    print(f"{air:6.2f} {percent!s:>5} {at_230:9.3g} {best:9.3g} {over_ice:9.3g}")


HEADER = " air K  RHi%    at 230      best       ice"
print(HEADER)
for case in [(220, 90), (220, 110), (226.5, 110), (228, 110)]:
    show(*case)
```

```text
 air K  RHi%    at 230      best       ice
220.00    90      8.39      9.19    -0.265
220.00   110      8.92      9.72     0.265
226.50   110    -0.198     0.603     0.592
228.00   110     -1.86     -1.06     0.708
```

<a id="theory-20.5.2-p14"></a>
The fourth flight fails the liquid test everywhere on its line, although its air could feed ice. Moist air alone does not make a contrail. The 226.5 K case passes by a thin margin that a small change in engine or temperature could erase, so treat it as a lesson in method and not as a forecast.

### After freezing, the cold end takes over

<a id="theory-20.5.2-p15"></a>
Return to 220 K. Once the exhaust has diluted away, compare the vapor pressure around a crystal with saturation over ice at the same temperature. Treat the surface as flat and the crystal as being at air temperature. At 90% the air takes up water from the ice. This direct loss to vapor is *sublimation*. At 110% vapor can deposit on the ice. Right at 100% the two rates balance.

A crystal entering drier air takes time to disappear. How long depends on its size and the air it encounters. Conversely, a trail of growing crystals can become harder to see as the wake spreads and fewer crystals remain in each cubic metre. How could we tell whether a trail lasted?

### Look for ice at a stated age

Growth is a direction. *Persistence* is an observation, ice still present at a stated age. No flight we found matches our pair, so the next studies test parts of the story and do not confirm the calculation as a whole.

<a id="theory-20.5.2-p16"></a>
**Seconds to minutes, with humidity from the aircraft itself.** Woldhuis and colleagues found airliners carrying humidity sensors in satellite images and estimated the ages of 195 contrails from the oldest point visible in each image [[3]](#satellite "Woldhuis et al. (2026) · §3.3.1, p. 6903 · Contrail ages and mean humidity over ice at the oldest point.").

| Age reached in the image | Contrails | Humidity over ice, mean ± 1 standard deviation |
| --- | ---: | ---: |
| Under 10 s | 101 | 40 ± 22% |
| 10–120 s | 77 | 76 ± 32% |
| Over 120 s | 17 | 96 ± 20% |

<a id="theory-20.5.2-p17"></a>
Older trails went with moister air, as the ice test leads us to expect. Yet the oldest group averages just below saturation, and four of its 17 trails were below 90% [[3]](#satellite "Woldhuis et al. (2026) · p. 6904 · Four older contrails below 90% and possible reasons."). A value of 100% marks where growth turns to loss. It does not switch a trail off.

The ± values describe variation among trails within each group. Sensor errors are a separate uncertainty. We worked out the counts from the published percentages. Each age comes from a single image, and some trails ran out of the picture, so those ages are lower bounds. Visible length alone cannot tell us when the last ice disappeared. The aircraft measured humidity as it passed, before the ice drifted. The authors list that drift, the difference in timing and slow sensors among the possible reasons for older trails in apparently dry air.

<a id="theory-20.5.2-p18"></a>
**39 to 132 seconds, in moist air.** Kleine and colleagues followed an A320 with a different kind of exhaust. Its engines released more than 10¹⁵ soot particles per kilogram of fuel, counting particles from 10 nm rather than the 14 nm cutoff above. Here soot could seed the ice. Across the wake, the ice count per kilogram of fuel, inferred using excess carbon dioxide, fell by about 75% from top to bottom, while the soot count rose. The authors conclude that crystals had formed on soot, then sublimated and released their soot cores [[4]](#wake "Kleine et al. (2018) · abstract, p. 13553, and §3, pp. 13556–13558 · Soot-rich exhaust and vertical profiles of ice and soot."). This was a comparison across heights. It did not follow one group of crystals through time.

<a id="theory-20.5.2-p19"></a>
Why would ice shrink here? The surrounding air measured 115–125% over ice, with an uncertainty given as ±15% [[4]](#wake "Kleine et al. (2018) · §2.1, p. 13554 · Ambient humidity over ice and its stated uncertainty."). The paper does not say whether that means percentage points or a fraction of the reading. For 115%, points give a lower bound of 100% and a fraction gives 98%. Neither reading guarantees that all sampled air was above ice saturation.

The wake itself offers an explanation. Our mixing line assumed constant pressure, and our ice test assumed that the exhaust had already diluted into the surrounding air. A sinking wake breaks both assumptions. It warms as the air compresses, which raises the saturation pressure over ice. Growing crystals can also draw down the vapor inside the wake until the air is close to ice saturation. Warming can then take that air below saturation while the air beside it stays moist. The humidity sensor was too slow to check conditions inside the wake.

<a id="theory-20.5.2-p20"></a>
**12 and 24 minutes, one trail.** Jones and colleagues twice crossed the northern part of a trail left by their own aircraft [[5]](#orbit "Jones et al. (2012) · Table 1, p. 8163, and p. 8164 · Passes 4 and 8, contrail age, humidity and particle counts."). The researchers used a dispersion model to estimate the age of the ice. They found crystals at both 12 and 24 minutes, with humidity over ice of 117% and 122% at the crossings. They reported that contrails on this flight stayed visible for about 40 minutes [[5]](#orbit "Jones et al. (2012) · abstract, p. 8157, and p. 8172 · Visibility of contrails during this flight.").

<a id="theory-20.5.2-p21"></a>
Two ages support persistence to at least 24 minutes, which no single humidity value could do. They are weaker evidence for growth. The authors warn that a crossing may catch the edge or the center of a trail, so the passes may not have sampled the same crystals [[5]](#orbit "Jones et al. (2012) · p. 8164 · Difficulty of locating a crossing within a three-dimensional contrail."). These observations do not give a typical contrail lifetime.

<a id="theory-20.5.2-p22"></a>
**Older ice, ages unknown.** Li and colleagues sampled ice clouds over Europe and the northeast Atlantic that also carried aircraft exhaust. Inside those ice clouds the median humidity over ice was 89%, and the middle 80% of readings ran from about 81% to 99% [[6]](#cirrus "Li et al. (2023) · Table 1, p. 2265 · Contrail cirrus matched to exhaust plumes, median RHi 88.9%, 10th to 90th percentile 80.5–98.9%."). That range describes variation among the samples. Measurement accuracy is a separate matter, given as 10–20% [[6]](#cirrus "Li et al. (2023) · §2.1, p. 2253 · Overall accuracy of the in situ humidity over ice."). For a reading of 89%, adding 20 percentage points gives 109%. Adding 20% of the reading gives about 107%. Either interpretation of the larger uncertainty allows air above ice saturation.

Crystals that grew earlier in moister air could still be shrinking when sampled. The study did not track each trail's age or past humidity. How well must we know the humidity before we can say which way the ice will go?

<a id="theory-20.5.3"></a>
## 20.5.3 Humidity uncertainty and forcing

### What does 102% over ice tell us at 220 K and 226.5 K?

<a id="theory-20.5.3-p1"></a>
Return to the idealized flights at 250 hPa. Suppose the ambient humidity estimate is 102% over ice with a bound of five percentage points in either direction. This illustrative range runs from 97% to 107%. At 220 K, will the mixing line clear liquid saturation throughout the range? Will the air feed existing ice? Try the same questions closer to the liquid threshold at 226.5 K.

Run this after the first block. Read the last two columns as the best liquid margin and the ambient ice margin in Pa.

```python
print(HEADER)
for air in (220, 226.5):
    for percent in (97, 102, 107):
        show(air, percent)
```

```text
 air K  RHi%    at 230      best       ice
220.00    97      8.57      9.37   -0.0796
220.00   102      8.71      9.51    0.0531
220.00   107      8.84      9.64     0.186
226.50    97    -0.968    -0.167    -0.178
226.50   102    -0.672     0.129     0.118
226.50   107    -0.376     0.425     0.414
```

<a id="theory-20.5.3-p2"></a>
**At 220 K only the ice margin changes sign.** Even at 97% the ideal line clears liquid saturation by 9.37 Pa. That establishes the water supply for the droplet pathway. It cannot tell us how many droplets freeze or whether the ice becomes visible. The air could take water from existing ice or supply it, since the ice margin spans −0.08 to +0.19 Pa.

**At 226.5 K both signs are uncertain.** Even the best liquid margin runs from −0.17 to +0.43 Pa. At fixed temperature a change in ambient vapor pressure shifts the whole line up or down by the same amount. That is enough to erase a small peak. A range alone gives no probability for either outcome.

<a id="theory-20.5.3-p3"></a>
**Temperature can use up the margin too.** Start again at 220 K and 102% RHi. Hold vapor pressure fixed and warm the air by just 0.16 K. The relative humidity falls to about 100%. To try a temperature `t`, calculate `102 * ice(220) / ice(t)`. At 219.5 and 220.5 K that gives 108.7% and 95.7%. Compare the second result with `show(220.5, 102)`. That call holds relative humidity fixed at 102% and changes vapor pressure instead. The saturation function `ice` works at both temperatures, while the mixing example starts at 220 K.

**Ask which surface an error refers to.** At 220 K, 102% over ice is 62% over liquid. An error of 5 points *over liquid* is about 8 points over ice, enough to widen the range to 94–110%.

### How often does the weather record find moist air?

<a id="theory-20.5.3-p4"></a>
How well do weather records place ice-supersaturated air? Driver and colleagues compared ERA5, a reconstruction of past weather, with humidity measured by airliners around North Atlantic storms. They averaged aircraft measurements over roughly 25 km to compare them with the model grid. Of the grid boxes where the aircraft data showed ice supersaturation, unadjusted ERA5 identified 34% [[7]](#era "Driver et al. (2025) · §7, p. 16424 · Share of observed ice-supersaturated regions diagnosed by unadjusted ERA5."). Turn the question around. Of the boxes ERA5 flagged, aircraft measurements confirmed about half [[7]](#era "Driver et al. (2025) · §5.2, p. 16421 · Precision of unscaled ERA5 against aircraft data.").

<a id="theory-20.5.3-p5"></a>
Lowering the flag to 90% recovered another 26–32 percentage points of the observed cases across the regions, with a loss of about 3 points in the share confirmed [[7]](#era "Driver et al. (2025) · §5.2, p. 16422 · Effect of a 90% threshold on recall and precision."). The lower cutoff also flagged more air that was below ice saturation. Ice does not start to grow at 90%. The study tested humidity estimates. Its scores cannot tell us what fraction of trails persisted.

### Persistence does not fix the sign of the forcing

<a id="theory-20.5.3-p6"></a>
Ice crystals trap outgoing infrared radiation, which warms, and reflect sunlight, which cools. At night the reflection is absent. Clouds below or around the trail also change its net effect [[1]](#review "Zhu et al. (2026) · p. 18262 · Longwave warming, shortwave cooling and background clouds."). Knowing that a trail survived to 24 minutes therefore gives neither the size nor the sign of its *radiative forcing*, the change it makes to the energy balance at the top of the atmosphere. We would also need its area, optical thickness, crystal sizes, surroundings and the hours of sunlight it met.

<a id="theory-20.5.3-p7"></a>
The global average also depends on how the atmosphere and land surface adjust before the global mean surface temperature responds. Including those rapid adjustments gives *effective radiative forcing*. For 2018 one assessment puts the global mean for contrail cirrus at +57 mW m⁻², with a 5–95% range of 17–98 [[1]](#review "Zhu et al. (2026) · p. 18261 · Global estimate for 2018, quoted from Lee et al. (2021), 5–95% range."). That average indicates warming across the fleet. A change in young ice after a switch of fuel or engine does not tell us how much the forcing changes. The surviving ice, its area and its surroundings come between them.

### How would we test the two flights outdoors?

<a id="theory-20.5.3-p8"></a>
Match the engine, fuel, thrust, pressure and temperature. Measure ambient vapor and temperature beside each trail and combine their uncertainties into a range for humidity over ice. Keep a pair only if the entire dry range lies below 100% and the entire moist range above it. At 90% and 110%, a bound of five points works. A bound of twelve points gives 78–102% and 98–122%. Even though twelve is smaller than the twenty-point gap, either flight could be on the wrong side.

First compare young ice sizes and counts at matched ages. Follow each wake as it moves, measuring local humidity and descent. To test growth, compare changes in the crystal size distribution and ice mass per unit of exhaust, allowing for mixing and crystals falling out. To test persistence, look for ice again at a stated age with a known detection limit. Two trails can remain visible just as long while crystals grow in one and shrink in the other.

<a id="theory-20.5.3-p9"></a>
**One last prediction.** Return to 226.5 K. The 110% flight cleared liquid saturation by 0.60 Pa at its best point. Lowering humidity to 90% removes 1.18 Pa of vapor pressure everywhere along the line. Which test does the drier flight pass?

Neither. Its best liquid margin is −0.58 Pa and the surrounding air is 0.59 Pa below ice saturation. Try `show(226.5, 90)`. At 220 K the humidity change reversed the ice growth tendency while both plumes crossed liquid saturation. Near the threshold, it can prevent the initial crossing too.

<a id="theory-20.5.3-p10"></a>
> To test whether the plume can supply liquid droplets, compare the mixing line with liquid saturation. To test whether existing ice will grow, compare the air around it with ice saturation. At 220 K the original 90% and 110% flights both clear the liquid threshold by more than 8 Pa, yet their surroundings fall 0.27 Pa below or above ice saturation. To establish persistence, look for ice at a stated later age. To establish warming or cooling, measure or model the radiation.

Part VII takes us to another atmosphere. [How long could a grain stay aloft in thinner air under weaker gravity](../planetary/suspension.md#theory-21.1)?

Return to the [index for Part VI](../parts/part-iv/subject-index.md) or [choose another reading path](../parts/part-iv/index.md).

## Sources

<a id="review"></a>
[1] Zhu et al. (2026). [From physics to AI: a multidisciplinary review of contrail prediction models](https://doi.org/10.5194/acp-26-18261-2026). *Atmospheric Chemistry and Physics* 26, 18261–18299. Pages 18261, 18262, 18264 and 18265.
[Return to volatile particles](#theory-20.5.1-p2), [the liquid pathway](#theory-20.5.1-p3), [the mixing slope](#theory-20.5.2-p6), [warming and cooling](#theory-20.5.3-p6) and [the global estimate](#theory-20.5.3-p7).

<a id="lean"></a>
[2] Voigt et al. (2026). [Substantial aircraft contrail formation at low soot emission levels](https://doi.org/10.1038/s41586-026-10286-0). *Nature* 652, 112–118. Pages 113–116, Figures 1–2 and Extended Data Tables 1–2. [Open copy](https://elib.dlr.de/216608/1/s41586-026-10286-0.pdf).
[Return to the two burning modes](#theory-20.5.1-p4), [the volatile particles](#theory-20.5.1-p6) and [the separate samples](#theory-20.5.1-p7).

<a id="satellite"></a>
[3] Woldhuis et al. (2026). [Observing formation and early evolution of contrails formed by IAGOS aircraft using high-resolution LEO satellite imagery](https://doi.org/10.5194/amt-19-6891-2026). *Atmospheric Measurement Techniques* 19, 6891–6920. §3.3.1, pp. 6903–6904.
[Return to the dated contrails](#theory-20.5.2-p16) and [the older group](#theory-20.5.2-p17).

<a id="wake"></a>
[4] Kleine et al. (2018). [In situ observations of ice particle losses in a young persistent contrail](https://doi.org/10.1029/2018GL079390). *Geophysical Research Letters* 45, 13553–13561. Pages 13553–13554 and 13556–13558. [Open copy](https://elib.dlr.de/124016/1/Kleine_et_al_GRL_2018.pdf).
[Return to the wake profile](#theory-20.5.2-p18) or [its ambient humidity](#theory-20.5.2-p19).

<a id="orbit"></a>
[5] Jones et al. (2012). [A methodology for in-situ and remote sensing of microphysical and radiative properties of contrails as they evolve into cirrus](https://doi.org/10.5194/acp-12-8157-2012). *Atmospheric Chemistry and Physics* 12, 8157–8175. Table 1, p. 8163, and pp. 8157, 8164 and 8172.
[Return to the two passes](#theory-20.5.2-p20) and [their limits](#theory-20.5.2-p21).

<a id="cirrus"></a>
[6] Li et al. (2023). [Upper-tropospheric slightly ice-subsaturated regions: frequency of occurrence and statistical evidence for the appearance of contrail cirrus](https://doi.org/10.5194/acp-23-2251-2023). *Atmospheric Chemistry and Physics* 23, 2251–2271. §2.1, p. 2253, §4, pp. 2264–2265, and Table 1, p. 2265.
[Return to the older ice](#theory-20.5.2-p22).

<a id="era"></a>
[7] Driver, Stettler and Gryspeerdt (2025). [The ice supersaturation biases limiting contrail modelling are structured around extratropical depressions](https://doi.org/10.5194/acp-25-16411-2025). *Atmospheric Chemistry and Physics* 25, 16411–16433. §5.2, pp. 16421–16422, and §7, p. 16424.
[Return to the weather record](#theory-20.5.3-p4) and [the 90% flag](#theory-20.5.3-p5).
