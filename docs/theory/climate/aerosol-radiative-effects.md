---
theorySection: true
theorySymbols:
  F: local-horizontal-flux@theory-9.1.1-p1
  τ: local-optical-depth@theory-9.1.1-p3
  ω: local-single-scattering-albedo@theory-9.1.1-p4
  β: local-upscatter-fraction@theory-9.1.1-p4
  R: local-reflected-fraction@theory-9.1.1-p5
  T: local-transmitted-fraction@theory-9.1.1-p5
  D: local-fraction-reaching-ground@theory-9.1.1-p7
  A: local-cloud-albedo@theory-9.1.3-p2
  N: number-concentration@theory-9.1.3-p3
  W: local-liquid-water-path@theory-9.1.3-p3
  f: local-cloud-fraction@theory-9.1.3-p6
  z: local-height-above-cloud-base@theory-9.1.3-p11
  H: local-cloud-thickness@theory-9.1.3-p11
  x: local-cosine-from-vertical@theory-9.1.2-p20
  k: local-two-stream-decay-rate@theory-9.1.2-p23
description: Put the same haze over dark ocean and a bright surface, follow 100 W m⁻² of sunlight to space, the ground and the air, and find when the column gains or loses energy.
---

# 9.1 Aerosol radiative effects and cloud adjustments

<a id="theory-9.1"></a>
<a id="theory-9.1-fig1"></a>
![The same smoky haze over two surfaces, with changes in net downward sunlight in watts per square meter. The numbers come from a simple model with diffuse light, for 100 arriving, and an upward arrow means less net downward sunlight. Over dark ocean the top changes by −1.7, the air by +1.5 and the ground by −3.2, so the column loses energy. Over a bright surface the top changes by +1.4, the air by +2.3 and the ground by −0.9, so the column gains energy.](../../images/aerosol-radiative-effects/toc.svg)

<a id="theory-9.1-p1"></a>
When do aerosols warm or cool a column? *Aerosols* are small particles suspended in air, and a *haze* is a layer of them. A *column* is the ground and all the air above it. Here it *warms* when it gains energy and *cools* when it loses it. How far its temperature moves is a question for §9.2. Spread a thin smoky haze over dark ocean, then put the same haze over a bright surface such as snow, and follow the sunlight with a simple one-layer model. In both places 100 W m⁻² reaches the top of the haze, arriving evenly from all directions. In both the ground receives less than before. Compared with the same column without haze, the ocean column loses **1.7 W m⁻²**. The column with the bright surface gains **1.4 W m⁻²**. The particles are identical, and so is the sunlight. How can a column gain energy while its ground goes dimmer?

## Knowledge graph

<a id="theory-9.1-fig2"></a>
![A map in three groups. A haze layer splits the light it intercepts. The scattered share, 85%, sends some light up, so the ground loses. The absorbed share, 15%, is light that was bound for the ground or for space, so the ground loses and the air gains. In the center, the change at the top equals ground plus air, which is the gain or loss of the whole column. Over dark ocean most of the absorbed light would have stayed, and −3.2 at the ground plus +1.5 in the air gives −1.7 at the top. Over a bright surface most of it would have escaped, and −0.9 plus +2.3 gives +1.4. Below, a scale of surface albedo shows the crossing, where the top change turns from loss to gain. In the simple model it is 0.33 for the smoky haze and 0.53 for the bright haze. A bar around each shows how far the Sun moves it, from overhead to 75° from the vertical, over 0.11 to 0.48 for the smoky haze and 0.18 to 0.74 for the bright haze. A link from the haze to the bottom group says that haze can change the cloud. There, prescribed changes alter a cloud covering 30% of a scene, with dark ground under the cloud, a cloud-free part that reflects 10%, and 100 arriving. Ten percent more droplets change the top by −0.23, droplets and five percent less water together by a net +0.08, and cover reduced from 30% to 29% on its own by +0.47 watts per square meter. A link back up notes that a cloud below haze acts as a bright surface.](../../images/aerosol-radiative-effects/graph.svg)

<a id="theory-9.1-p2"></a>
Start at the haze. Of the light it intercepts, the smoky haze scatters 85% and absorbs 15%. Scattering sends some of the light up and lets the rest continue down. Absorption stops light that was bound for the ground or for space, and the air keeps it. In our simple model both dim the ground, and only absorption adds energy to the air. The ground therefore loses and the air gains.

<a id="theory-9.1-p3"></a>
Add the ground and the air to get the change at the top, which is what the whole column gains or loses. Scattering costs the column light it would have kept. What absorption does depends on where the light was going. Over dark ocean most of it would have stayed in the column, so absorbing it in the air is mostly a transfer. Over a bright surface most of it would have escaped, so absorbing it is a gain. The fraction of light that a surface reflects is its *surface albedo*, and the surface albedo where the sign switches is the *crossing*. For the smoky haze the simple model puts the crossing at 0.33, but the Sun moves it from 0.11 when overhead to 0.48 when 75° from the vertical. Inside that range the Sun decides the sign, so do not use 0.33 as a threshold. The map adds a *bright haze*, which absorbs less and crosses at brighter surfaces.

<a id="theory-9.1-p4"></a>
A cloud plays two roles. Below the haze, it acts as a bright surface. It is also something the aerosol can alter. Leave out the haze’s own effect and take the partly cloudy scene in the map. Ten percent more droplets brighten the cloud, and the column loses energy. Remove 5% of its water too, and the two changes together leave a small net gain. Reduce only the cover, and the column gains, because a darker scene is uncovered. We choose these cloud changes and do not predict them. First, hold the clouds fixed. Where do −3.2, +1.5 and −1.7 come from?

<a id="theory-9.1.1"></a>
## 9.1.1 Surface and top-of-atmosphere perturbations

<a id="theory-9.1.1-p1"></a>
Count the sunlight that passes through each square meter of a horizontal plane, downward minus upward. This is the *net downward flux* $F$, in W m⁻². Keep the [sign convention of §II.3.5](../optics/radiative-transfer.md#theory-8.5.2-p5), but change the comparison. There we subtracted the flux at the bottom of one layer from the flux at its top. Now compare two columns with the same Sun, gases, surface and clouds, one with haze and one without. The change $\Delta F$ is the value with haze minus the value without. The assessment by the Intergovernmental Panel on Climate Change (IPCC) uses the same sign at the top of the atmosphere [[1]](#ar6 "Forster et al. (2021) · Box 7.1, Eq. 7.1, p. 931 · Effective radiative forcing as a change in net downward flux at the top of the atmosphere."). Some books and our [solar-flux guide](../../guide/optics/solar-flux.md#isolate-the-effect-of-adding-particles) report the change in *reflected* light, which has the opposite sign. Here a positive change always means that whatever lies below the plane keeps more energy.

<a id="theory-9.1.1-p2"></a>
We need three numbers. The change at the **top** of the haze is what the whole column below gains or loses. The gases in our column are transparent and do not scatter, so this is also the change at the top of the atmosphere. The change at the **ground** is what the surface gains or loses. By *ground* we mean whatever lies under the haze, which may be water, land, snow or, as an idealization [tested in §9.1.2](#theory-9.1.2-p33), a cloud deck. The difference between the two changes is what the **air** in the haze layer gains by absorbing.

### What one pass does

<a id="theory-9.1.1-p3"></a>
Our haze is thin, with a vertical [optical depth](../optics/population-extinction.md#theory-8.3.3-p1) of 0.05. Sunlight crosses it on the way down, and light reflected from the ground crosses it again on the way up. The returning light is spread over all angles. To treat both trips alike, we let the sunlight arrive evenly from all directions too. Such light follows slanted paths, on average twice as long as the vertical path through a thin layer. We replace that range of paths by one *effective* depth, twice the vertical depth, so $\tau=0.1$. In our model a fraction $1-e^{-\tau}$ of the light entering the haze is intercepted, here 9.5%. As a check, an exact average over the angles gives 9.0%, close enough for a haze this thin.

<a id="theory-9.1.1-p4"></a>
Of the intercepted light, a share $\omega$ is scattered and $1-\omega$ is absorbed. This $\omega$ is the [single-scattering albedo](../optics/cross-sections.md#theory-8.1.3-p20). Of the scattered light, a share $\beta$ turns back into the hemisphere it came from. That is the *upscatter fraction*, unrelated to the extinction coefficient written $\beta$ in §8.3. We use $\beta=0.25$. Haze particles scatter mostly forward, so it is below one half. Other particles need [their own value](#theory-9.1.2-p30).

<a id="theory-9.1.1-p5"></a>
Let $R_{\mathrm{lay}}$ be the fraction of entering light the layer reflects and $T_{\mathrm{lay}}$ the fraction it transmits, whether scattered forward or untouched [[2]](#sp "Seinfeld & Pandis (2016) · §24.1, pp. 972–973, Eq. 24.1 and Fig. 24.1 · Reflected, absorbed and transmitted fractions of an aerosol layer.").

<a id="theory-9.1.1-eq1"></a>
[Equation 9.1.1.1](#theory-9.1.1-eq1) · One pass through the haze

$$
\begin{aligned}
R_{\mathrm{lay}}&=\beta\,\omega\,(1-e^{-\tau}),\\
\text{absorbed}&=(1-\omega)(1-e^{-\tau}),\\
T_{\mathrm{lay}}&=1-R_{\mathrm{lay}}-(1-\omega)(1-e^{-\tau}).
\end{aligned}
$$

<a id="theory-9.1.1-p6"></a>
We follow two hazes. The *bright haze* has $\omega=0.95$. In one pass it reflects 2.26% of the light, absorbs 0.48% and transmits 97.26%. The *smoky haze* has $\omega=0.85$ and absorbs three times as much, 1.43%.

### What the bounces add

<a id="theory-9.1.1-p7"></a>
The ground reflects a fraction $R_{\mathrm{sfc}}$ of the light that reaches it, called its *surface albedo*. Some of that light escapes through the haze, some is absorbed on the way up, and some is turned back down for another try. Add every bounce. The total light arriving at the ground, as a fraction $D$ of the light arriving at the haze, is then a short expression. So is the fraction $R_{\mathrm{sys}}$ that haze and ground together return to space [[2]](#sp "Seinfeld & Pandis (2016) · §24.1, p. 973, Eqs. 24.2–24.5 · Reflections between the surface and the layer, summed.").

<a id="theory-9.1.1-eq2"></a>
[Equation 9.1.1.2](#theory-9.1.1-eq2) · Light at the ground and light returned to space

$$
\begin{aligned}
D&=\frac{T_{\mathrm{lay}}}{1-R_{\mathrm{sfc}}R_{\mathrm{lay}}},\\
R_{\mathrm{sys}}&=R_{\mathrm{lay}}+T_{\mathrm{lay}}R_{\mathrm{sfc}}D .
\end{aligned}
$$

<a id="theory-9.1.1-p8"></a>
Without haze, $D=1$ and the column returns $R_{\mathrm{sfc}}$. Let $F_0=100$ W m⁻² be the downward sunlight at the top of the haze, a round number chosen for illustration. Subtract the two columns to get the changes. Seinfeld and Pandis give the change at the top, with the opposite sign. We derived the budgets for the ground and the air from the same model.

<a id="theory-9.1.1-eq3"></a>
[Equation 9.1.1.3](#theory-9.1.1-eq3) · Changes at the three levels

$$
\begin{aligned}
\Delta F_{\mathrm{top}}&=-F_0\,(R_{\mathrm{sys}}-R_{\mathrm{sfc}}),\\
\Delta F_{\mathrm{ground}}&=-F_0\,(1-R_{\mathrm{sfc}})(1-D),\\
\Delta F_{\mathrm{air}}&=\Delta F_{\mathrm{top}}-\Delta F_{\mathrm{ground}} .
\end{aligned}
$$

<a id="theory-9.1.1-p9"></a>
Try the bright haze over land with an albedo of 0.15. The ground receives $D=0.976$ of the light instead of all of it, and the system returns 16.50% instead of 15%. The top changes by −1.499 W m⁻² and the ground by −2.044 W m⁻². The air gains the difference, 0.545 W m⁻². The code repeats this for both hazes over dark ocean (albedo 0.05), land (0.15) and a bright surface such as snow (0.60). It counts absorption in the air directly, so the assertion tests whether the budget closes.

```python
from math import exp

light_at_layer_top = 100  # W/m², illustrative
vertical_depth = 0.05  # enter a measured vertical optical depth here
optical_depth = 2 * vertical_depth  # effective tau for diffuse light
upscatter_fraction = 0.25  # beta, set by particle asymmetry (0.62 here)


def haze_changes(scattered_share, surface_albedo):
    """Return the change at the top, ground and air in W/m²."""
    intercepted = 1 - exp(-optical_depth)
    layer_reflection = upscatter_fraction * scattered_share * intercepted
    layer_absorption = (1 - scattered_share) * intercepted
    layer_transmission = 1 - layer_reflection - layer_absorption

    # Fraction of the incoming light that reaches the ground, all bounces
    light_at_ground = layer_transmission / (
        1 - surface_albedo * layer_reflection
    )
    reflected = layer_reflection + (
        layer_transmission * surface_albedo * light_at_ground
    )
    top = -light_at_layer_top * (reflected - surface_albedo)
    ground = light_at_layer_top * (1 - surface_albedo) * (light_at_ground - 1)
    air = light_at_layer_top * layer_absorption * (
        1 + surface_albedo * light_at_ground
    )
    return top, ground, air


surfaces = {"ocean": 0.05, "land": 0.15, "snow": 0.60}
hazes = {"bright haze": 0.95, "smoky haze": 0.85}  # omega

print("change, W/m²                   top  ground     air")
for haze, scattered_share in hazes.items():
    for surface, albedo in surfaces.items():
        top, ground, air = haze_changes(scattered_share, albedo)
        assert abs(top - ground - air) < 1e-12
        print(f"{haze:11s} {surface:13s} {top:+8.3f}{ground:+8.3f}{air:+8.3f}")
```

```text
change, W/m²                   top  ground     air
bright haze ocean           -1.996  -2.495  +0.499
bright haze land            -1.499  -2.044  +0.545
bright haze snow            +0.198  -0.560  +0.757
smoky haze  ocean           -1.688  -3.184  +1.496
smoky haze  land            -1.048  -2.683  +1.635
smoky haze  snow            +1.359  -0.906  +2.265
```

<a id="theory-9.1.1-p10"></a>
Look first at the ground. Every entry is negative. In this model, a haze always takes light from any surface that absorbs some of it. With a high Sun and a bright enough surface, resolved angles give exceptions, and [§9.1.2](#theory-9.1.2-p31) explains why. The air entries are all positive, because both hazes absorb. The top entries change sign, and only over the bright surface.

<details class="theory-proof">
<summary>Show full derivation · Sum the bounces and close the budget (Equations 9.1.1.4–9.1.1.5)</summary>

<a id="theory-9.1.1-p11"></a>
Let one unit of light enter the haze from above. A fraction $T_{\mathrm{lay}}$ reaches the ground. The ground returns $R_{\mathrm{sfc}}$ of it, and the haze sends $R_{\mathrm{lay}}$ of that back down. Each round trip multiplies the light by $R_{\mathrm{sfc}}R_{\mathrm{lay}}$, which is less than 1, so the series converges.

<a id="theory-9.1.1-eq4" tabindex="-1"></a>
[Equation 9.1.1.4](#theory-9.1.1-eq4) · Every arrival at the ground

$$
\begin{aligned}
D&=T_{\mathrm{lay}}\left[1+R_{\mathrm{sfc}}R_{\mathrm{lay}}+(R_{\mathrm{sfc}}R_{\mathrm{lay}})^2+\cdots\right]\\
&=\frac{T_{\mathrm{lay}}}{1-R_{\mathrm{sfc}}R_{\mathrm{lay}}} .
\end{aligned}
$$

<a id="theory-9.1.1-p12"></a>
The ground sends up $R_{\mathrm{sfc}}D$ in total. A fraction $T_{\mathrm{lay}}$ of that escapes and joins the $R_{\mathrm{lay}}$ reflected at first contact, which gives $R_{\mathrm{sys}}$. The ground keeps $(1-R_{\mathrm{sfc}})D$.

<a id="theory-9.1.1-p13"></a>
Now count the absorption in the air without using the other two budgets. The haze absorbs the fraction $1-R_{\mathrm{lay}}-T_{\mathrm{lay}}$ of the light entering from above, 1, and of the light entering from below, $R_{\mathrm{sfc}}D$. The definition of $D$ rearranges to $T_{\mathrm{lay}}=D-R_{\mathrm{sfc}}R_{\mathrm{lay}}D$. Expand the product and substitute this for the $T_{\mathrm{lay}}$ that stands alone.

<a id="theory-9.1.1-eq5" tabindex="-1"></a>
[Equation 9.1.1.5](#theory-9.1.1-eq5) · Absorption counted directly

$$
\begin{aligned}
\frac{\Delta F_{\mathrm{air}}}{F_0}&=(1-R_{\mathrm{lay}}-T_{\mathrm{lay}})(1+R_{\mathrm{sfc}}D)\\
&=1-R_{\mathrm{lay}}-T_{\mathrm{lay}}R_{\mathrm{sfc}}D-(1-R_{\mathrm{sfc}})D\\
&=(1-R_{\mathrm{sys}})-(1-R_{\mathrm{sfc}})D\\
&=\frac{\Delta F_{\mathrm{top}}-\Delta F_{\mathrm{ground}}}{F_0} .
\end{aligned}
$$

<a id="theory-9.1.1-p14"></a>
The third line reads as all the light minus what escapes minus what the ground keeps. The sum closes for any $\tau$, $\omega$, $\beta$ and $R_{\mathrm{sfc}}$. Closure tests the bookkeeping. It says nothing about whether one pass with a single $\tau$ and $\beta$ describes real haze.

</details>

### What the model leaves out

<a id="theory-9.1.1-p15"></a>
The model uses the same $\tau$ and $\beta$ for sunlight on its way down and for light returning from the ground. The textbook sets it up for an overhead Sun. We read $\tau$ and $\beta$ as averages over light from all directions, which suits both trips better. For a standard scattering pattern, the Henyey–Greenstein function, thin haze in diffuse light has $\beta=0.25$ when the [asymmetry parameter](../optics/phase-functions.md#theory-8.4.2-p2), which rises toward 1 as particles scatter more sharply forward, is about 0.62. For an overhead Sun the same particles send up a smaller share, about 11%. The model also lets light scatter only once per pass. We test both assumptions in §9.1.2.

<a id="theory-9.1.1-p16"></a>
What should we call these numbers? The IPCC assessment separates three quantities at the top of the atmosphere by what may respond [[1]](#ar6 "Forster et al. (2021) · §7.3.1, pp. 941–942 · Instantaneous, stratospherically adjusted and effective radiative forcing.").

| Name | What may respond to the aerosol |
| --- | --- |
| Instantaneous radiative forcing | Nothing |
| Stratospherically adjusted radiative forcing | Stratospheric temperature |
| Effective radiative forcing | Also the troposphere, water vapor and clouds, wherever the change does not depend on global surface temperature |

<a id="theory-9.1.1-p17"></a>
Our top values are closest to the first. They are instantaneous changes in sunlight for one stated column, with nothing else allowed to respond. A global estimate must also account for day and night, cloudy sky, the air above the haze, and the range of particles, wavelengths and Sun angles [[2]](#sp "Seinfeld & Pandis (2016) · §§24.1–24.3, pp. 974–978, Eqs. 24.10 and 24.23 · Clear fraction, transmission above the layer and daylight fraction."). None of those factors appears in our 100 W m⁻². For this one column a question remains. Why did the top change sign?

<a id="theory-9.1.2"></a>
## 9.1.2 Absorption, mixing state and albedo

<a id="theory-9.1.2-p1"></a>
Follow all 100 W m⁻² under the smoky haze. Each pair of rows below differs only by the haze. Before rounding, each row sums to 100 W m⁻².

| Column | To space | In the air | In the ground |
| --- | ---: | ---: | ---: |
| Dark ocean, clear | 5.00 | 0.00 | 95.00 |
| Dark ocean, smoky haze | 6.69 | 1.50 | 91.82 |
| Bright surface, clear | 60.00 | 0.00 | 40.00 |
| Bright surface, smoky haze | 58.64 | 2.26 | 39.09 |

<a id="theory-9.1.2-p2"></a>
All values are in W m⁻², rounded separately. Over the ocean the ground gives up 3.18. The air gains 1.50, and the other 1.69 goes to space. Over the bright surface the ground gives up only 0.91, yet the air gains 2.26. The ground cannot have supplied it all. The remaining 1.36 comes from light that was on its way out. The clear column sent 60 to space, and the hazy one sends 58.64.

<a id="theory-9.1.2-p3"></a>
That is how a column gains energy while its ground goes dimmer. Less light at the ground tells us what the surface lost. To learn what the column lost, we must look at the light that leaves the top. Over a bright surface most of the light is bound for space, and an absorbing haze can catch it on the way down or on the way back up.

### Where does the top change sign?

<a id="theory-9.1.2-p4"></a>
When $\tau\ll1$, keep only the terms proportional to $\tau$. The competition then reduces to two.

<a id="theory-9.1.2-eq1"></a>
[Equation 9.1.2.1](#theory-9.1.2-eq1) · Change at the top for a thin haze

$$
\Delta F_{\mathrm{top}}\approx -F_0\,\tau\left[\omega\beta\,(1-R_{\mathrm{sfc}})^2-2(1-\omega)R_{\mathrm{sfc}}\right] .
$$

<a id="theory-9.1.2-p5"></a>
The first term is the loss by scattering. On the way down, turning light upward costs the column only the part the surface would have absorbed, a fraction $1-R_{\mathrm{sfc}}$. On the way back up, the haze turns some reflected light down again, which restores a share $R_{\mathrm{sfc}}$ of that loss. Together the two leave $(1-R_{\mathrm{sfc}})^2$. The second term is the gain by absorption, and it matters only for light that would have escaped. The haze can catch that light twice, once before it reflects from the surface and once after, hence the factor of 2. For the bright haze over land, this gives −1.57 W m⁻², 4.5% stronger than the full expression.

<a id="theory-9.1.2-p6"></a>
Set the bracket to zero to find the *critical single-scattering albedo* [[2]](#sp "Seinfeld & Pandis (2016) · §24.1, p. 976, Eq. 24.15 · Critical single-scattering albedo for a thin layer.").

<a id="theory-9.1.2-eq2"></a>
[Equation 9.1.2.2](#theory-9.1.2-eq2) · Where the top change vanishes

$$
\omega_{\mathrm{crit}}=\frac{2R_{\mathrm{sfc}}}{\beta\,(1-R_{\mathrm{sfc}})^2+2R_{\mathrm{sfc}}} .
$$

<a id="theory-9.1.2-p7"></a>
In this thin-layer model, a haze with $\omega$ above this value makes the column lose energy at the top, and one below it makes the column gain. The incoming light and the optical depth both cancel. The surface albedo and the upscatter fraction remain. With $\beta=0.25$ the critical value is 0.31 over dark ocean, 0.62 over land and 0.97 over the bright surface. Both of our hazes lie above the first two and below the third. A single critical value of 0.85, widely used in the early 1980s to separate global warming from cooling [[3]](#bh "Bohren & Huffman (1983) · §14.2.6, p. 446 · The value 0.85 described as widely used at the time."), cannot serve every surface.

<details class="theory-proof">
<summary>Show full derivation · The thin-layer balance (Equations 9.1.2.3–9.1.2.4)</summary>

<a id="theory-9.1.2-p8"></a>
For small $\tau$, $1-e^{-\tau}\approx\tau$. Then $R_{\mathrm{lay}}\approx\omega\beta\tau$ and $T_{\mathrm{lay}}\approx1-\tau(1-\omega+\omega\beta)$. Put these into [Equation 9.1.1.2](#theory-9.1.1-eq2) in the form $R_{\mathrm{sys}}=R_{\mathrm{lay}}+T_{\mathrm{lay}}^2R_{\mathrm{sfc}}/(1-R_{\mathrm{sfc}}R_{\mathrm{lay}})$ and drop terms in $\tau^2$.

<a id="theory-9.1.2-eq3" tabindex="-1"></a>
[Equation 9.1.2.3](#theory-9.1.2-eq3) · Expand and collect

$$
\begin{aligned}
R_{\mathrm{sys}}-R_{\mathrm{sfc}}
&\approx\tau\left[\omega\beta-2R_{\mathrm{sfc}}(1-\omega+\omega\beta)+R_{\mathrm{sfc}}^2\,\omega\beta\right]\\
&=\tau\left[\omega\beta(1-R_{\mathrm{sfc}})^2-2(1-\omega)R_{\mathrm{sfc}}\right] .
\end{aligned}
$$

<a id="theory-9.1.2-p9"></a>
Multiply by $-F_0$ to get [Equation 9.1.2.1](#theory-9.1.2-eq1). This expansion is ours. The textbook’s Eq. 24.14 is printed without the factor $\tau$ and so gives only the sign, but its critical value agrees with ours. Setting the bracket to zero and solving for $\omega$ gives [Equation 9.1.2.2](#theory-9.1.2-eq2). The same expansion of the other two budgets shows why their signs do not change in this model.

<a id="theory-9.1.2-eq4" tabindex="-1"></a>
[Equation 9.1.2.4](#theory-9.1.2-eq4) · Ground and air for a thin haze

$$
\begin{aligned}
\Delta F_{\mathrm{ground}}&\approx-F_0\,\tau(1-R_{\mathrm{sfc}})\left[(1-\omega)+\omega\beta(1-R_{\mathrm{sfc}})\right],\\
\Delta F_{\mathrm{air}}&\approx F_0\,\tau(1-\omega)(1+R_{\mathrm{sfc}}) .
\end{aligned}
$$

<a id="theory-9.1.2-p10"></a>
The bracket for the ground is a sum of two nonnegative terms. The air change grows with $R_{\mathrm{sfc}}$ because reflected light passes through the haze again. With the full expression at $\tau=0.1$, the critical value over land falls slightly, from 0.624 to 0.616.

</details>

<a id="theory-9.1.2-p11"></a>
Now hold each haze fixed and brighten the surface from left to right. Look for the crossing, where the top curve reaches zero, and check what the other two curves do there. The bars above the curves look ahead. They show how far the crossing moves with the Sun, which we test under [“Where does the simple model fail?”](#theory-9.1.2-p19).

<a id="theory-9.1.2-fig1"></a>
![Two panels plot the simple model’s change in net downward sunlight against surface albedo for the bright haze and the smoky haze. In both, the ground curve stays below zero and the air curve stays above zero and climbs. The top curve rises from negative to positive, crossing zero at a surface albedo of 0.53 for the bright haze and 0.33 for the smoky haze. A bar above each panel’s curves shows where the angle-resolving solver puts that crossing, from an overhead Sun to a Sun 75° from the vertical. It spans 0.18 to 0.74 for the bright haze and 0.11 to 0.48 for the smoky haze.](../../images/aerosol-radiative-effects/balance.svg)

[**Figure 9.1.2.1.**](#theory-9.1.2-fig1) Changes in the simple model at the top, at the ground and in the air for 100 W m⁻² reaching a haze with effective depth $\tau=0.1$ and $\beta=0.25$, from [Equation 9.1.1.3](#theory-9.1.1-eq3). Left, the bright haze with $\omega=0.95$. Right, the smoky haze with $\omega=0.85$. Filled markers show the ocean, land and bright-surface cases. Open circles mark the simple model’s crossing, where the top change is zero. At every albedo the top curve is the sum of the other two. The bars with diamonds come from [Particula’s solver](#theory-9.1.2-p26) and show how far the crossing moves for the same particles over a surface that reflects evenly in all directions, from an overhead Sun to a low Sun 75° from the vertical. Within a bar, the height of the Sun decides the sign.

<a id="theory-9.1.2-p12"></a>
In the simple model the crossing is at 0.33 for the smoky haze and 0.53 for the bright haze. More absorption moves it toward darker surfaces. The crossing and $\omega_{\mathrm{crit}}$ describe one balance. At the crossing of a haze, its own $\omega$ is the critical value, apart from the small thin-layer error. Before running the next block, predict two cases. What does a haze that absorbs nothing do over the bright surface? What happens at the ground when the smoky haze sits right at its crossing? The code reuses `haze_changes` from the first block.

```python
def critical_scattered_share(surface_albedo):
    """Thin-layer value of omega where the top change is zero."""
    absorbed_term = 2 * surface_albedo
    scattered_term = upscatter_fraction * (1 - surface_albedo) ** 2
    return absorbed_term / (absorbed_term + scattered_term)


for surface, albedo in surfaces.items():
    critical = critical_scattered_share(albedo)
    print(f"{surface:13s} critical omega {critical:.3f}")

cases = {
    "no absorption, bright surface": (1.00, 0.60),
    "smoky, near its crossing": (0.85, 0.328),
}
print("\nchange, W/m²                      top  ground     air")
for name, (scattered_share, albedo) in cases.items():
    top, ground, air = haze_changes(scattered_share, albedo)
    print(f"{name:29s} {top:+8.3f}{ground:+8.3f}{air:+8.3f}")
```

```text
ocean         critical omega 0.307
land          critical omega 0.624
snow          critical omega 0.968

change, W/m²                      top  ground     air
no absorption, bright surface   -0.386  -0.386  +0.000
smoky, near its crossing        -0.002  -1.885  +1.883
```

<a id="theory-9.1.2-p13"></a>
Without absorption, the column in this model loses energy even over the bright surface. With [resolved angles and a high Sun](#theory-9.1.2-p31) it can gain. At the crossing, the top reads almost zero while the ground loses 1.9 W m⁻² and the air gains 1.9 W m⁻². A satellite that measured only the sunlight leaving the top would see almost no change. A [calculation with reference gas absorption and sunlight from 0.28 to 4 µm](../../guide/optics/solar-flux.md#isolate-the-effect-of-adding-particles) shows the same reversal. Its aerosol raises the *reflected* flux by 3.73 W m⁻² over ocean and lowers it by 3.36 W m⁻² over dusty ground. Those values are for about 1298 W m⁻² arriving under a nearly overhead Sun. In our sign and per 100 W m⁻² arriving, that column loses 0.29 W m⁻² over ocean and gains 0.26 over dusty ground.

### Does it matter how the soot is mixed?

<a id="theory-9.1.2-p14"></a>
Absorption sets the crossing, and it depends on more than the amount of absorbing material. *Mixing state* describes how materials are shared among particles. In an *external* mixture, soot and sulfate sit in separate particles. In an *internal* mixture each particle contains both. We evaluated one textbook’s formulas for a haze whose particle volume is 1% carbon, at a wavelength of 0.55 µm. As separate spheres of 0.05 µm radius beside clear spheres of 1.5 µm radius, the carbon leaves $\omega$ at about 0.91. Dispersed inside the large spheres, the same volume lowers it to about 0.79 [[3]](#bh "Bohren & Huffman (1983) · §14.2.6, pp. 444–446, Eqs. 14.2–14.3 · Same carbon volume as separate small spheres or dispersed in large ones. We evaluated the equations at 1.5 µm radius."). The same carbon absorbs more when it sits inside larger particles.

<a id="theory-9.1.2-p15"></a>
The size of the shift depends on the particles. In one calculation, soot and ammonium sulfate particles 0.5 µm in diameter were compared at 50% relative humidity and a wavelength of 530 nm. Internal mixing at fixed total mass raised absorption, lowered scattering and barely changed extinction [[2]](#sp "Seinfeld & Pandis (2016) · §24.6, pp. 985–987, Figs. 24.10–24.11 · Internal and external mixtures at fixed total mass."). A separate model of East Asian aerosol, with sulfate, organic carbon and black carbon over land, gave a shift in $\omega$ from 0.928 external to 0.905 internal at 500 nm and 80% relative humidity [[2]](#sp "Seinfeld & Pandis (2016) · §24.7, p. 988, Table 24.3 · Modeled single-scattering albedo at 500 nm and 80% relative humidity."). To see what that would do, put those two values into our haze over land and hold $\tau$ and $\beta$ fixed, with `haze_changes(0.928, 0.15)` and `haze_changes(0.905, 0.15)`.

<a id="theory-9.1.2-p28"></a>
Mixing the soot in eases the loss at the top from 1.40 to 1.30 W m⁻² and deepens the loss at the ground from 2.18 to 2.33, because the air keeps more. The crossing moves from a surface albedo of 0.47 to 0.42.

### Where does the simple model fail?

<a id="theory-9.1.2-p18"></a>
Particula’s `solve_shortwave` follows light at many angles and through repeated scattering, so it can test both simplifications. First give it the light our model assumes, arriving evenly from above. For the bright haze over land it finds −1.36 W m⁻² at the top. Our −1.50 is 10% too strong. At an effective depth of 0.5, or 0.25 vertically, the excess is 18%. Near the crossing a percentage misleads. For our two hazes over albedos from 0.05 to 0.80, the simple model’s top change lies 0.04 to 0.18 W m⁻² below the solver’s. For the smoky haze over an albedo of 0.30 the model gives −0.16 and the solver −0.03. Over 0.32 even the signs differ.

<a id="theory-9.1.2-p19"></a>
Now change only the Sun. Keep the same smoky haze, with the same particles and the same vertical depth of 0.05, and send the 100 W m⁻² straight down. At every Sun height we keep 100 W m⁻² crossing each horizontal square meter at the top, so no difference below comes from a weaker beam. Over land our model gives −1.05 W m⁻². The solver gives **+0.16 W m⁻²**. The column gains. A vertical beam crosses half the path that diffuse light does, and these particles turn only about 11% of its scattered light back up instead of 25%. Much less sunlight is scattered to space on the way in. The light reflected from the ground still spreads over all angles, so the haze catches it as before. A low Sun does the opposite. Its beam crosses a long path and more of it is turned up, so the loss grows.

<a id="theory-9.1.2-p26"></a>
The crossing therefore moves with the Sun. These are the crossings for our two hazes, over a surface that reflects evenly in all directions (a *Lambertian* surface) with the same albedo for every Sun.

| Light and method | Smoky haze | Bright haze |
| --- | ---: | ---: |
| Simple model, diffuse light | 0.33 | 0.53 |
| Solver, diffuse light | 0.31 | 0.51 |
| Solver, Sun overhead | 0.11 | 0.18 |
| Solver, Sun 75° from the vertical | 0.48 | 0.74 |

<details class="theory-proof">
<summary>Show a worked check · Resolve the angles and move the Sun (Equations 9.1.2.5–9.1.2.6)</summary>

<a id="theory-9.1.2-p20"></a>
Evenly spread light has the same radiance at every angle. Let $x$ be the cosine of the angle from vertical. A slanted path is longer by $1/x$, and each direction contributes to the horizontal flux in proportion to $x$. The average path through a thin layer, relative to the vertical one, follows from these two facts.

<a id="theory-9.1.2-eq5" tabindex="-1"></a>
[Equation 9.1.2.5](#theory-9.1.2-eq5) · Average slant of diffuse light

$$
\frac{\displaystyle\int_0^1\frac{1}{x}\,x\,dx}{\displaystyle\int_0^1x\,dx}=\frac{1}{1/2}=2 .
$$

<a id="theory-9.1.2-p21"></a>
So the diffuse case uses a vertical depth of 0.05 to match an effective $\tau=0.1$. With a Henyey–Greenstein asymmetry of 0.6243, single scattering of diffuse light in a thin layer gives $\beta\approx0.25$. We keep those particles and that depth when we move the Sun. We also try a *matched* overhead beam, which keeps an incoming path of depth 0.10 and $\beta\approx0.25$. That takes a vertical depth of 0.10 and an asymmetry of 0.3576. In every case 100 W m⁻² crosses each horizontal square meter, so the beam is stronger along its own direction when the Sun is low. The block reuses `haze_changes`.

```python
import numpy as np
from scipy.optimize import brentq

from particula.optics import (
    SolarInput,
    SpectralColumn,
    lambertian_surface,
    solve_shortwave,
)

wavelength = np.array([550e-9])  # m, a label for the prescribed optics
band_width = np.array([1.0])  # m, so 100 W/m²/m integrates to 100 W/m²
layer_edges = np.array([1000.0, 0.0])  # m


def solver_changes(
    vertical_depth, scattered_share, asymmetry, surface_albedo, sun=None
):
    """Return changes in W/m²; sun is degrees from vertical, None is diffuse."""
    phase_moments = (asymmetry ** np.arange(129))[None, None, :]
    haze = SpectralColumn(
        wavelength,
        layer_edges,
        np.array([[vertical_depth]]),
        np.array([[scattered_share]]),
        phase_moments,
    )
    if sun is None:
        light = SolarInput(wavelength, 1.0, 0.0, 100.0, band_width)
    else:
        sun_cosine = np.cos(np.radians(sun))
        beam = 100.0 / sun_cosine  # 100 W/m² on a horizontal plane
        light = SolarInput(wavelength, sun_cosine, beam, 0.0, band_width)
    surface = lambertian_surface(wavelength, surface_albedo)
    with_haze = solve_shortwave(haze, light, surface, streams=32)
    without_haze = solve_shortwave(haze.scaled(0), light, surface, streams=32)
    change = with_haze.difference(without_haze)
    top, ground = change.integrate(change.net_down)
    air = change.integrate(change.absorption)[0]
    return top, ground, air


print("change, W/m²                       top  ground     air")
for name, settings in {
    "diffuse, bright haze, 0.15": (0.05, 0.95, 0.6243, 0.15),
    "overhead, smoky haze, 0.15": (0.05, 0.85, 0.6243, 0.15, 0),
    "matched beam, smoky, 0.30": (0.10, 0.85, 0.3576, 0.30, 0),
    "matched beam, smoky, 0.80": (0.10, 0.85, 0.3576, 0.80, 0),
}.items():
    top, ground, air = solver_changes(*settings)
    print(f"{name:30s} {top:+8.3f}{ground:+8.3f}{air:+8.3f}")
for albedo in (0.15, 0.30):
    top, ground, air = haze_changes(0.85, albedo)
    name = f"simple model, smoky, {albedo:.2f}"
    print(f"{name:30s} {top:+8.3f}{ground:+8.3f}{air:+8.3f}")

def crossing(vertical_depth, scattered_share, asymmetry, sun=None):
    """Return the albedo of zero top change, or the sign up to 0.99."""

    def top_change(albedo):
        return solver_changes(
            vertical_depth, scattered_share, asymmetry, albedo, sun
        )[0]

    try:
        return f"{brentq(top_change, 0, 0.99):.3f}"
    except ValueError:  # same sign at both ends
        return "gain" if top_change(0.5) > 0 else "loss"


print("\nsurface albedo at the crossing  smoky  bright")
for name, depth, asymmetry, sun in (
    ("diffuse", 0.05, 0.6243, None),
    ("Sun overhead", 0.05, 0.6243, 0),
    ("Sun 75 degrees from vertical", 0.05, 0.6243, 75),
    ("matched overhead beam", 0.10, 0.3576, 0),
):
    smoky, bright = (crossing(depth, w, asymmetry, sun) for w in (0.85, 0.95))
    print(f"{name:30s} {smoky:>6s} {bright:>7s}")
print("\nomega 0.99, Sun overhead:", crossing(0.05, 0.99, 0.6243, 0))
print("omega 0.99, Sun at 75 degrees:", crossing(0.05, 0.99, 0.6243, 75))
```

```text
change, W/m²                       top  ground     air
diffuse, bright haze, 0.15       -1.360  -1.930  +0.570
overhead, smoky haze, 0.15       +0.158  -0.831  +0.989
matched beam, smoky, 0.30        +0.932  -1.544  +2.476
matched beam, smoky, 0.80        +4.027  +0.067  +3.961
simple model, smoky, 0.15        -1.048  -2.683  +1.635
simple model, smoky, 0.30        -0.159  -2.002  +1.843

surface albedo at the crossing  smoky  bright
diffuse                         0.306   0.511
Sun overhead                    0.111   0.182
Sun 75 degrees from vertical    0.484   0.737
matched overhead beam           0.197   0.301

omega 0.99, Sun overhead: 0.240
omega 0.99, Sun at 75 degrees: 0.929
```

<a id="theory-9.1.2-p27"></a>
The matched beam is a different haze, with twice the vertical depth and particles that scatter less sharply forward. It keeps the simple model’s inputs on the way in, so any difference comes from what the model leaves out. Over a surface of albedo 0.30, our model gives −0.16 W m⁻² for the smoky $\omega$ and the solver gives +0.93 W m⁻². The beam goes straight down, but the ground reflects light at all angles. On those longer return paths the haze absorbs more light. It also scatters more of it back toward the ground, where some is absorbed. Both effects reduce the light that escapes, and our single $\tau$ and $\beta$ understate both.

<a id="theory-9.1.2-p22"></a>
With the matched overhead beam over a surface of albedo 0.80, even the ground gains slightly, by 0.07 W m⁻². In our model the ground can never gain. Here, light scattered back and forth between the haze and the bright ground makes up for more than the haze removes. The same route lets a haze that absorbs nothing give a gain. For this matched beam, with $\omega=1$ and an albedo of 0.60, `solver_changes(0.10, 1.0, 0.3576, 0.60, 0)` returns +0.47 W m⁻² at both the top and the ground, where our model gives −0.39.

<a id="theory-9.1.2-p23"></a>
Repeated scattering can be isolated with an analytic solution that keeps two vertical streams, one up and one down, and the same $\tau$ and $\beta$. Each stream loses the fraction $1-\omega+\omega\beta$ of itself per unit effective depth and gains $\omega\beta$ of the other. Solving that pair of equations with no light entering from below gives a layer in which light may scatter any number of times. Here $k$ is the rate at which light dies away with depth.

<a id="theory-9.1.2-eq6" tabindex="-1"></a>
[Equation 9.1.2.6](#theory-9.1.2-eq6) · One pass with repeated scattering

$$
\begin{aligned}
k&=\sqrt{(1-\omega)(1-\omega+2\omega\beta)},\\
R_{\mathrm{lay}}&=\frac{\omega\beta\,\sinh k\tau}{k\cosh k\tau+(1-\omega+\omega\beta)\sinh k\tau},\\
T_{\mathrm{lay}}&=\frac{k}{k\cosh k\tau+(1-\omega+\omega\beta)\sinh k\tau} .
\end{aligned}
$$

<a id="theory-9.1.2-p29"></a>
Put these into [Equation 9.1.1.2](#theory-9.1.1-eq2). For the bright haze over land, the simple model is then 5% too weak at an effective $\tau=0.27$ and 10% too weak at an effective $\tau=0.55$. To repeat the diffuse comparison at another depth, change `vertical_depth` in the first block and pass the same value to `solver_changes`. A vertical depth of 0.25 gives the 18% quoted above. Angles and repeated scattering push the error in opposite directions here. At a vertical depth of 1, an effective $\tau=2$, the total error is only 1.7%, because the two nearly cancel. That small error does not mean the model has become accurate.

</details>

<a id="theory-9.1.2-p31"></a>
Why can resolved angles give a gain at the ground, or a gain with no absorption at all? Under a high Sun, light comes in on a short path and little of it is turned back. The light reflected from the ground leaves on longer, slanted paths, so the haze turns a larger share of it back down. Some light is trapped between haze and ground, and the ground gets another chance to absorb it. If the surface is bright enough, that return outweighs the first loss. For a haze of our particles that absorbs nothing, under an overhead Sun, the gain begins at an albedo of only 0.26, at the top and at the ground alike. With absorption, the ground begins to gain at 0.39 under the bright haze and 0.68 under the smoky one. With the Sun 60° from the vertical, or in diffuse light, we found no such gains below an albedo of 0.97.

### Apply this to another column

<a id="theory-9.1.2-p24"></a>
Compare your surface with the whole range of crossings and not with the simple one alone. Below 0.11 our smoky haze costs the column energy for every Sun from overhead to 75° from the vertical, and above 0.48 it adds energy. The bright haze needs a surface below 0.18 or above 0.74, so even our bright surface at 0.60 lies inside its range. There it gains 0.74 W m⁻² under an overhead Sun and loses 0.87 at 75°. The smoky haze that opened this section keeps its signs over ocean and over the bright surface within those Suns, but not its sizes. Per 100 W m⁻² arriving, its ocean loss runs from 0.26 overhead to 4.3 at 75°. A lower Sun pushes it higher still.

<a id="theory-9.1.2-p30"></a>
1. **Collect the inputs.** You need the vertical optical depth, $\omega$, the asymmetry parameter, the surface albedo and the lowest Sun of interest. The asymmetry sets $\beta$. In diffuse light, Henyey–Greenstein particles with asymmetry 0.5, 0.6, 0.7 and 0.8 have $\beta$ of about 0.30, 0.26, 0.21 and 0.16.
2. **Make a first estimate.** Put $\beta$ and your surface albedo into [Equation 9.1.2.2](#theory-9.1.2-eq2). An $\omega$ above $\omega_{\mathrm{crit}}$ suggests loss, and below it, gain. Steps 3 and 4 can overrule this.
3. **Find the range of crossings.** Run the first block and the worked check above. Then call `crossing(vertical_depth, omega, asymmetry, sun)` with `sun` at 0, overhead, and at your lowest Sun. It searches albedos from 0 to 0.99 and returns `loss` or `gain` if the sign is the same at both ends.
4. **Decide.** A surface darker than the whole range means loss and a brighter one means gain, for those Suns. If the lowest Sun returns `loss`, the range has no upper end below 0.99. Inside the range, run `solver_changes` for the Sun you have. A whole day’s sign needs each Sun height’s result weighted by the sunlight arriving then. This section stops at single Sun heights.

<a id="theory-9.1.2-p32"></a>
Try a haze with $\omega=0.90$ over desert with an albedo of 0.35, keeping our depth and particles. The critical value is 0.87, so the simple model says loss, −0.26 W m⁻². The crossings run from 0.14 to 0.59, and 0.35 lies inside. The solver gives +0.64 W m⁻² under an overhead Sun and −1.96 at 75°. With $\omega=0.99$ over snow of albedo 0.80, the crossings run from 0.24 to 0.93. The column gains 0.36 overhead and loses 0.60 at 75°.

<a id="theory-9.1.2-p33"></a>
These ranges assume an evenly reflecting surface. A real cloud deck is not one. Its albedo rises as the Sun sinks, and it sends light back unevenly. We put each haze above a resolved, nonabsorbing cloud of vertical depth 10 and asymmetry 0.85, over ocean of albedo 0.05. With the Sun at 75° the bright haze then *gains* 1.08 W m⁻², while over an even surface of the same albedo, 0.71, it loses 0.16. With the Sun overhead the shift reverses, −0.03 over the cloud against +0.53 (albedo 0.44). The smoky haze gained over this cloud at every Sun we tried. For haze above cloud, resolve the cloud as a layer too.

<a id="theory-9.1.2-p25"></a>
The model also stops before the air responds. Extinction by black carbon reduces sunlight at the surface at once, yet a cloud textbook reports a *positive* effective forcing there, because the heating of the air is then felt below [[4]](#lm "Lohmann & Mahrt (2026) · §12.1.1, p. 404 · Black carbon at the surface, instantaneous against effective forcing."). What if the haze changes the clouds?

<a id="theory-9.1.3"></a>
## 9.1.3 Cloud adjustments

<a id="theory-9.1.3-p1"></a>
Remove the haze layer’s own effect and let the aerosol work through the cloud. Some particles serve as seeds for cloud droplets. If more particles become droplets while the cloud keeps the same water and the same thickness, each droplet is smaller. Many small droplets have more total area than a few large ones, so the cloud reflects more. This is the brightening credited to Twomey [[2]](#sp "Seinfeld & Pandis (2016) · §24.8, pp. 990 and 994–995, Eqs. 24.36–24.40 · Droplet number and cloud albedo at fixed water and thickness, with credit to Twomey.").

<a id="theory-9.1.3-p2"></a>
Two links connect droplets to reflected light. Work backward from the light. The *cloud albedo* $A$ is the fraction of sunlight the cloud reflects. Let $\tau_{\mathrm{cld}}$ be the ordinary vertical optical depth of the cloud, not a doubled effective depth like the haze’s $\tau$. For a cloud that absorbs nothing, a two-stream estimate gives $A=\tau_{\mathrm{cld}}/(\tau_{\mathrm{cld}}+7.7)$ [[2]](#sp "Seinfeld & Pandis (2016) · §24.8, p. 994, Eqs. 24.37–24.38 · Two-stream albedo of a nonabsorbing cloud."). It follows only light going up and light going down. The 7.7 belongs to an asymmetry parameter of 0.85, higher than for our haze because droplets scatter more sharply forward. It rounds $2/[\sqrt3\,(1-0.85)]$, about 7.698, which the calculation uses.

<a id="theory-9.1.3-p3"></a>
The second link is the optical depth itself. Let $N$ be the number of droplets per volume of air, in m⁻³, and let $W$ be the *liquid water path*, the mass of liquid water above each square meter, in kg m⁻². We take $N$ uniform with height and let the water per volume of air rise in proportion to height above cloud base, with the same gradient in every case. A change in $W$ then changes the cloud’s thickness, and the optical depth grows as $N^{1/3}W^{5/6}$ [[2]](#sp "Seinfeld & Pandis (2016) · §24.8, p. 998, Eqs. 24.45–24.46 · Optical depth of a cloud with water content increasing with height.").

<a id="theory-9.1.3-eq1"></a>
[Equation 9.1.3.1](#theory-9.1.3-eq1) · From droplets and water to cloud albedo

$$
\begin{aligned}
A&=\frac{\tau_{\mathrm{cld}}}{\tau_{\mathrm{cld}}+7.7},\\
\tau_{\mathrm{cld}}&\propto N^{1/3}\,W^{5/6} .
\end{aligned}
$$

<a id="theory-9.1.3-p4"></a>
The power of water depends on what kind of cloud we hold in mind. If the cloud’s thickness is fixed instead, it is 2/3 rather than 5/6. The power of droplet number is 1/3 in both. Combine the two links to get the change in albedo for small relative changes.

<a id="theory-9.1.3-eq2"></a>
[Equation 9.1.3.2](#theory-9.1.3-eq2) · Droplets and water, side by side

$$
\Delta A\approx A(1-A)\left[\tfrac13\,\Delta\ln N+\tfrac56\,\Delta\ln W\right] .
$$

<a id="theory-9.1.3-p5"></a>
Water carries two and a half times the weight of droplet number. In this cloud a 10% rise in droplets is therefore undone by a water loss of only 3.74%. At fixed thickness it would take 4.65%. The factor $A(1-A)$ is largest at $A=0.5$, so clouds of middling brightness respond most.

### Let the cloud respond

<a id="theory-9.1.3-p6"></a>
The scene is new, so set its terms. *Ground* means the surface again, no longer a cloud deck. Cloud with vertical depth $\tau_{\mathrm{cld}}=10$, so $A=0.565$, covers a fraction $f=0.30$ of the area. The cloud-free part has a surface albedo $R_{\mathrm{clr}}=0.10$, a new value between our ocean and land. We take the ground under the cloud as dark, so it adds no reflected light. Again 100 W m⁻² arrives, but it carries no Sun angle, because the formula for $A$ has none. Nothing in this scene absorbs in the air, so the ground gains or loses whatever the top does. The change at the top has two parts.

<a id="theory-9.1.3-eq3"></a>
[Equation 9.1.3.3](#theory-9.1.3-eq3) · Brighter cloud and more cloud

$$
\Delta F_{\mathrm{top}}\approx-F_0\left[f\,\Delta A+(A-R_{\mathrm{clr}})\,\Delta f\right] .
$$

<a id="theory-9.1.3-p7"></a>
The first part changes the brightness of the cloud and the second its extent. The equation assumes dark ground under the cloud. Over bright ground, use the albedo of cloud and ground together in place of $A$, from [Equation 9.1.1.2](#theory-9.1.1-eq2) with $R_{\mathrm{lay}}=A$ and $T_{\mathrm{lay}}=1-A$. Let the whole scene lie over ice, so the cloud-free part has $R_{\mathrm{clr}}=0.70$ instead of 0.10. Cloud and ice together reflect 0.784, and reducing cover from 0.30 to 0.29 gives $-F_0\,(0.784-0.70)(-0.01)=+0.08$ W m⁻². We *prescribe*, or choose, the changes in droplets, water and cover. The values below come from the full expressions in the worked check.

<a id="theory-9.1.3-p8"></a>
With water and cover fixed, 10% more droplets cost the column 0.23 W m⁻². Let the cloud also lose 5% of its water and the sign turns, to a gain of 0.08 W m⁻². At fixed cloud thickness the same changes give only 0.02 W m⁻², so this case sits close to balance and its size depends on how the water is lost. Let the cloud gain 5% of its water instead and the loss more than doubles, to 0.53 W m⁻². Reducing cover from 0.30 to 0.29 gains 0.47 W m⁻² on its own, about twice what the extra droplets cost.

<a id="theory-9.1.3-p21"></a>
That ratio belongs to the formula. When Particula’s solver supplies the cloud albedo instead, still over dark ground, an overhead Sun gives $A=0.42$. The droplets then cost 0.28 W m⁻² and the lost cover gains 0.32, only 1.2 times as much. With the Sun 75° from the vertical the ratio is about 4. The signs of all three cases stay the same at the Suns we tried, and the sizes do not.

<a id="theory-9.1.3-p9"></a>
Changes in water and cover that follow the change in droplets are *cloud adjustments*. Smaller droplets collide and form drizzle less readily, which can keep water in the cloud. They can also speed up drying as the cloud mixes with the air around it [[2]](#sp "Seinfeld & Pandis (2016) · §24.8, pp. 997–998 · Drizzle suppression and entrainment drying as opposite water responses."). The two pull $W$ in opposite directions, so either is possible. To follow what the water carries, distinguish [evaporation below the cloud from deposition at the ground](../clouds/cloud-processing-wet-deposition.md#theory-6.4-p1).

<details class="theory-proof">
<summary>Show full derivation · Where 1/3 and 5/6 come from (Equations 9.1.3.4–9.1.3.5)</summary>

<a id="theory-9.1.3-p10"></a>
Droplets are much larger than the wavelength of sunlight, so each removes light in proportion to its cross-sectional area. At a given height, suppose all droplets have the same radius.

<a id="theory-9.1.3-p11"></a>
Let $L$ be the liquid water per volume of air, $r$ the droplet radius, $z$ the height above cloud base and $H$ the thickness of the cloud. Water per volume goes as $L\propto Nr^3$, so $r\propto(L/N)^{1/3}$. Extinction per meter goes as $Nr^2\propto N^{1/3}L^{2/3}$. Let $L$ rise in proportion to $z$, with the same gradient in every cloud we compare, and let $N$ be the same at every height. Then add up the layers.

<a id="theory-9.1.3-eq4" tabindex="-1"></a>
[Equation 9.1.3.4](#theory-9.1.3-eq4) · Add extinction and water through the cloud

$$
\begin{aligned}
\tau_{\mathrm{cld}}&\propto N^{1/3}\int_0^H z^{2/3}\,dz\propto N^{1/3}H^{5/3},\\
W&\propto\int_0^H z\,dz\propto H^2 .
\end{aligned}
$$

<a id="theory-9.1.3-p12"></a>
The second line gives $H\propto W^{1/2}$, and the first becomes $N^{1/3}W^{5/6}$. If $H$ is fixed instead, then $L\propto W$ at every height and the power is 2/3. For the albedo, differentiate the first line of [Equation 9.1.3.1](#theory-9.1.3-eq1).

<a id="theory-9.1.3-eq5" tabindex="-1"></a>
[Equation 9.1.3.5](#theory-9.1.3-eq5) · Albedo response to optical depth

$$
\frac{dA}{d\ln\tau_{\mathrm{cld}}}
=\frac{7.7\,\tau_{\mathrm{cld}}}{(\tau_{\mathrm{cld}}+7.7)^2}
=A(1-A) .
$$

<a id="theory-9.1.3-p13"></a>
Multiply by $d\ln\tau_{\mathrm{cld}}=\tfrac13\,d\ln N+\tfrac56\,d\ln W$ to get [Equation 9.1.3.2](#theory-9.1.3-eq2). The albedo formula has its own limit. At the same vertical depth of 10 and the same asymmetry, over a black surface, Particula’s solver gives 0.42 for an overhead beam and 0.54 for diffuse light. The formula gives 0.565 for every illumination.

</details>

<details class="theory-proof">
<summary>Show a worked check · Change droplets, water and cover (Equation 9.1.3.6)</summary>

<a id="theory-9.1.3-p17"></a>
Subtract the two scene albedos without assuming small changes. A third term appears, because the cover that disappears has the new cloud albedo.

<a id="theory-9.1.3-eq6" tabindex="-1"></a>
[Equation 9.1.3.6](#theory-9.1.3-eq6) · The full change in the scene

$$
\Delta F_{\mathrm{top}}=-F_0\left[f\,\Delta A+(A-R_{\mathrm{clr}})\,\Delta f+\Delta f\,\Delta A\right] .
$$

<a id="theory-9.1.3-p18"></a>
The code gets the same result by comparing the scene albedos directly. The last line gives the water loss that cancels the extra droplets.

```python
light_at_cloud_top = 100  # W/m², illustrative
starting_optical_depth = 10
starting_cover = 0.30
clear_albedo = 0.10


def scene_albedo(droplet_ratio=1, water_ratio=1, cover=starting_cover):
    """Return the area-weighted albedo of cloudy and clear parts."""
    optical_depth_ratio = droplet_ratio ** (1 / 3) * water_ratio ** (5 / 6)
    cloud_optical_depth = starting_optical_depth * optical_depth_ratio
    cloud_albedo = cloud_optical_depth / (cloud_optical_depth + 7.698)
    return cover * cloud_albedo + (1 - cover) * clear_albedo


def cloud_change(**prescribed):
    """Return the change in net downward flux at the top in W/m²."""
    return -light_at_cloud_top * (scene_albedo(**prescribed) - scene_albedo())


print("change at the top, W/m²")
for name, prescribed in {
    "droplets +10%": {"droplet_ratio": 1.10},
    "water -5%": {"water_ratio": 0.95},
    "cover 0.30 to 0.29": {"cover": 0.29},
    "droplets +10%, water -5%": {"droplet_ratio": 1.10, "water_ratio": 0.95},
    "droplets +10%, water +5%": {"droplet_ratio": 1.10, "water_ratio": 1.05},
    "droplets +10%, cover 0.29": {"droplet_ratio": 1.10, "cover": 0.29},
}.items():
    print(f"{name:26s} {cloud_change(**prescribed):+.3f}")
print(f"water that cancels +10%: {100 * (1.10 ** -0.4 - 1):+.2f}%")
```

```text
change at the top, W/m²
droplets +10%              -0.234
water -5%                  +0.316
cover 0.30 to 0.29         +0.465
droplets +10%, water -5%   +0.081
droplets +10%, water +5%   -0.531
droplets +10%, cover 0.29  +0.239
water that cancels +10%: -3.74%
```

</details>

### What has been assessed for the globe?

<a id="theory-9.1.3-p14"></a>
How do these compare with assessed changes for the whole globe? The IPCC reports *effective* radiative forcing, with our sign, the last row of the [table in §9.1.1](#theory-9.1.1-p16), while our column values are closest to the first row. From 1750 to 2014, as a global mean with 5–95% ranges, direct interaction with radiation contributes −0.3 ± 0.3 W m⁻² and interaction with clouds −1.0 ± 0.7 W m⁻² [[1]](#ar6 "Forster et al. (2021) · §7.3.3.4, p. 955 · Effective radiative forcing for 2014 relative to 1750.").

<a id="theory-9.1.3-p19"></a>
A separate, satellite-based estimate covers liquid clouds only and splits the cloud effect into three parts [[1]](#ar6 "Forster et al. (2021) · §7.3.3.2.1, pp. 952–953 · Satellite-based terms for liquid clouds.").

| Part | W m⁻² | Confidence |
| --- | ---: | --- |
| Droplet number, before any adjustment | −0.7 ± 0.5 | Medium |
| Cloud fraction | −0.5 ± 0.4 | Medium |
| Liquid water path | **+0.2 ± 0.2** | Low |

<a id="theory-9.1.3-p20"></a>
The positive water term corresponds to a net loss of water, which opposes the brightening, but with low confidence. The three add to −1.0 ± 0.7 W m⁻², which happens to match the assessed cloud value above but is a different estimate. Its studies end in slightly different years, generally between 2010 and 2020 [[1]](#ar6 "Forster et al. (2021) · §7.3.3, p. 949 · End years of the observation-based studies.").

<a id="theory-9.1.3-p15"></a>
These values average over the whole globe and all hours, and they include responses we left out. They are context for our column and cannot test it. Which cloud property carries most of the adjustment is unresolved. Climate models put most of it in the water path, with a net loss of energy, while satellite studies put most of it in cloud fraction [[1]](#ar6 "Forster et al. (2021) · §7.3.3.2, p. 953 · Models and satellites assign the adjustment to different cloud properties.").

> When do aerosols warm or cool a column? Compare two amounts of sunlight. One is light the column would have kept, which the haze scatters to space. The other is light that would have escaped, which the haze absorbs or sends back to be absorbed at the ground. If the first is larger the column loses energy, and if the second is larger it gains. A darker surface favors a loss. A brighter surface or a more absorbing haze favors a gain. The height of the Sun can tip the balance. In our simple model the ground grows dimmer either way, and the air gains the difference between the change at the top and the change at the ground. If the aerosol also changes a cloud, we must know how its water and cover respond before we can give the sign.

<a id="theory-9.1.3-p16"></a>
Gain and loss here mean changes in the rate of solar energy absorbed per square meter, in W m⁻². We left out thermal infrared radiation. The sign is settled only for a surface outside the haze’s own [range of crossings](#theory-9.1.2-p24). That range covers surface albedos from 0.11 to 0.48 for our smoky haze and from 0.18 to 0.74 for the bright haze, for Suns down to 75° from the vertical and an evenly reflecting surface. Inside the range, and above a real cloud, resolve the angles. A change in flux is not yet a change in temperature. How far does the temperature move in response, and how long does it take? The next section, [§9.2](forcing-sensitivity-feedback.md#theory-9.2-p1), takes up climate forcing, sensitivity and feedback.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="ar6"></a>
[1] Piers Forster et al. (2021). “The Earth’s Energy Budget, Climate Feedbacks, and Climate Sensitivity.” In *Climate Change 2021: The Physical Science Basis*, Cambridge University Press, pp. 923–1054. [doi:10.1017/9781009157896.009](https://doi.org/10.1017/9781009157896.009). Box 7.1, p. 931, §7.3.1, pp. 941–942, and §7.3.3, pp. 949–955. Return to [the sign](#theory-9.1.1-p1), [the three forcings](#theory-9.1.1-p16), [the assessed values](#theory-9.1.3-p14), [the satellite terms](#theory-9.1.3-p19), [their dates](#theory-9.1.3-p20) or [the unresolved adjustments](#theory-9.1.3-p15).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §§24.1–24.3, pp. 972–978, Eqs. 24.1–24.5, 24.10, 24.15 and 24.23, §24.6, pp. 985–987, §24.7, p. 988, Table 24.3, and §24.8, pp. 990–998, Eqs. 24.36–24.40 and 24.45–24.46. Return to [one pass](#theory-9.1.1-p5), [the bounces](#theory-9.1.1-p7), [the global factors](#theory-9.1.1-p17), [the critical value](#theory-9.1.2-p6), [mixing state](#theory-9.1.2-p15), [droplet number](#theory-9.1.3-p1), [cloud albedo](#theory-9.1.3-p2), [cloud optical depth](#theory-9.1.3-p3) or [the water response](#theory-9.1.3-p9).

<a id="bh"></a>
[3] Craig F. Bohren and Donald R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). Pages refer to the 1998 paperback edition. §14.2.6, pp. 444–446, Eqs. 14.2–14.3. Return to [the carbon comparison](#theory-9.1.2-p14) or [the value 0.85](#theory-9.1.2-p7).

<a id="lm"></a>
[4] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). §12.1.1, p. 404. Return to [black carbon at the surface](#theory-9.1.2-p25).
