---
theorySection: true
theorySymbols:
  r: local-range@theory-10.27.1-p1
  c: local-speed-of-light@theory-10.27.1-p1
  t: local-travel-time@theory-10.27.1-p1
  β: local-backscatter-coefficient@theory-10.27.1-p3
  σ: local-extinction-coefficient@theory-10.27.1-p3
  T: local-one-way-transmission@theory-10.27.1-p4
  P: local-counts-per-bin@theory-10.27.1-p4
  C: local-calibration-constant@theory-10.27.1-p4
  O: local-overlap@theory-10.27.1-p4
  k: local-inverse-lidar-ratio@theory-10.27.2-p3
  ω: local-scattered-share@theory-10.27.2-p2
  p: local-phase-function@theory-10.27.2-p2
  N: local-photons-per-pulse@theory-10.27.1-p6
  A: local-receiver-area@theory-10.27.1-p7
  f: local-detected-fraction@theory-10.27.1-p7
  X: local-range-corrected-signal@theory-10.27.1-p10
  ε: local-relative-signal-error@theory-10.27.1-p18
  δ: local-small-error@theory-10.27.1-p18
  M: local-signal-counts@theory-10.27.1-p21
  B: local-background-counts@theory-10.27.1-p21
  S: local-lidar-ratio@theory-10.27.2-p1
  π: local-circle-constant@theory-10.27.2-p2
  Y: local-total-backscatter@theory-10.27.2-p5
  Z: local-adjusted-signal@theory-10.27.2-p5
  K: local-reference-ratio@theory-10.27.2-p8
  E: local-integrating-factor@theory-10.27.2-p8
  τ: local-vertical-optical-depth@theory-10.27.2-p15
  η: local-multiple-scattering-factor@theory-10.27.2-p31
  x: local-depth-into-cloud@theory-10.27.2-p32
description: Turn the echo of a laser pulse into attenuated backscatter, then see why one return allows several extinctions and which extra observation picks one.
---

# 10.27 Elastic lidar and ceilometers

<a id="theory-10.27"></a>
<a id="theory-10.27-fig1"></a>
![One lidar return, brightest near the instrument, fading with height and dropping at the top of the haze, sits above two hazes that could explain it. On the left, labelled low lidar ratio, a few particles each send a wide wedge of light back, and the aerosol optical depth is 0.12. On the right, labelled high lidar ratio, many particles each send a narrow wedge back, and the optical depth is 0.25. Schematic, not to scale.](../../images/elastic-lidar/toc.svg)

<a id="theory-10.27-p1"></a>
Fire a short laser pulse straight up and time the faint light that comes back. The instrument is a lidar, and the delay tells you how high the light was scattered. Can a bright return also tell you the extinction, how strongly each stretch of air dims a beam? No. The light sent straight back is called backscatter, and particles that dim a beam equally can send back very different amounts. The lidar ratio is extinction divided by backscatter, in steradians (sr). An ordinary lidar does not measure it. Take one return from haze that reaches from the ground to 2 km. The air above is clean, so its backscatter can be calculated. Use that air as the reference, the height the rest of the return is compared with. Read the return with a lidar ratio of 25, 50 or 70 sr. The optical depth, which says how strongly the whole layer dims a beam, comes out as 0.116, 0.200 or 0.252. All three answers predict the same return at every height, apart from one constant factor that belongs to the instrument. To choose between them you need that constant accurately, or the optical depth from elsewhere. If we assume a constant lidar ratio throughout this layer, a sun photometer reading of 0.200 ± 0.010 gives an effective ratio of 50 ± 3.5 sr from that uncertainty alone. A layer with clean air below it as well can give its optical depth by itself.

## Knowledge graph

<a id="theory-10.27-fig2"></a>
<img src="../../images/elastic-lidar/graph.svg" width="440" alt="A map asks which extinction fits one lidar return. Above, counts against delay become attenuated backscatter after subtracting background, multiplying by range squared and dividing by overlap. The result is known only up to a calibration constant, and below full overlap, at 4 to 6 kilometres for the micropulse lidar and 70 metres for the ceilometer, it is a correction, not a measurement. In the centre, one return fans out into three extinction profiles. Lidar ratios of 25, 50 and 70 steradians give optical depths of 0.116, 0.200 and 0.252. Below, clean air above the layer replaces the constant but not the lidar ratio and still leaves three answers. A known constant with clean air above gives the optical depth without a lidar ratio, with a clean reference above and a constant ratio assumed throughout the layer, a Sun photometer optical depth of 0.200 ± 0.010 gives an effective ratio of 50 ± 3.5 steradians, and a lofted layer with clean air below and above it also gives the optical depth without a lidar ratio. At the side, cloud base at 3.0 kilometres, layer top at 2.00 and lowest usable height at 0.60 are easy to confuse. The lowest usable height and the cloud base limit where to trust the answer." />

<a id="theory-10.27-p2"></a>
Start in the middle, with one return and three extinctions that fit it. The top row shows where the return comes from (Section 10.27.1). Photon counts become attenuated backscatter, the light scattered straight back at each height, already dimmed by the trip up and down. It is known only up to a constant of the instrument, the calibration constant. Near the ground the receiver sees only part of the laser beam. That share is called the overlap, and where it is small, the profile is mostly correction. A micropulse lidar, which sends many weak pulses, sees the whole beam only from 4–6 km. A ceilometer, a simpler lidar built to find cloud base, does so from about 70 m.

<a id="theory-10.27-p3"></a>
The bottom row shows what each extra fact settles (Section 10.27.2). Molecules scatter a known amount, so clean air replaces the constant, but not the lidar ratio $S$. The three answers all rest on that clean air, and they still differ. An accurately known constant with the same clean air gives the optical depth without $S$. With this reference and a constant $S$ assumed throughout the layer, the sun photometer’s optical depth selects one effective ratio. A lofted layer, one with clean air below it too, gives its own optical depth. Beside these are three heights that are easy to confuse. Two of them limit where to trust the answer, the lowest usable height and a cloud base. The layer top only marks where the haze ends.

<a id="theory-10.27.1"></a>
## 10.27.1 Travel time, range and overlap

<a id="theory-10.27.1-p1"></a>
Light travels to the particles and back, so the range $r$, the distance from the instrument, is half the travel time $t$ multiplied by the speed of light $c$ [[1]](#ceil "Morris (2016) · p. 15, §7.2 · Height from the time delay of the return."),

<a id="theory-10.27.1-eq1"></a>
[Equation 10.27.1.1](#theory-10.27.1-eq1)

$$
r=\frac{ct}{2} .
$$

<a id="theory-10.27.1-p2"></a>
An echo from 2.0 km arrives after 13.3 µs. We look at two instruments that point straight up, so range is height. A micropulse lidar sends 2500 weak green pulses a second, at 532 nm in our example, and counts single photons in steps of 15 m [[2]](#mpl "Muradyan & Coulter (2020) · pp. 9–10, §§7.1.1–7.1.3 · Pulse length, repetition rate and range bins."). The CL31 ceilometer works near 910 nm in the infrared and samples every 67 ns, or 10 m [[1]](#ceil "Morris (2016) · pp. 15–16, Table 11 · Wavelength and sampling of the CL31."). Both are elastic lidars, which means they detect light at the wavelength they sent out.

### Two coefficients share one echo

<a id="theory-10.27.1-p3"></a>
Two properties of the air shape the return. The backscatter coefficient $\beta$ is the share of light sent straight back per kilometre of path and per steradian, in km⁻¹ sr⁻¹. A steradian measures a patch of directions, and all directions together make $4\pi$. The [extinction coefficient](../optics/population-extinction.md#theory-8.3.1-eq1) $\sigma$ is the share removed per kilometre, by scattering and absorption together, in km⁻¹. Air molecules and aerosol particles add to both, so $\beta=\beta_{\mathrm{aer}}+\beta_{\mathrm{mol}}$ and $\sigma=\sigma_{\mathrm{aer}}+\sigma_{\mathrm{mol}}$. Sections 8.3 and 10.26 wrote extinction as $\beta_{\mathrm{ext}}$. Here $\beta$ always means backscatter, and lengths are in km.

<a id="theory-10.27.1-p4"></a>
Let $P$ be the number of counts in one range step. The fraction $T$ of the pulse survives the way up, and the same fraction of the scattered light survives the way down. The receiver looks smaller from farther away, which gives $1/r^2$. The overlap $O$, from 0 to 1, is the share of the return that the receiver can see. The calibration constant $C$ holds the laser energy, the receiver area and the detector’s efficiency. Sky light and detector noise add a background $P_{\mathrm{bg}}$ [[3]](#welton "Welton & Campbell (2002) · submitted draft, p. 3, Eq. 1 · Micropulse signal with overlap, two-way loss, afterpulse and background."),

<a id="theory-10.27.1-eq2"></a>
[Equation 10.27.1.2](#theory-10.27.1-eq2)

$$
\begin{aligned}
P(r)&=\frac{C\,O(r)}{r^2}\,\beta(r)\,T^2(r)+P_{\mathrm{bg}},\\
T(r)&=\exp\!\left(-\int_0^r\sigma\,dr'\right).
\end{aligned}
$$

<a id="theory-10.27.1-p5"></a>
[Section 8.5](../optics/radiative-transfer.md#theory-8.5.5-eq1) wrote the same equation for a receiver that sees the whole beam. Its $P$ is power and ours is counts, and its lengths are in metres. Its $K$ is our $C$, its $\beta_{\mathrm{back}}$ is our $\beta$, its $\beta_{\mathrm{ext}}$ is our $\sigma$ and its $e^{-2\tau}$ is our $T^2$. Both versions count only light that scatters once. Here $r$, $C$ and $T$ are range, calibration constant and transmission, not the radius, cross section and temperature of earlier sections.

<details class="theory-proof">
<summary>Show full derivation · Follow one pulse up and back</summary>

<a id="theory-10.27.1-p6"></a>
Light that arrives at one instant left the front of the pulse and its tail at different times. A pulse lasting $t_{\mathrm{pulse}}$ therefore blurs the range by $ct_{\mathrm{pulse}}/2$. For 10 ns that is 1.5 m, half the pulse’s 3 m length in the air. A counting step of $t_{\mathrm{bin}}=100$ ns covers $\Delta r=ct_{\mathrm{bin}}/2=15$ m, so the step sets the resolution. Now send $N$ photons, not the number concentration of earlier sections.

<a id="theory-10.27.1-p7"></a>
A fraction $T$ reaches range $r$, and the slab there sends a share $\beta\,\Delta r$ per steradian straight back. A receiver of area $A$ (the $a$ of Section 8.5) covers $A/r^2$ steradians as seen from the slab. The fraction $T$ survives again on the way down, and a fraction $f$ of the photons that enter the receiver’s view is counted.

<a id="theory-10.27.1-eq3" tabindex="-1"></a>
[Equation 10.27.1.3](#theory-10.27.1-eq3) · Multiply the steps

$$
\begin{aligned}
P-P_{\mathrm{bg}}&=N\cdot T\cdot\beta\,\Delta r\cdot\frac{A}{r^2}\cdot T\cdot O f\\
&=\frac{C\,O}{r^2}\,\beta\,T^2,\qquad C=N A f\,\Delta r .
\end{aligned}
$$

<a id="theory-10.27.1-p8"></a>
The laser beam stays inside the receiver’s view once it has entered, so the outward trip brings no second $1/r^2$. With $r$ in km and $\beta$ in km⁻¹ sr⁻¹, $C$ is in counts km³ sr and $P$ in counts. With no air, $\beta=0$ and only the background is left. We assume that layers are thick compared with one step and that light scattered out of the beam is lost.

</details>

### Six corrections lead to attenuated backscatter

<a id="theory-10.27.1-p9"></a>
The ARM handbook for the micropulse lidar lists six corrections [[2]](#mpl "Muradyan & Coulter (2020) · p. 11, §7.3.1 · Six corrections to the raw signal.").

| Correction | What it repairs |
| --- | --- |
| Dead time | The detector misses photons that arrive right after another one |
| Afterpulse | False counts that follow the flash of the laser inside the instrument |
| Background | Sunlight and detector noise, read from very distant steps |
| Range | The $1/r^2$ loss, undone by multiplying by $r^2$ |
| Overlap | Light the receiver cannot see, undone by dividing by $O$ |
| Pulse energy | Changes in laser power, undone by dividing by the monitored energy |

<a id="theory-10.27.1-p10"></a>
We take dead time, afterpulse and pulse energy as already corrected in $P$. Undoing the other three, background, range and overlap, gives the range-corrected signal $X$. None of the six supplies $C$. Divide by it and you have the attenuated backscatter $\beta'$ [[4]](#wiegner "Wiegner et al. (2014) · p. 1982, Eq. 5 · Range-corrected signal over the calibration constant equals attenuated backscatter."),

<a id="theory-10.27.1-eq4"></a>
[Equation 10.27.1.4](#theory-10.27.1-eq4)

$$
\begin{aligned}
X(r)&=\frac{r^2\left[P(r)-P_{\mathrm{bg}}\right]}{O(r)}=C\,\beta(r)\,T^2(r),\\
\beta'(r)&=\frac{X(r)}{C}=\beta(r)\,T^2(r) .
\end{aligned}
$$

<a id="theory-10.27.1-p11"></a>
This is as far as the instrument alone can go, and $C$ is not known in advance. The corrections leave it only coarsely known, so it has to come from outside measurements or models, for example [a thick cloud](#theory-10.27.2-p38) [[2]](#mpl "Muradyan & Coulter (2020) · p. 11, §7.3.1 · Calibration after the corrections needs external information.").

<a id="theory-10.27.1-p12"></a>
Now build an example. The layer reaches from the ground to 2.0 km, with aerosol extinction 0.100 km⁻¹ and aerosol backscatter 0.0020 km⁻¹ sr⁻¹ at 532 nm. Its aerosol [optical depth](../optics/population-extinction.md#theory-8.3.3-p1) is $0.100\times2.0=0.200$, and molecules add 0.024. The air above is clean. Molecules follow the US Standard Atmosphere of 1976 and a published formula for how strongly air scatters [[5]](#bodhaine "Bodhaine et al. (1999) · p. 1859, Eq. 29 · Fitted scattering cross section of air."). At 1 km they add 0.00143 km⁻¹ sr⁻¹ of backscatter, and their mean extinction below is 0.0125 km⁻¹. The attenuated backscatter there is $(0.00200+0.00143)\,e^{-2(0.100+0.0125)}=0.00274$ km⁻¹ sr⁻¹.

<a id="theory-10.27.1-fig1"></a>
![Three stacked panels with height on the vertical axis. Photon counts in one minute fall from about 76,000 per 15 metre bin near the ground toward a background of 10,200, with a step down at the layer top at 2.0 kilometres. The micropulse overlap curve rises slowly and is full only at 4 to 6 kilometres, while the ceilometer is full from about 0.07 kilometres. After corrections, attenuated backscatter of the layer falls from 3.57 to 2.10 thousandths per kilometre per steradian and then drops below the clean air curve. A band around the layer curve widens toward the ground and shows the overlap error. It stops at 0.3 kilometres, and below that the curve is dashed. The lowest usable height is marked at 0.60 kilometres, and the region below it is shaded.](../../images/elastic-lidar/signal.svg)

<a id="theory-10.27.1-p23"></a>
**Figure 10.27.1.1.** Raw counts (a) are largest near the ground, yet the micropulse receiver sees only a small part of the return there (b), so the lowest part of the corrected profile (c) rests on the overlap correction. Note the logarithmic height axis in (b), where shading marks 4–6 km. Shading in (c) marks the heights below the lowest usable height, and the band around the curve is the overlap error we chose. Below 0.3 km, where we stated no error, the curve is dashed. Calculated before dead-time loss with illustrative settings, including an invented overlap $O=1-e^{-(r/1.6)^2}$, with $r$ in km.

<a id="theory-10.27.1-p13"></a>
The haze is uniform, but in panel (c) its return fades with height, from 3.57 to 2.10 thousandths of a km⁻¹ sr⁻¹. Above the haze only molecules scatter, yet the return is lower than in clean air. The pulse has crossed the haze twice, and $e^{-2\times0.200}=0.67$ of the light is left. The missing third shows the loss alone.

### Below full overlap, the profile is a correction

<a id="theory-10.27.1-p14"></a>
The micropulse lidar looks through a very narrow cone, 80 millionths of a radian across in one instrument [[6]](#cordoba "Córdoba-Jabonero et al. (2021) · p. 5227, Table 1 · Field of view of one micropulse lidar."). That keeps sunlight out, but near the ground the laser beam and the receiver’s view hardly meet. They typically meet fully only at 4–6 km [[6]](#cordoba "Córdoba-Jabonero et al. (2021) · p. 5226 · Typical height of full overlap, citing Campbell et al. (2002)."). Our whole layer sits below that.

<a id="theory-10.27.1-p15"></a>
To measure the overlap, point the lidar sideways through uniform air, where the logarithm of $r^2(P-P_{\mathrm{bg}})$ should fall along a straight line. The shortfall close to the instrument is the overlap [[3]](#welton "Welton & Campbell (2002) · submitted draft, pp. 10–11, Eqs. 12–15 · Overlap from a horizontal path through uniform air."). The CL31 ceilometer accepts a cone about 20 times wider [[1]](#ceil "Morris (2016) · p. 15, Table 11 · Receiver field of view.") and reaches full overlap near 70 m [[7]](#kotthaus16 "Kotthaus et al. (2016) · p. 3779, §3.3, Fig. 5 · Height of complete overlap for the CL31.").

<a id="theory-10.27.1-p16"></a>
How much does a wrong overlap matter? For one micropulse lidar, the averaged overlap function had a relative error of 14 ± 5% between 0.3 and 10 km [[6]](#cordoba "Córdoba-Jabonero et al. (2021) · p. 5230 · Mean relative error of the averaged overlap function."). That is one average over height. We divide by the overlap, so an overlap taken too small makes the signal too high. For illustration we choose a milder signal error, 10% at 0.3 km falling exponentially to 2% at 1 km. The retrieval of Section 10.27.2 turns the signal into extinction for a chosen lidar ratio. It uses only the ratio of the signal to its value in the clean air, here at 4 km, where our error has almost vanished. The error near the ground therefore stays, and lands wholly on the aerosol part, because the molecular part is calculated. The table uses the correct lidar ratio.

| Retrieved value (true value) | Signal too high | Signal too low |
| --- | ---: | ---: |
| Extinction at 0.3 km, km⁻¹ (0.100) | 0.115 | 0.084 |
| Extinction at 1 km, km⁻¹ (0.100) | 0.103 | 0.097 |
| Optical depth of the layer (0.200) | 0.211 | 0.189 |

<a id="theory-10.27.1-p17"></a>
A 10% error in the signal becomes about 15% in the extinction. An error equal at all heights would cancel in the ratio and do no harm. For the optical depth, we filled the lowest 0.3 km with the value at 0.3 km. The error is confined to low air, so the total suffers less than the value nearest the ground.

<details class="theory-proof">
<summary>Show full derivation · From overlap error to false extinction</summary>

<a id="theory-10.27.1-p18"></a>
Suppose the overlap is wrong and $X$ comes out too large by a small fraction $\varepsilon(r)$. We write $\delta$ for a small error in any quantity. The retrieval uses the ratio of $X$ to its value at the clean reference, where our error has almost vanished. Near height $r$ the total backscatter therefore carries nearly the same fraction. The molecular part is calculated, so the aerosol part takes all of it, and extinction follows in proportion for a fixed lidar ratio.

<a id="theory-10.27.1-eq5" tabindex="-1"></a>
[Equation 10.27.1.5](#theory-10.27.1-eq5) · Two ways to read a wrong signal

$$
\begin{aligned}
\frac{\delta\sigma_{\mathrm{aer}}}{\sigma_{\mathrm{aer}}}&\approx\varepsilon\,\frac{\beta_{\mathrm{aer}}+\beta_{\mathrm{mol}}}{\beta_{\mathrm{aer}}},\\
\sigma&=-\frac12\frac{d\ln X}{dr}\quad(\beta\text{ constant}),\\
\delta\sigma&=-\frac12\frac{d\ln(1+\varepsilon)}{dr} .
\end{aligned}
$$

<a id="theory-10.27.1-p19"></a>
At 0.3 km molecules add 0.00153 km⁻¹ sr⁻¹, so the ratio of backscatters is 1.76 and 10% becomes 17.6%. The full retrieval gives 15%, because the same error also enters the integral above that height and works against it. The second line follows from [Equation 10.27.1.4](#theory-10.27.1-eq4) when backscatter does not change with height. It reads extinction from the slope and needs neither $C$ nor a lidar ratio. The third line shows its weakness. Our error falls off as $e^{-r/0.435}$, with $r$ in km, which makes the slope wrong by $\tfrac12\times0.10/(0.435\times1.1)=0.105$ km⁻¹ at 0.3 km. That is as much extinction as the layer has. A constant $\varepsilon$ harms neither reading.

</details>

<a id="theory-10.27.1-p20"></a>
If we tolerate 5% error in the signal, our example is usable from 0.60 km upward. This lowest usable height follows from our assumed error and tolerance, not from the air. An error that falls more slowly would raise it. Below it lies 0.060 of the layer’s 0.200, which we fill in by assumption. Compare the [part of a lunar sight line that lies in shadow](../airless/ladee-impact-optical-limits.md#theory-24.3.2-p20). There sunlight limits the view, whereas here the receiver misses part of the laser beam.

### Averaging removes noise but not overlap error

<a id="theory-10.27.1-p21"></a>
Photon counts scatter at random. If $M$ signal counts arrive in a step together with $B$ background counts, the random spread is the square root of their sum. The signal-to-noise ratio is

<a id="theory-10.27.1-eq6"></a>
[Equation 10.27.1.6](#theory-10.27.1-eq6)

$$
\mathrm{SNR}=\frac{M}{\sqrt{M+B}} .
$$

<a id="theory-10.27.1-p22"></a>
Panel (a) of [Figure 10.27.1.1](#theory-10.27.1-fig1) uses an illustrative instrument, with $C=4.9\times10^{7}$ counts km³ sr for one minute and the overlap given below the figure. In daylight each step collects $B=10{,}200$ in that minute. At 0.3 km $M$ is about 62,000 and the ratio is 230, so noise is below 1%. At 5 km $M$ is about 1100 and the ratio is only 10.4. Both $M$ and $B$ grow with time, so ten minutes raise it to 33 there, provided the air stays the same. Near the ground, noise is already far smaller than the 10% overlap error, and averaging longer only repeats that error more precisely.

<a id="theory-10.27.2"></a>
## 10.27.2 Lidar ratio, attenuation and layer boundaries

<a id="theory-10.27.2-p1"></a>
Each height gives one number, $\beta'$, and holds two unknowns, the aerosol’s backscatter and its extinction. An elastic lidar has to assume a link between them, usually the lidar ratio $S$, in sr, taken as constant through the layer,

<a id="theory-10.27.2-eq1"></a>
[Equation 10.27.2.1](#theory-10.27.2-eq1)

$$
S=\frac{\sigma_{\mathrm{aer}}}{\beta_{\mathrm{aer}}},\qquad
S_{\mathrm{mol}}=\frac{\sigma_{\mathrm{mol}}}{\beta_{\mathrm{mol}}}=\frac{8\pi}{3}\ \mathrm{sr} .
$$

<a id="theory-10.27.2-p2"></a>
This $S$ is not the scattering source of Section 8.5, the hidden sky light of Section 10.26 or the amplitude of Section 8.4. For any scatterer the ratio is $1/[\omega\,p(180°)]$. Here $\omega$, the single-scattering albedo of Section 8.5, is the scattered share of the extinction, and $p(180°)$ is the [phase function](../optics/phase-functions.md#theory-8.4.1-eq1) straight back, the share of scattered light per steradian in that direction. Absorption raises $S$, and so does a weak backward lobe. For molecules the [Rayleigh pattern](sun-photometers.md#theory-10.26.2-eq5) gives $p(180°)=3/(8\pi)$ sr⁻¹, so $S_{\mathrm{mol}}=8.38$ sr [[8]](#fernald "Fernald (1984) · p. 652 · Molecular extinction-to-backscatter ratio of 8π/3."). The slightly uneven shape of real molecules changes the molecular backscatter by 1–3%, depending on the filter, which we ignore [[9]](#caliop "Hostetler et al. (2006) · pp. 27–28, Eqs. 4.14–4.15, Table 4.2 · Correction of the molecular ratio for the detected bandwidth.").

<a id="theory-10.27.2-p3"></a>
Particles vary much more. A collection of ground-based measurements at 532 nm lists 22 ± 13 sr for clean sea air, 47 ± 7 for pollution, 53 ± 8 for Saharan dust and 72 ± 11 for smoke, where ± is the mean measurement error and not the spread among samples [[10]](#floutsi "Floutsi et al. (2023) · p. 2356, Table 1 · Lidar ratios by aerosol type at 532 nm, with mean observational errors."). Our example layer has $S=0.100/0.0020=50$ sr. Without knowing that, 25, 50 or 70 would be a reasonable guess. The ceilometer handbook uses the inverse, $k=\beta/\sigma$, and often sets it to 0.03 sr⁻¹ [[1]](#ceil "Morris (2016) · pp. 16–17, §7.2 · Backscatter equal to k times extinction, with k often 0.03."). That is 33 sr. It is a convention, not a property of aerosol or of droplets. Compare the [choice of a prior in a size retrieval](../climate/inverse-problems.md#theory-9.7.2-p1). In both cases ask what information came from outside the measurement.

### One return, three optical depths

<a id="theory-10.27.2-p4"></a>
We still do not know $C$. The usual way around it is to pick a reference height $r_{\mathrm{ref}}$ where the air is clean, so its backscatter is molecular and can be calculated. Then only the ratio of the signal to its value there matters. Fernald’s solution steps down from the reference [[8]](#fernald "Fernald (1984) · p. 652, Eq. 3 · Solution for aerosol and molecules with a reference range."),

<a id="theory-10.27.2-eq2"></a>
[Equation 10.27.2.2](#theory-10.27.2-eq2)

$$
\begin{aligned}
Y(r)&=\frac{Z(r)}{\dfrac{X(r_{\mathrm{ref}})}{Y(r_{\mathrm{ref}})}+2S\displaystyle\int_r^{r_{\mathrm{ref}}}Z\,dr'},\\
Z(r)&=X(r)\exp\!\left[2\left(S-S_{\mathrm{mol}}\right)\int_r^{r_{\mathrm{ref}}}\beta_{\mathrm{mol}}\,dr'\right].
\end{aligned}
$$

<a id="theory-10.27.2-p5"></a>
Here $Y=\beta_{\mathrm{aer}}+\beta_{\mathrm{mol}}$ is the total backscatter. The adjusted signal $Z$ is $X$ with the molecules’ different lidar ratio allowed for. Subtract the molecular part from $Y$ and multiply by $S$ to get the aerosol extinction. The constant $C$ appears in $X$ and $Z$ alike, above and below the line, and cancels.

<details class="theory-proof">
<summary>Show full derivation · From two coefficients to one equation</summary>

<a id="theory-10.27.2-p6"></a>
Write the total extinction with one unknown, $Y$. Since $\sigma_{\mathrm{aer}}=S(Y-\beta_{\mathrm{mol}})$ and $\sigma_{\mathrm{mol}}=S_{\mathrm{mol}}\beta_{\mathrm{mol}}$, the sum is $SY-(S-S_{\mathrm{mol}})\beta_{\mathrm{mol}}$.

<a id="theory-10.27.2-p7"></a>
Divide $X=CYT^2$ at height $r$ by its value at the reference. The constant cancels and the loss runs between the two heights.

<a id="theory-10.27.2-p8"></a>
The molecular term is known, so move it to the left. That defines $Z$. Call the remaining exponential $E$, and let $K=X(r_{\mathrm{ref}})/Y(r_{\mathrm{ref}})$. Within this derivation $K$ and $E$ are only shorthand. They are not the instrument factor of Section 8.5 or the irradiance of Section 10.26, and $Z$ is not the radar reflectivity of Section 8.5.

<a id="theory-10.27.2-eq3" tabindex="-1"></a>
[Equation 10.27.2.3](#theory-10.27.2-eq3) · Integrate down from the reference

$$
\begin{aligned}
\frac{X(r)}{X(r_{\mathrm{ref}})}&=\frac{Y(r)}{Y(r_{\mathrm{ref}})}\exp\!\left(2\int_r^{r_{\mathrm{ref}}}\sigma\,dr'\right),\\
Z&=K\,Y\,E,\qquad E(r)=\exp\!\left(2S\int_r^{r_{\mathrm{ref}}}Y\,dr'\right),\\
\frac{dE}{dr}&=-2S\,Y\,E=-\frac{2S}{K}\,Z,\\
E(r)&=1+\frac{2S}{K}\int_r^{r_{\mathrm{ref}}}Z\,dr' .
\end{aligned}
$$

<a id="theory-10.27.2-p9"></a>
Then $Y=Z/(KE)$ is [Equation 10.27.2.2](#theory-10.27.2-eq2). At the reference both integrals vanish and $Y$ equals the value you put in. If $S=S_{\mathrm{mol}}$, then $Z=X$ and there is only one kind of scatterer. To step upward from a lower reference, keep the printed limits in both integrals, the one in the exponent of $Z$ and the one in the denominator of $Y$. The limits already account for the direction. The solution assumes one $S$ for the layer, light that scatters once and no absorbing gas. Klett’s 1985 paper treats the same problem, but its Eq. 20 has a sign error, which Speidel and Vogelmann correct [[11]](#speidel "Speidel & Vogelmann (2023) · author copy, p. 3, Eqs. 6–7 · Corrected sign in Klett’s 1985 solution.").

</details>

<a id="theory-10.27.2-p10"></a>
Give it the noise-free return of our layer, with clean air at 4 km, and change only $S$.

| Assumed $S$ (sr) | Extinction at the ground (km⁻¹) | Just below the top (km⁻¹) | Optical depth | Constant it needs, over the true $C$ |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 0.066 | 0.050 | 0.116 | 0.846 |
| 50 | 0.100 | 0.100 | 0.200 | 1 |
| 70 | 0.115 | 0.140 | 0.252 | 1.11 |

<a id="theory-10.27.2-p11"></a>
Put each answer back into [Equation 10.27.1.4](#theory-10.27.1-eq4) and it reproduces the recorded profile at every height, apart from the constant factor in the last column. Only the two-way loss below the reference differs, and the constant makes up for that. The factor is therefore $e^{2(\tau_{\mathrm{aer}}-0.200)}$, where $\tau_{\mathrm{aer}}$ is the retrieved optical depth. If nobody knows the constant to within about 10%, the lidar cannot tell 50 from 70 sr. The optical depth is not proportional to $S$. It grows 2.2 times while $S$ grows 2.8 times, because a larger $S$ also means more loss on the way, and the fit then needs less backscatter lower down.

<a id="theory-10.27.2-fig1"></a>
![Three stacked panels. Extinction retrieved from one return is 0.066 per kilometre at the ground for a lidar ratio of 25 steradians, 0.100 for 50 and 0.115 for 70, with optical depths 0.116, 0.200 and 0.252; only the 50 steradian profile is uniform. Retrieved optical depth rises steadily with the assumed ratio, and a Sun photometer band of 0.200 ± 0.010 meets the curve at 50 ± 3.5 steradians. In the last panel, attenuated backscatter on a logarithmic axis falls at the layer top at 2.00 kilometres, jumps at the cloud base at 3.0 and vanishes a little above it, inside the cloud. The layer top is smoothed with a standard deviation of 100 metres. A hatched band in the clean air between the layer top and the cloud base marks where the reference goes when a cloud is above. The lowest usable height is marked at 0.60 kilometres.](../../images/elastic-lidar/inversion.svg)

<a id="theory-10.27.2-p36"></a>
**Figure 10.27.2.1.** In (a) the same return, up to its constant, gives a different extinction profile and optical depth for each assumed lidar ratio. The curves end at the layer top. In (b) an independent optical depth of 0.200 ± 0.010 narrows the ratio to 50 ± 3.5 sr, counting the photometer’s uncertainty alone. In (c) the layer top is smoothed with a standard deviation of 100 m here, and the cloud has an extinction of 20 km⁻¹ from its base and a droplet lidar ratio of 18.8 sr. The hatched band shows where the clean reference must sit below the cloud. Calculated at 532 nm, with a clean reference at 4 km in (a) and (b).

<a id="theory-10.27.2-p12"></a>
A wrong $S$ also bends the profile. Just below the top, no haze lies between this height and the reference, so the extinction there is $S$ times the true backscatter of 0.0020. For 60 sr it would be 0.120. Lower down, the wrongly assumed loss changes the backscatter as well. With 25 sr the haze seems to thicken toward the ground, and with 70 sr it seems to thicken upward. Real haze can do either, so this does not prove 50 right.

<a id="theory-10.27.2-p13"></a>
The program below repeats the test in a simplified atmosphere. It rebuilds the return from each answer and compares it with the original at 1 and 3 km.

```python
import numpy as np

bin_width = 0.010  # km
height = np.arange(0.005, 4.0, bin_width)  # km, bin centres
molecular_ratio = 8 * np.pi / 3  # sr
molecular_backscatter = 0.0132 * np.exp(-height / 8.4) / molecular_ratio
in_layer = height < 2.0


def record(aerosol_extinction, lidar_ratio):
    """Return the attenuated backscatter of a calibrated, noise-free lidar."""
    backscatter = molecular_backscatter + aerosol_extinction / lidar_ratio
    extinction = molecular_ratio * molecular_backscatter + aerosol_extinction
    depth = np.cumsum(extinction) * bin_width - extinction * bin_width / 2
    return backscatter * np.exp(-2 * depth)  # km⁻¹ sr⁻¹


def invert(signal, lidar_ratio):
    """Step down from clean air at the top bin (Fernald form)."""
    total = molecular_backscatter.copy()  # top value is the boundary
    for i in range(len(height) - 1, 0, -1):
        pair = molecular_backscatter[i - 1] + molecular_backscatter[i]
        gain = np.exp((lidar_ratio - molecular_ratio) * pair * bin_width)
        lower = signal[i - 1] * gain
        loss = lidar_ratio * (signal[i] + lower) * bin_width
        total[i - 1] = lower / (signal[i] / total[i] + loss)
    return lidar_ratio * (total - molecular_backscatter)  # km⁻¹


signal = record(np.where(in_layer, 0.100, 0.0), lidar_ratio=50.0)

print("        optical  extinction (km⁻¹)  signal / rebuilt signal")
print("S (sr)    depth   ground       top      1 km       3 km")
for lidar_ratio in (25, 50, 70):
    found = invert(signal, lidar_ratio)
    layer_depth = found[in_layer].sum() * bin_width
    ground, top = found[in_layer][[0, -1]]
    constant = signal / record(found, lidar_ratio)
    print(
        f"{lidar_ratio:4d} {layer_depth:10.3f} {ground:8.3f} {top:9.3f}"
        f" {constant[100]:9.3f} {constant[300]:10.3f}"
    )
```

```text
        optical  extinction (km⁻¹)  signal / rebuilt signal
S (sr)    depth   ground       top      1 km       3 km
  25      0.116    0.066     0.050     0.846      0.846
  50      0.200    0.100     0.100     1.000      1.000
  70      0.252    0.115     0.140     1.110      1.110
```

<a id="theory-10.27.2-p14"></a>
The optical depths agree with the table. Each ratio is the same at both heights, so only the constant differs. The program steps down bin by bin, and each step uses the bin above as its reference. The 2 of [Equation 10.27.2.2](#theory-10.27.2-eq2) cancels the ½ of the trapezoid rule, so it does not appear in the code. Add 60 sr to the list and you should get about 0.227.

### A known constant and clean air measure the optical depth

<a id="theory-10.27.2-p15"></a>
Now ask a different question. Take three real layers with the same aerosol backscatter, seen with the same constant. Their ratios are 25, 50 and 70 sr, so their optical depths are 0.100, 0.200 and 0.280. Their returns agree at the ground and then separate. Above 2 km the first is 22% brighter than the second, and the third is 15% dimmer. A calibrated lidar can see that difference. In clean air above the layer, where only molecules scatter, compare the signal with the one a clear sky would give. The aerosol optical depth $\tau_{\mathrm{aer}}$ is

<a id="theory-10.27.2-eq4"></a>
[Equation 10.27.2.4](#theory-10.27.2-eq4)

$$
\tau_{\mathrm{aer}}=-\frac12\ln\!\left(\frac{X}{C\,\beta_{\mathrm{mol}}T_{\mathrm{mol}}^2}\right).
$$

<a id="theory-10.27.2-p16"></a>
Here $T_{\mathrm{mol}}$ is the one-way transmission of the molecules alone. For our layer the bracket is 0.670 and the result is 0.200, with no lidar ratio at all. The price is a good $C$. If it is wrong by 5%, the optical depth is off by 0.024, and by 10%, 0.048. You need both the constant and clean air above.

### Clean air on both sides reveals the optical depth

<a id="theory-10.27.2-p39"></a>
If a layer is lofted, with clean air below it as well as above, compare the two clean-air signals. Divide each by what the molecules alone would return. The constant cancels, and half the logarithm of the lower value over the upper one is the optical depth, without $S$. For our haze lifted to 2–4 km that ratio is 1.49, and the optical depth is 0.200. To find $S$, adjust it until the retrieval gives this optical depth. The clean air below checks the choice. Stepping down from above with too low an $S$, we predict too little brightening as we retrace the path through the layer. The excess return below looks like aerosol. Too high an $S$ makes its aerosol negative. The price is precision. An error of 5% in the ratio costs 0.024. A thin layer of 0.03 changes the ratio by only 6%, which is easily hidden.

### In thick haze, start from the far end

<a id="theory-10.27.2-p17"></a>
The reference value can be wrong too, and the solution can also step up from the ground. Set $r_{\mathrm{ref}}$ below $r$ in [Equation 10.27.2.2](#theory-10.27.2-eq2). Keep the printed limits in both the molecular correction in $Z$ and the denominator in $Y$. Both integrals now run from high to low and are negative for positive integrands. Equivalently, integrate both from the lower reference up to $r$ and negate both integral terms, once. The denominator can reach zero. Suppose the backscatter at the boundary is taken 5% too high, and the correct $S$ is used. We compare a start in clean air at 4 km with a start at the ground. The hazy case has the same 50 sr and ten times the extinction, 1.0 km⁻¹, so its optical depth is 2.0.

| Error in total backscatter at 1 km | From 4 km down | From the ground up |
| --- | ---: | ---: |
| The layer, optical depth 0.200 | +2.8% | +7.2% |
| Hazy case, optical depth 2.0 | +0.4% | +69% |

<a id="theory-10.27.2-p18"></a>
In the hazy case the denominator of the upward solution reaches zero at 1.42 km, and the solution diverges. Stop there. Values beyond the pole have no physical meaning. The downward one almost forgets its starting error. In our thin layer both directions work, and neither forgets. Fernald found the same in 1984 [[8]](#fernald "Fernald (1984) · p. 653, Eqs. 9–10 and discussion · Stability in turbid air and dependence on the calibration value when aerosol and molecules are comparable."). No direction of travel repairs a wrong $S$.

<a id="theory-10.27.2-p40"></a>
Stepping up needs no clean air if the constant is known. At the ground nothing has been lost yet, so $X/C$ is the total backscatter and can start the solution. In practice the start is the lowest usable height, and the loss below it must be assumed. That suits a ceilometer better than a micropulse lidar. The ratio $S$ is still a guess, and what tests it depends on the view.

- **No clean air in view.** Only outright failure exposes a bad guess. If the ratio is too high, the assumed loss is too large and the solution can become infinite. A wide range of guesses still gives a plausible profile.
- **Clean air in view above the haze.** Its aerosol should come out as zero, so adjust the guess until it does. Too low a guess allows too little loss, the clean air looks dimmer than it can be, and its aerosol comes out negative. Too high a guess gives false positive aerosol, and in our layer 100 sr or more becomes infinite before 4 km. Close to the true 50 sr, noise can hide either sign.

<details class="theory-proof">
<summary>Show full derivation · Why the starting error fades or grows</summary>

<a id="theory-10.27.2-p19"></a>
Change the reference value $Y_{\mathrm{ref}}$ by a small amount. In $1/Y=KE/Z$, the term $KE$ equals $K$ plus an integral of $Z$ that does not depend on the reference value. So only $K$ changes, and $\delta(1/Y)=\delta K/Z$. Since $K$ is proportional to $1/Y_{\mathrm{ref}}$, $\delta K/K=-\delta Y_{\mathrm{ref}}/Y_{\mathrm{ref}}$. Use $Y/Z=1/(KE)$.

<a id="theory-10.27.2-eq5" tabindex="-1"></a>
[Equation 10.27.2.5](#theory-10.27.2-eq5) · Error carried from the reference

$$
\begin{aligned}
\frac{\delta Y}{Y}&=-\frac{Y}{Z}\,\delta K=\frac{1}{E}\,\frac{\delta Y_{\mathrm{ref}}}{Y_{\mathrm{ref}}}\\
&=\frac{\delta Y_{\mathrm{ref}}}{Y_{\mathrm{ref}}}\exp\!\left(-2S\int_r^{r_{\mathrm{ref}}}Y\,dr'\right).
\end{aligned}
$$

<a id="theory-10.27.2-p20"></a>
Stepping down, the exponent is negative and the error shrinks. Stepping up from a near reference, the limits swap, the exponent is positive and the error grows. The integral $S\int Y\,dr$ equals $\tau_{\mathrm{aer}}+(S/S_{\mathrm{mol}})\tau_{\mathrm{mol}}$, so thickness decides. The molecular part to 2 km is 0.024. From the ground to 2 km, small errors grow twofold in our layer and 73-fold in the hazy case. The table uses the full solution, because 5% is no longer small once it has grown that much.

</details>

### An outside optical depth picks the lidar ratio

<a id="theory-10.27.2-p21"></a>
For our fixed clean reference and a constant $S$ throughout the layer, retrieved optical depth rises steadily with $S$, so one trusted value picks one effective $S$ in this model. [Section 10.26](sun-photometers.md#theory-10.26.1-eq2) showed how a sun photometer measures it. Suppose it gives 0.200 at 532 nm. We allow ±0.010, twice the calibration error found there at an air mass of 2. Use the simplified atmosphere in the program above. For each trial $S$, integrate the retrieved extinction from 0.60 to 2 km. Extend the extinction at 0.60 km unchanged down to the ground and add that optical depth to the integral. Adjust $S$ until the total matches the photometer. At 0.200 this gives 50 sr. At 0.190 and 0.210 it gives 46.69 and 53.43 sr. Rounding the larger departure up to the next half steradian gives $S=50\pm3.5$ sr. This fit from 0.60 km agrees approximately at the precision shown with the band in [Figure 10.27.2.1(b)](#theory-10.27.2-fig1), which integrates the full profile from the ground to 2 km. This recovers our own input, so it only checks the method. It counts only the photometer’s uncertainty. A reference value 5% too high or too low gives 46.8 or 53.6 sr, a shift of similar size. If the two errors are independent, together they make about ±5 sr, before any overlap error. Adding up to 4 km instead would also count false aerosol in the clean air, and widen that shift to 45.37 or 55.63 sr.

<a id="theory-10.27.2-p22"></a>
Observers who combine the two have to assume what the haze does below the lowest usable height, usually constant extinction [[4]](#wiegner "Wiegner et al. (2014) · p. 1985, §4.2.2 · Optical depth used to fix the lidar ratio, with an assumed profile below the overlap height."). At 50 sr the unseen part contributes 0.60 km × 0.100 km⁻¹ = 0.060. If the real haze below 0.60 km were 20% thicker, the photometer would read 0.212. Extending the lowest usable extinction afresh for each trial gives 54.13 sr. Holding the unseen optical depth fixed at 0.060 instead gives 55.50 sr. Both methods recover 50 sr at 0.200, but even at 0.210 the fixed correction gives 54.57 sr instead of 53.43 sr. The photometer also sees the whole column, while the lidar’s sum stops at the layer top. An extra optical depth of 0.010 above the 4 km reference leaves the lidar return through that height unchanged. Assigning it to the lower layer would raise $S$ by 3.43 sr with the trial-dependent extrapolation. An extra layer between 2 and 4 km also changes the measured return, so that shift need not apply. Place and time must match, and the [Ångström exponent](sun-photometers.md#theory-10.26.1-eq11) converts between nearby wavelengths.

<a id="theory-10.27.2-p41"></a>
The optical depth can be exact while the profile is wrong. Put smoke-like haze of 70 sr at 1–2 km over sea-air-like haze of 22 sr at 0–1 km, both with extinction 0.100 km⁻¹. The total is again 0.200. A single $S$ that matches it is 31 sr. It puts 0.151 of the optical depth in the lower kilometre and 0.049 in the upper, where each truly holds 0.100.

<a id="theory-10.27.2-p23"></a>
Now take columns A and B of [Section 10.26](sun-photometers.md#theory-10.26.2-p3), which dimmed the Sun almost equally although B holds 1.65 times the particle volume. Particula calculates their lidar ratios. Its backscatter follows the radar convention, which is $4\pi$ times ours, so the program divides by $4\pi$.

```python
import numpy as np
from particula.optics import (
    get_cross_sections,
    get_mie_efficiencies,
    get_population_optics,
    get_population_weights,
)
from particula.particles import get_lognormal_pdf_distribution

radius = np.geomspace(0.004e-6, 200e-6, 2000)  # m
efficiencies = get_mie_efficiencies(radius, 532e-9, 1.45 + 0.005j)
areas = get_cross_sections(efficiencies, radius)  # m² per particle
# Fine and coarse modes: median radius (m), spread, particles per m² of ground
columns = {
    "A": ([0.08e-6, 0.8e-6], [1.6, 1.9], [4.6772e12, 3.8210e9]),
    "B": ([0.12e-6, 1.2e-6], [1.4, 2.0], [1.9531e12, 1.7147e9]),
}
for name, (median, spread, number) in columns.items():
    number_per_radius = get_lognormal_pdf_distribution(
        radius, np.array(median), np.array(spread), np.array(number)
    )
    weights = get_population_weights(
        number_per_radius, "continuous_pdf", radius_grid=radius
    )
    column = get_population_optics(areas, efficiencies.asymmetry, weights)
    optical_depth = column.extinction
    # Particula's backscatter follows the radar convention. Divide by 4π.
    backscatter = column.backscatter / (4 * np.pi)  # sr⁻¹, whole column
    print(
        f"{name}: optical depth {optical_depth:.3f}, "
        f"backscatter {backscatter:.5f} sr⁻¹, "
        f"lidar ratio {optical_depth / backscatter:.1f} sr"
    )
```

```text
A: optical depth 0.182, backscatter 0.00323 sr⁻¹, lidar ratio 56.6 sr
B: optical depth 0.183, backscatter 0.00260 sr⁻¹, lidar ratio 70.5 sr
```

<a id="theory-10.27.2-p24"></a>
At 532 nm the optical depths differ by about 0.5%, and the lidar ratios by 25%. Column A is not our example layer. Its 0.200 in Section 10.26 was at 500 nm, and here it has 0.182. Spread each column evenly over 2 km under the same lidar, and B looks about 10% dimmer inside the haze and the same above it. Neither the direct beam nor a lidar with a guessed $S$ can separate A from B, but together they can. Even so, a lidar ratio is not a fingerprint, because many mixtures of size and absorption share it.

### An outside measurement fixes an average ratio, not its profile

<a id="theory-10.27.2-p35"></a>
Here “average” means the effective ratio obtained by fitting a constant $S$ through the layer. It need not equal the arithmetic mean of the local ratios. Each column fit assumes a usable boundary and accounts for extinction outside the fitted range. In the first two rows the lidar ratio is still a guess. The other five tie it to a measurement.

| What you add to the return | What it settles | What stays open |
| --- | --- | --- |
| A guessed lidar ratio and clean air above | One extinction profile | Whether the guess was right |
| A known constant alone | Attenuated backscatter | Lidar ratio, extinction and optical depth |
| A known constant and clean air above | Optical depth and an effective lidar ratio | How the ratio changes with height |
| Clean air below and above a lofted layer | Its optical depth and an effective lidar ratio | How the ratio changes with height |
| An outside optical depth and clean air above | An effective lidar ratio and one compatible extinction profile | How the ratio changes with height, so the profile can be wrong |
| A known constant and an outside optical depth | The same, without clean air above. Unstable in thick haze | How the ratio changes with height |
| Extinction measured inside the haze, for example from an aircraft | The ratio at the heights flown | Other heights and times |

### Usable height, layer top and cloud base differ

<a id="theory-10.27.2-p25"></a>
Put a liquid cloud above the haze, with its base at 3.0 km. Panel (c) of [Figure 10.27.2.1](#theory-10.27.2-fig1) marks the three heights. The cloud also takes away our reference at 4 km, which has to move down to the clean air between 2 and 3 km. A cloud sitting on the haze leaves none.

| Height | Value here | What sets it |
| --- | ---: | --- |
| Lowest usable height | 0.60 km | The instrument’s overlap error and our 5% tolerance |
| Top of the aerosol layer | 2.00 km | The steepest fall of attenuated backscatter |
| Cloud base | 3.0 km | A jump of several hundred times in one 15 m step |

<a id="theory-10.27.2-p26"></a>
The $S$ you assume does not enter the recorded return, so it cannot move any of these heights.

<a id="theory-10.27.2-p27"></a>
The strongest fall of the signal often marks the top of the boundary layer, the air stirred by contact with the ground. At night, haze left over from the day can keep a sharp top long after the mixing below has stopped [[12]](#kotthaus23 "Kotthaus et al. (2023) · pp. 453–455, §3.3 · Gradient detection, residual layers and night-time failures.").

<a id="theory-10.27.2-p31"></a>
In the cloud the signal vanishes fast. At an extinction of 20 km⁻¹ the two-way transmission $T^2$ falls to 1% within 115 m, so the last echo is not the cloud top. Light scattered slightly forward stays in the beam and can come back later. A factor $\eta$ below 1 multiplies the extinction to allow for this. With $\eta=0.7$, the distance is 164 m.

### A thick liquid cloud calibrates a ceilometer

<a id="theory-10.27.2-p38"></a>
A thick liquid cloud returns nearly the same total backscatter whatever its extinction. Compare that total with the recorded one and you have the constant $C$, after allowing for the loss below the cloud and for light scattered forward.

<details class="theory-proof">
<summary>Show full derivation · A thick cloud calibrates the lidar</summary>

<a id="theory-10.27.2-p32"></a>
Let $x$ be the depth into the cloud and $S$ the ratio of its droplets. Molecules are negligible there. We write a uniform cloud. If $\sigma$ varies with depth, use the optical depth into the cloud as the variable, and the same limit follows for constant $S$ and $\eta$. Count $\beta'$ relative to the light that reaches the cloud base, and add it up.

<a id="theory-10.27.2-eq6" tabindex="-1"></a>
[Equation 10.27.2.6](#theory-10.27.2-eq6) · The extinction drops out

$$
\begin{aligned}
\int_0^x\beta'\,dx'&=\int_0^x\frac{\sigma}{S}\,e^{-2\eta\sigma x'}\,dx'\\
&=\frac{1-e^{-2\eta\sigma x}}{2\eta S}\;\longrightarrow\;\frac{1}{2\eta S} .
\end{aligned}
$$

<a id="theory-10.27.2-p33"></a>
The two-way transmission is 1% at $x=\ln(100)/(2\eta\sigma)$, or 115 m for $\eta=1$. Liquid droplets have $S$ near 18.8 sr at 905 nm, so with $\eta=1$ the total is 0.0266 sr⁻¹, and comparing it with the recorded one gives the constant $C$ of a ceilometer [[13]](#hopkin "Hopkin et al. (2019) · p. 4134, §3, Eq. 1 · Droplet lidar ratio, citing O’Connor et al. (2004), and the integral over a fully attenuating cloud."). In practice $\eta$ for ceilometers is about 0.7–0.85 [[13]](#hopkin "Hopkin et al. (2019) · p. 4134 · Range of the multiple-scattering factor."), and the loss below the cloud must be allowed for.

</details>

<a id="theory-10.27.2-p28"></a>
A ceilometer needs this route, because clean air near 910 nm scatters nearly nine times less than at 532 nm. Droplets have a lidar ratio near 19 sr, not the handbook’s 33, so $k=0.03$ would turn a known backscatter into nearly 1.8 times too much extinction. Water vapour is a further limit near 910 nm. It absorbs there, and 1 cm of it, counted as a depth of liquid, leaves about 85% of the light after the round trip. Read as haze, that loss is a false optical depth of $\tfrac12\ln(1/0.85)=0.081$ [[13]](#hopkin "Hopkin et al. (2019) · p. 4137, §4.1 · Two-way water vapour transmission, after Markowicz et al. (2008).").

### A wrong ratio biases extinction, and averaging cannot fix it

<a id="theory-10.27.2-p29"></a>
Predict two changes. First, suppose the haze is smoke with a ratio of 70 sr and you still assume 50 sr. If its true optical depth is 0.200, you get only 0.157, with 0.085 km⁻¹ at the ground and 0.071 at the top instead of 0.100. Then double the averaging time. The relative noise falls by $\sqrt2$, while the overlap error and the choice of $S$ stay where they were.

### Brightness gives position, extinction needs one more fact

<a id="theory-10.27.2-p30"></a>
Can a bright return uniquely determine extinction? No. It tells you where the haze is. The rest depends on what you have beside it.

- **An elastic lidar alone.** Report the heights, and attenuated backscatter if the constant is known. For haze that reaches the ground, give extinction only as a range over plausible lidar ratios, here 0.116 to 0.252 in optical depth. An accurate constant with clean air above, or clean air on both sides of a lofted layer, gives the optical depth. Assuming a constant $S$ through the layer then gives one effective lidar ratio.
- **With a sun photometer** at the same wavelength, place and time. Start from a clean molecular reference or use an independent calibration with known or assumed transmission to the first usable bin. Without a starting backscatter, stop short of a unique retrieval. Subtract only the optical depth outside the fitted range. State the assumed extinction below the [lowest usable bin](#theory-10.27.1-p20) and above the fitted layer. Here the overlap correction lets us start at 0.60 km, well below full beam overlap at 4–6 km. With clean air above 2 km, fit a constant $S$ over 0.60–2 km. For each trial, subtract 0.60 km times that trial’s extinction at 0.60 km from the column and compare the remainder with the fitted integral. Only at the 50 sr solution for this column is the subtraction $0.200-0.060=0.140$. Report the model-dependent effective ratio and one compatible extinction profile, including uncertainty in the boundary and the unobserved column. The [two-layer example](#theory-10.27.2-p41) shows why the column cannot fix the profile.
- **A ceilometer.** Report cloud base and, once a [thick cloud](#theory-10.27.2-p38) has calibrated it, attenuated backscatter. With an outside optical depth as well, use the same assumptions to fit an effective ratio and one extinction profile, stepping up from the first usable bin. Do so only in thin haze, after correcting for water vapour and converting the optical depth to the ceilometer’s wavelength.

<a id="theory-10.27.2-p37"></a>
Whenever you report extinction, give the lidar ratio, the reference and the lowest usable height with it. How $S$ changes within the layer stays unknown. The way out is to measure a second return, from the molecules alone. [Raman and high-spectral-resolution lidars](raman-hsrl-lidar.md) do that, and they come next.

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="ceil"></a>
[1] V. R. Morris (2016). *Ceilometer (CEIL) Instrument Handbook*. DOE/SC-ARM-TR-020. [doi:10.2172/1251382](https://doi.org/10.2172/1251382). §7.2, pp. 15–17, Table 11. The handbook prints the speed of light as 2.9929 × 10⁸ m s⁻¹. We use 2.998 × 10⁸. Return to [range from time](#theory-10.27.1-p1), [the two instruments](#theory-10.27.1-p2), [measuring overlap](#theory-10.27.1-p15) or [lidar ratios of particles](#theory-10.27.2-p3).

<a id="mpl"></a>
[2] P. Muradyan and R. Coulter (2020). *Micropulse Lidar (MPL) Instrument Handbook*. DOE/SC-ARM-TR-019. [doi:10.2172/1020714](https://doi.org/10.2172/1020714). §§7.1.1–7.1.3, pp. 9–10. §7.3.1, p. 11. Return to [the two instruments](#theory-10.27.1-p2), [the six corrections](#theory-10.27.1-p9) or [the unknown constant](#theory-10.27.1-p11).

<a id="welton"></a>
[3] E. J. Welton and J. R. Campbell (2002). Micropulse lidar signals: uncertainty analysis. *Journal of Atmospheric and Oceanic Technology* 19, 2089–2094. [doi:10.1175/1520-0426(2002)019&lt;2089:MLSUA&gt;2.0.CO;2](https://doi.org/10.1175/1520-0426%282002%29019%3C2089%3AMLSUA%3E2.0.CO%3B2). We read the [submitted draft](https://ntrs.nasa.gov/api/citations/20020060463/downloads/20020060463.pdf) and not the printed article, so pages and equations are those of the draft. P. 3, Eq. 1. Pp. 10–11, Eqs. 12–15. Return to [the lidar equation](#theory-10.27.1-p4) or [measuring overlap](#theory-10.27.1-p15).

<a id="wiegner"></a>
[4] M. Wiegner, F. Madonna, I. Binietoglou and coauthors (2014). What is the benefit of ceilometers for aerosol remote sensing? An answer from EARLINET. *Atmospheric Measurement Techniques* 7, 1979–1997. [doi:10.5194/amt-7-1979-2014](https://doi.org/10.5194/amt-7-1979-2014). We read §§3–6.2. P. 1982, Eq. 5. §4.2.2, p. 1985. Return to [attenuated backscatter](#theory-10.27.1-p10) or [the outside optical depth](#theory-10.27.2-p22).

<a id="bodhaine"></a>
[5] B. A. Bodhaine, N. B. Wood, E. G. Dutton and J. R. Slusser (1999). On Rayleigh optical depth calculations. *Journal of Atmospheric and Oceanic Technology* 16, 1854–1861. [doi:10.1175/1520-0426(1999)016&lt;1854:ORODC&gt;2.0.CO;2](https://doi.org/10.1175/1520-0426%281999%29016%3C1854%3AORODC%3E2.0.CO%3B2). P. 1859, Eq. 29. Return to [the molecules](#theory-10.27.1-p12).

<a id="cordoba"></a>
[6] C. Córdoba-Jabonero, A. Ansmann, C. Jiménez and coauthors (2021). Experimental assessment of a micro-pulse lidar system in comparison with reference lidar measurements for aerosol optical properties retrieval. *Atmospheric Measurement Techniques* 14, 5225–5239. [doi:10.5194/amt-14-5225-2021](https://doi.org/10.5194/amt-14-5225-2021). We read §§1–2.4 and part of §3. P. 5226. P. 5227, Table 1. P. 5230. The height of full overlap is attributed there to Campbell et al. (2002), whose paper we did not read. Return to [the narrow view](#theory-10.27.1-p14) or [the size of the error](#theory-10.27.1-p16).

<a id="kotthaus16"></a>
[7] S. Kotthaus, E. O’Connor, C. Münkel and coauthors (2016). Recommendations for processing atmospheric attenuated backscatter profiles from Vaisala CL31 ceilometers. *Atmospheric Measurement Techniques* 9, 3769–3791. [doi:10.5194/amt-9-3769-2016](https://doi.org/10.5194/amt-9-3769-2016). We read parts of §§2–4. §3.3, p. 3779, Fig. 5. Return to [measuring overlap](#theory-10.27.1-p15).

<a id="fernald"></a>
[8] F. G. Fernald (1984). Analysis of atmospheric lidar observations: some comments. *Applied Optics* 23, 652–653. [doi:10.1364/AO.23.000652](https://doi.org/10.1364/AO.23.000652). P. 652, Eq. 3. P. 653, Eqs. 9–10. His subscripts 1 and 2 are our aerosol and molecules, and his equation is written for a step from the reference in either direction. Return to [the molecular ratio](#theory-10.27.2-p2), [the solution](#theory-10.27.2-p4) or [stability](#theory-10.27.2-p18).

<a id="caliop"></a>
[9] C. A. Hostetler, Z. Liu, J. Reagan and coauthors (2006). CALIOP Algorithm Theoretical Basis Document, Level 1. NASA PC-SCI-201, Release 1.0, distributed again in 2025. [Copy at NASA](https://ntrs.nasa.gov/api/citations/20250006623/downloads/PC-SCI-201-Calibration_rev01a.pdf). Pp. 27–28, Eqs. 4.14–4.15, Table 4.2. Return to [the molecular ratio](#theory-10.27.2-p2).

<a id="floutsi"></a>
[10] A. A. Floutsi, H. Baars, R. Engelmann and coauthors (2023). DeLiAn – a growing collection of depolarization ratio, lidar ratio and Ångström exponent for different aerosol types and mixtures from ground-based lidar observations. *Atmospheric Measurement Techniques* 16, 2353–2379. [doi:10.5194/amt-16-2353-2023](https://doi.org/10.5194/amt-16-2353-2023). We read the abstract, Table 1 and part of §3. P. 2356, Table 1. Return to [lidar ratios of particles](#theory-10.27.2-p3).

<a id="speidel"></a>
[11] J. Speidel and H. Vogelmann (2023). Correct(ed) Klett–Fernald algorithm for elastic aerosol backscatter retrievals: a sensitivity analysis. *Applied Optics* 62, 861–868. [doi:10.1364/AO.465944](https://doi.org/10.1364/AO.465944). We read §§1–2 of the [author copy](https://publikationen.bibliothek.kit.edu/1000155103/179930923). P. 3, Eqs. 6–7. The paper corrected is J. D. Klett (1985), Lidar inversion with variable backscatter/extinction ratios, *Applied Optics* 24, 1638–1643, [doi:10.1364/AO.24.001638](https://doi.org/10.1364/AO.24.001638). Return to [the corrected sign](#theory-10.27.2-p9).

<a id="kotthaus23"></a>
[12] S. Kotthaus, J. A. Bravo-Aranda, M. Collaud Coen and coauthors (2023). Atmospheric boundary layer height from ground-based remote sensing: a review of capabilities and limitations. *Atmospheric Measurement Techniques* 16, 433–479. [doi:10.5194/amt-16-433-2023](https://doi.org/10.5194/amt-16-433-2023). We read §3.3 and parts of §2. Pp. 453–455, §3.3. Return to [what a boundary means](#theory-10.27.2-p27).

<a id="hopkin"></a>
[13] E. Hopkin, A. J. Illingworth, C. Charlton-Perez and coauthors (2019). A robust automated technique for operational calibration of ceilometers using the integrated backscatter from totally attenuating liquid clouds. *Atmospheric Measurement Techniques* 12, 4131–4147. [doi:10.5194/amt-12-4131-2019](https://doi.org/10.5194/amt-12-4131-2019). We read the abstract, §3 and §4.1. §3, p. 4134, Eq. 1. §4.1, p. 4137. The droplet value and the water vapour value come from papers by O’Connor et al. (2004) and Markowicz et al. (2008), which we did not read. Return to [the cloud calibration](#theory-10.27.2-p33) or [water vapour](#theory-10.27.2-p28).
