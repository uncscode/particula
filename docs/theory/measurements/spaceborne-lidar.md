---
theorySection: true
theorySymbols:
  O: local-oxygen-in-ozone@theory-10.32.1-p6
  c: local-calibration-altitude-index@theory-10.32.1-p5
  B: local-combined-two-way-transmission@theory-10.32.2-p10
  z: local-altitude@theory-10.32.1-p2
  r: local-range@theory-10.32.1-p2
  P: local-background-subtracted-signal@theory-10.32.1-p3
  E: local-pulse-energy@theory-10.32.1-p3
  G: local-amplifier-gain@theory-10.32.1-p3
  X: local-normalized-signal@theory-10.32.1-p3
  C: local-calibration-constant@theory-10.32.1-p3
  β: local-backscatter-coefficient@theory-10.32.1-p3
  T: local-one-way-transmission@theory-10.32.1-p3
  R: local-scattering-ratio@theory-10.32.1-p5
  γ: local-integrated-attenuated-particle-backscatter@theory-10.32.1-p13
  S: local-lidar-ratio@theory-10.32.1-p13
  τ: local-layer-optical-depth@theory-10.32.1-p13
  σ: local-extinction-coefficient@theory-10.32.1-p15
  u: local-optical-depth-into-layer@theory-10.32.1-p15
  s: local-noise-standard-deviation@theory-10.32.1-p18
  N: local-number-of-profiles@theory-10.32.1-p18
  Φ: local-standard-normal-cumulative@theory-10.32.1-p19
  g: local-noisy-mean-echo@theory-10.32.1-p20
  x: local-standard-normal-variable@theory-10.32.1-p20
  δ: local-small-change@theory-10.32.2-p23
description: Follow two laser echoes through a satellite retrieval and find out when a missing layer puts a limit on the haze near the ground.
---

# 10.32 Spaceborne lidar and layer classification

<a id="theory-10.32"></a>
<a id="theory-10.32-fig1"></a>
![Two invented skies. Each has haze of optical depth 0.15 at 4–5 km and 0.04 at 0.5–1.5 km. Only the upper haze appears in either satellite report. On the left the lower echo is too weak. On the right a cloud at 2–3 km blocks the view.](../../images/spaceborne-lidar/toc.svg)

<a id="theory-10.32-p1"></a>
A satellite reports an aerosol optical depth of 0.15, all of it between 4 and 5 km. Optical depth measures how much airborne particles weaken a beam passing through them. What does the report tell us about the air a kilometer above the ground?

<a id="theory-10.32-p2"></a>
Picture two skies. In both we put a second haze near the ground. It adds 0.04 to the true total. In one sky the air between the hazes is clear. In the other, a thick cloud lies between them. Both reports leave out the low haze. Only one view lets us say how thick that haze would have to be for a 95% chance of finding it.

<a id="theory-10.32-p3"></a>
In [Section 10.31](multiangle-polarimetry.md) we looked at reflected sunlight. A lidar sends its own pulse and times the light scattered back. The record of echoes at successive heights is a profile. In the clear sky the low echo can be lost in random fluctuations, or noise. Behind the cloud, almost no light gets back at all.

## Knowledge graph

<a id="theory-10.32-fig2"></a>
<img src="../../images/spaceborne-lidar/graph.svg" width="440" alt="Follow the echo to detection. The lower echo is 2.28 times the noise in one profile and 4.56 times in a four-profile average. The threshold is three. A miss and a blocked view both leave only 0.15 listed. Once both layers are found, choosing an upper lidar ratio of 25, 40 or 60 steradians gives a lower depth of 0.035, 0.040 or 0.049. A ground lidar meets the lower layer first." />

<a id="theory-10.32-p4"></a>
Follow **Calibrated echo** to **Detection**. Each bar shows the mean lower echo divided by the noise. Averaging four independent profiles of the same sky halves the noise. The ratio rises from 2.28 to 4.56 and crosses the detection threshold of three. An individual reading can still fall on either side. Crossing the line on average gives us a chance of detection, not a guarantee.

<a id="theory-10.32-p5"></a>
**Same reported depth** shows why we must check the path first. A reliable surface echo tells us that light reached the lower haze. If we cannot tell how much light got through, we cannot turn a missing echo into a useful limit.

<a id="theory-10.32-p6"></a>
Suppose averaging reveals both hazes along the clear path. Follow **Upper ratio S** to **Loss correction**. The lidar ratio $S$ compares light removed from the beam with light scattered straight back per unit solid angle. We measure it in steradians (sr). The particle type we assume aloft sets the ratio and hence the loss we undo. Even with both echoes fixed, the lower answer moves.

<a id="theory-10.32-p7"></a>
**Look up from the ground** and the low haze comes first. A ground lidar can test for it even when a cloud blocks the view from space.

<a id="theory-10.32.1"></a>
## 10.32.1 Calibration and layer detection

### The delay gives the height

<a id="theory-10.32.1-p1"></a>
Put two thin hazes under a lidar in orbit. The upper one lies at 4–5 km with an optical depth of 0.15. The lower one lies at 0.5–1.5 km with an optical depth of 0.04. We invented both. The lidar looks straight down with green light at 532 nm, and the sky is free of cloud. As in [Section 10.31](multiangle-polarimetry.md#theory-10.31.2-p50), the higher layer answers first. The layer centers are 3.5 km apart, so their echoes arrive about 23 microseconds apart. A passive column cannot show that gap. But is the second echo strong enough to be noticed?

<a id="theory-10.32.1-p2"></a>
Let $z$ be altitude and $r$ the range from the lidar, which now grows downward. The clean air comes first and the ground last. From an illustrative 700 km up, the $1/r^2$ loss differs by only 1% between the two layers. What separates their echoes is how much each layer scatters back and how much light the air above it removes.

### Clean air turns counts into backscatter

<a id="theory-10.32.1-p3"></a>
Start with the recorded signal $P$, with its background already subtracted. Multiply it by $r^2$, then divide by the pulse energy $E$ and the amplifier gain $G$. The 2006 design document for CALIOP, the lidar on the CALIPSO satellite, writes the result $X$ as a calibration constant $C$ times the air's own part [[1]](#caliop-l1 "Hostetler et al. (2006) · p. 17, Eqs. 3.7–3.8 · Range-scaled, energy- and gain-normalized signal."). That part is the backscatter coefficient $\beta$, in km⁻¹ sr⁻¹, times the two-way transmission $T^2$, the fraction of light that survives the trip down and back. Their product is the attenuated backscatter $\beta'$ of [Section 10.27](elastic-lidar.md#theory-10.27.1-eq4),

<a id="theory-10.32.1-eq1"></a>
[Equation 10.32.1.1](#theory-10.32.1-eq1)

$$
\begin{aligned}
X(z)&=\frac{r^2P(z)}{E\,G}\\
&=C\,\beta(z)\,T^2(z),\\
\beta'(z)&=\frac{X(z)}{C}.
\end{aligned}
$$

<a id="theory-10.32.1-p4"></a>
To find $C$, look where the answer is nearly known. High in the stratosphere almost all the return comes from molecules, and a weather model supplies their density. The 2006 design chose 30–34 km. Higher air holds less aerosol, but it also returns less light [[1]](#caliop-l1 "Hostetler et al. (2006) · p. 14, §3 and p. 19, §4.1.1 · At-launch calibration range and the trade between aerosol and signal.").

<a id="theory-10.32.1-p5"></a>
Flight data moved that choice. Aerosol at 30–34 km had biased the calibration, so Version 4 raised the nighttime region to 36–39 km. Let $R$ be the scattering ratio, total backscatter divided by molecular backscatter. Version 4 does not measure $R$ there. It assumes 1.01 ± 0.01 everywhere on the globe [[2]](#kar "Kar et al. (2018) · §2.1, pp. 1461–1462 and §2.2, p. 1463 · Aerosol bias at 30–34 km and the assumed ratio at 36–39 km."). At the calibration altitude $z_{\mathrm{c}}$, use only the channel polarized parallel to the laser. The signal, calibration constant, scattering ratio and molecular backscatter in this equation all refer to that channel [[2]](#kar "Kar et al. (2018) · §2.2, p. 1462, Eqs. 2–4 · Nighttime calibration of the parallel channel.").

<a id="theory-10.32.1-eq2"></a>
[Equation 10.32.1.2](#theory-10.32.1-eq2)

$$
C=\frac{X}{R\,\beta_{\mathrm{mol}}\,T_{\mathrm{mol}}^2\,T_{\mathrm{O_3}}^2} .
$$

<a id="theory-10.32.1-p6"></a>
All quantities on the right are evaluated at the calibration altitude. The calibration approximation neglects particle attenuation above that altitude. The two transmissions allow for molecules and ozone above $z_{\mathrm{c}}$. Suppose the true ratio is 1.02 and we assume 1.01. Then $C$ comes out 1% too high, and $\beta'$ is 1% too low at every height in that channel. Averaging more profiles reduces noise, but it leaves this error untouched.

### What counts as a layer?

<a id="theory-10.32.1-p7"></a>
Now take the total calibrated signal, adding the returns polarized parallel and perpendicular to the laser. The preceding error estimate was for the parallel channel alone. The profile still has no layers marked on it. The 2005 design for CALIOP looks for stretches that rise clearly above the return expected from clear air. It compares the two as the attenuated scattering ratio $R'$ [[3]](#caliop-sibyl "Vaughan et al. (2005) · p. 20, §3.2.1, Eqs. 3.1–3.3 · Attenuated scattering ratio."),

<a id="theory-10.32.1-eq3"></a>
[Equation 10.32.1.3](#theory-10.32.1-eq3)

$$
\begin{aligned}
R'(z)&=\frac{\beta'(z)}{\beta'_{\mathrm{air}}(z)}\\
&=\left(1+\frac{\beta_{\mathrm{aer}}(z)}{\beta_{\mathrm{mol}}(z)}\right)T_{\mathrm{aer}}^2(z).
\end{aligned}
$$

<a id="theory-10.32.1-p8"></a>
Here $\beta'_{\mathrm{air}}$ is the modeled return with molecules and ozone alone, and "aer" stands for any particles. In clear air above all layers $R'=1$. Below a layer it settles at $T_{\mathrm{aer}}^2$, less than 1, because the layer has dimmed everything beneath it.

<a id="theory-10.32.1-p9"></a>
The threshold for $R'$ adapts to each profile. It adds two noise terms to the clear-air model, one for the steady background and one for the return itself. It therefore changes with altitude and between day and night [[3]](#caliop-sibyl "Vaughan et al. (2005) · pp. 21–24, §3.2.2, Eq. 3.8 · Threshold array from the clear-air model and two noise terms."). The signal must stay above it over a minimum thickness, with a separate rule for thin, strong spikes [[3]](#caliop-sibyl "Vaughan et al. (2005) · pp. 27–28 and 30 · Minimum feature thickness and spike rule."). Once a layer is found, the threshold is adjusted for the light that layer removed. The Version 4 processing still uses an adaptive threshold, on single shots 333 m apart and on averages over 1, 5, 20 and 80 km along the track [[4]](#liu "Liu et al. (2019) · p. 704, §1, and p. 730, Appendix A · Adaptive threshold, averaging lengths, 1064 nm single-shot search and allowance for attenuation."). Its single-shot search uses the infrared signal at 1064 nm, below about 8.2 km.

### Longer averages find fainter layers

<a id="theory-10.32.1-p10"></a>
How much does averaging help? Before launch, the design team simulated a nighttime layer from 1 to 3 km with backscatter 0.0010 km⁻¹ sr⁻¹ and optical depth 0.04. They searched 100 noisy versions of the scene. The layer extended 80 km along the track. Each version supplied 240 single shots or, at the other extreme, one 80 km average. The percentages count profiles at each averaging length [[3]](#caliop-sibyl "Vaughan et al. (2005) · p. 63, Table 5.3, segment 3, p. 64, Fig. 5.1 and p. 68, Table 5.4 · Simulated layer, method and detection frequencies.").

| Average along the track | Profiles searched | Any part detected |
| ---: | ---: | ---: |
| 333 m (single shot) | 24,000 | 2.1% |
| 1 km | 8,000 | 0.4% |
| 5 km | 1,600 | 42.0% |
| 20 km | 400 | 100% |
| 80 km | 100 | 100% |

<a id="theory-10.32.1-p11"></a>
The 1 km result is uncertain. We use Table 5.4. Figure 5.2 in the same document gives less than 0.1% for that entry [[3]](#caliop-sibyl "Vaughan et al. (2005) · p. 67, Fig. 5.2 and p. 68, Table 5.4 · Segment 3 at 1 km, conflicting frequencies."). Either way the first two rows run backward. The 1 km search found less than the single shots. Each search has its own rules for rejecting candidates, and the coarser searches can accept weaker returns. At 5 km, much depended on a second test that rejects weak candidates by their integrated return. Halving that limit raised 42% to 88% [[3]](#caliop-sibyl "Vaughan et al. (2005) · §4.5, pp. 55–56 and pp. 65–66 · Effect of the false-positive rejection limit at 5 km.").

<a id="theory-10.32.1-p12"></a>
These are results of a 2005 simulation, not performance in orbit. Each averaging length was tested by itself, without the full nested search. No haze lay above the layer, and finding any fraction of it counted as success. Its backscatter and optical depth imply a lidar ratio of 20 sr, unlike our haze. So the table shows how averaging acts, and we cannot read our own layer's chance from it.

### How strong is each echo?

<a id="theory-10.32.1-p13"></a>
For our two hazes we can work out the chance in a simpler model. Leave out molecules, so the gaps return nothing and remove nothing. Let light scatter only once, and take the calibration as perfect. Add up the attenuated particle backscatter through one layer and call the sum $\gamma$. Backscatter per kilometer times kilometers leaves sr⁻¹. The layer has optical depth $\tau$ and a constant lidar ratio $S$, its [extinction divided by its backscatter](elastic-lidar.md#theory-10.27.2-eq1), in sr. Let $T_{\mathrm{near}}^2$ be the two-way transmission of all layers nearer the lidar. Then

<a id="theory-10.32.1-eq4"></a>
[Equation 10.32.1.4](#theory-10.32.1-eq4)

$$
\begin{aligned}
\gamma&=T_{\mathrm{near}}^2\,\frac{1-e^{-2\tau}}{2S},\\
T_{\mathrm{near}}^2&=e^{-2\tau_{\mathrm{near}}}.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Add up the echo through one layer</summary>

<a id="theory-10.32.1-p14"></a>
Let the layer run from range $r_1$, its near edge, to $r_2$, its far edge. By definition $\gamma$ is the integral of the particle backscatter times the two-way transmission between those edges. The layers in front contribute the constant factor $T_{\mathrm{near}}^2$.

<a id="theory-10.32.1-p15"></a>
Let $\sigma$ be the extinction coefficient in km⁻¹, and let $u$ be the optical depth from the near edge to range $r$. Then $du=\sigma\,dr$, and $u$ runs from 0 to $\tau$. The light crosses $u$ twice, so it is dimmed by $e^{-2u}$. The backscatter is $\sigma/S$.

<a id="theory-10.32.1-eq5" tabindex="-1"></a>
[Equation 10.32.1.5](#theory-10.32.1-eq5) · Change the variable from range to optical depth

$$
\begin{aligned}
\gamma&=\int_{r_1}^{r_2}\beta_{\mathrm{aer}}(r)\,T_{\mathrm{near}}^2\,e^{-2u(r)}\,dr\\
&=\frac{T_{\mathrm{near}}^2}{S}\int_{r_1}^{r_2}e^{-2u(r)}\,\sigma(r)\,dr\\
&=\frac{T_{\mathrm{near}}^2}{S}\int_0^{\tau}e^{-2u}\,du\\
&=T_{\mathrm{near}}^2\,\frac{1-e^{-2\tau}}{2S} .
\end{aligned}
$$

<a id="theory-10.32.1-p16"></a>
We needed $S$ to be constant so that it could leave the integral. We did not need $\sigma$ to be uniform, so the layer's thickness and internal shape drop out. Two limits check the result. For small $\tau$, $1-e^{-2\tau}\approx2\tau$ and $\gamma\approx T_{\mathrm{near}}^2\,\tau/S$, the total backscatter dimmed by the layers in front. For large $\tau$, $\gamma$ approaches $T_{\mathrm{near}}^2/(2S)$, the [thick-cloud limit](elastic-lidar.md#theory-10.27.2-eq6) of Section 10.27 with single scattering.

</details>

<a id="theory-10.32.1-p17"></a>
Give the upper haze $S=40$ sr and the lower one 50 sr. Nothing lies above the upper haze, so its echo is $(1-e^{-0.30})/80=0.003240$ sr⁻¹. The light that reaches the lower haze and returns must cross the upper one twice, which leaves $e^{-0.30}=0.741$ of it. The lower echo is therefore $0.741\times(1-e^{-0.08})/100=0.000570$ sr⁻¹.

### The chance of noticing it

<a id="theory-10.32.1-p18"></a>
Now add noise. Suppose we already know where each layer's edges are and test that one interval. In a single profile, let the noise in $\gamma$ be Gaussian with standard deviation $s_1=0.00025$ sr⁻¹, a value we invented and hold fixed across layers, echo strengths and skies. Average $N$ independent profiles of an unchanged scene and the standard deviation falls to $s=s_1/\sqrt N$. We report a layer when the averaged echo exceeds $3s$. Even empty intervals pass about 1.35 times per thousand tests.

<a id="theory-10.32.1-p19"></a>
The chance of detection depends on how far the true echo lies above or below that threshold, counted in standard deviations. With $\Phi(x)$ the probability that a standard normal variable falls below $x$,

<a id="theory-10.32.1-eq6"></a>
[Equation 10.32.1.6](#theory-10.32.1-eq6)

$$
\mathrm{Pr}(\text{detect})=\Phi\!\left(\frac{\gamma\sqrt N}{s_1}-3\right) .
$$

<details class="theory-proof">
<summary>Show full derivation · From noisy echoes to a probability</summary>

<a id="theory-10.32.1-p20"></a>
The variances of independent errors add. The sum of $N$ profiles has variance $Ns_1^2$, and dividing the sum by $N$ divides the variance by $N^2$. The averaged echo $g$ is then Gaussian with mean $\gamma$ and variance $s_1^2/N=s^2$. Write $g=\gamma+s\,x$, where $x$ is a standard normal variable.

<a id="theory-10.32.1-eq7" tabindex="-1"></a>
[Equation 10.32.1.7](#theory-10.32.1-eq7) · Measure the threshold from the true echo

$$
\begin{aligned}
\mathrm{Pr}(g>3s)&=\mathrm{Pr}\!\left(x>3-\frac{\gamma}{s}\right)\\
&=1-\Phi\!\left(3-\frac{\gamma}{s}\right)\\
&=\Phi\!\left(\frac{\gamma}{s}-3\right),\\
s&=\frac{s_1}{\sqrt N} .
\end{aligned}
$$

<a id="theory-10.32.1-p21"></a>
The last step uses the symmetry $1-\Phi(x)=\Phi(-x)$. With no layer, $\gamma=0$ and the chance is $\Phi(-3)=0.00135$, the false-alarm rate of one test. An echo exactly at the threshold, $\gamma=3s$, is detected half the time.

</details>

<a id="theory-10.32.1-p22"></a>
For the lower haze in one profile, $\gamma/s_1=2.28$, and the chance is $\Phi(-0.72)=0.235$. With four profiles averaged, $\gamma/s=4.56$ and the chance is $\Phi(1.56)=0.940$. The program below repeats both cases. Then it raises the upper optical depth to 0.60 and leaves the lower haze alone. Particula supplies the optical depths and the transmission. We calculate the echoes and apply our own detection rule.

```python
from statistics import NormalDist

import numpy as np
from particula.optics import get_column_optics

noise_one_profile = 0.00025  # sr⁻¹, invented, on one layer's integrated echo


def layer_echoes(extinction, thickness, lidar_ratio):
    """Integrated echo (sr⁻¹) of each layer, listed nearest first."""
    optical_depth = get_column_optics(extinction, thickness).layer_optical_depth
    echoes = []
    for layer, depth in enumerate(optical_depth):
        nearer = get_column_optics(extinction[:layer], thickness[:layer])
        two_way = nearer.transmission**2
        saturation = two_way / (2 * lidar_ratio[layer])
        echoes.append(saturation * (1 - np.exp(-2 * depth)))
    return np.array(echoes)


def detection_probability(echo, profiles):
    """Chance that the mean of several profiles exceeds three noise standard deviations."""
    noise = noise_one_profile / np.sqrt(profiles)
    return NormalDist().cdf(echo / noise - 3)


thickness = np.array([1000.0, 1000.0])  # m
lidar_ratio = np.array([40.0, 50.0])  # sr, upper then lower
for upper_extinction in (1.5e-4, 6.0e-4):  # m⁻¹
    extinction = np.array([upper_extinction, 4.0e-5])
    upper, lower = layer_echoes(extinction, thickness, lidar_ratio)
    print(f"upper {upper:.6f} sr⁻¹, lower {lower:.6f} sr⁻¹")
    for profiles in (1, 4):
        threshold = 3 * noise_one_profile / np.sqrt(profiles)
        chance = detection_probability(lower, profiles)
        print(f"  N={profiles}: threshold {threshold:.6f}, chance {chance:.3f}")
```

```text
upper 0.003240 sr⁻¹, lower 0.000570 sr⁻¹
  N=1: threshold 0.000750, chance 0.235
  N=4: threshold 0.000375, chance 0.940
upper 0.008735 sr⁻¹, lower 0.000232 sr⁻¹
  N=1: threshold 0.000750, chance 0.019
  N=4: threshold 0.000375, chance 0.126
```

<a id="theory-10.32.1-p23"></a>
The first three lines are our case. The mean lower echo falls below the one-profile threshold and above the four-profile one. In the last three lines the lower haze is the same, but its echo has dropped to 0.000232 sr⁻¹. Four profiles now find it only 12.6% of the time. Whether a layer is found depends on what lies above it as well as on the layer itself.

<a id="theory-10.32.1-p24"></a>
Averaging four profiles is not the same as trying four times. The chance that at least one of four separate profiles passes its own threshold is $1-(1-0.235)^4=0.658$, below 0.940. Nor is 0.940 the chance that a reported layer is real. That also depends on how common such layers are.

<a id="theory-10.32.1-p25"></a>
Our test is easier than the real search. CALIOP's scheme does not know the edges in advance. It compares a whole profile with a threshold that varies with height, and molecules return light throughout. Ours adds up one known interval and applies one number. Our probabilities therefore describe this toy model, not CALIOP's detection limits, and our $N=4$ matches none of its averaging lengths. In real air the scene also changes along the track, so a long average can blur a small layer.

<a id="theory-10.32.1-p26"></a>
A missed layer is not proof of clean air. In our one-profile example light reached the lower one, and its mean echo fell below the threshold. Report such a miss with the averaging length and the threshold, not as an optical depth of zero.

<a id="theory-10.32.1-p27"></a>
Suppose both layers are found. We have two heights and two echoes, but not yet two optical depths. [Equation 10.32.1.4](#theory-10.32.1-eq4) needs $S$ for each layer, and $S$ depends on what the layer is made of. What can the return tell us about that?

<a id="theory-10.32.2"></a>
## 10.32.2 Classification, assumed lidar ratio and obscuration

### What kind of layer is it?

<a id="theory-10.32.2-p1"></a>
One green echo cannot distinguish a thin layer that scatters strongly backward from a thicker one that sends little light back. CALIOP had two colors and measured polarization. Those extra clues help assign a lidar ratio.

<a id="theory-10.32.2-p2"></a>
For most aerosol layers the choice follows from the particle type. We follow Version 4.10 of the data, since the rules and ratios change between versions. The software first decides whether a detected layer is cloud or aerosol. It compares five quantities with those of known layers: the mean attenuated backscatter at 532 nm, the ratio of the 1064 nm signal to the 532 nm signal, the depolarization, the height and the latitude. The usual score runs from −100 to 100. Values outside this range mark special cases. Zero or above means cloud, and below zero means aerosol [[4]](#liu "Liu et al. (2019) · pp. 704–706, Eq. 1 and pp. 714–715, Table 1 · Five-dimensional cloud and aerosol score, with cloud at zero or above."). A score near either end means more confidence. It is not a measured error rate.

<a id="theory-10.32.2-p3"></a>
Depolarization is a clue to shape. The laser light is polarized along one direction. Spheres that scatter it once send it straight back with the same polarization, while irregular dust returns some of it in the perpendicular direction. The **volume depolarization ratio** is the perpendicular return divided by the parallel one, for air and particles together. Air dilutes the particles' signal, so the next step uses an estimate for the particles alone [[5]](#kim18 "Kim et al. (2018) · p. 6110, Eqs. 1–2 · Estimated particulate depolarization ratio from the volume ratio.").

<a id="theory-10.32.2-p4"></a>
An aerosol layer in the lower atmosphere then gets a subtype from that estimate, its echo, its top and base heights and the surface below. Put our upper haze, at 4–5 km, over the ocean and try three invented depolarization ratios. The assigned ratios below belong to the satellite algorithm. We will use separate, invented ratios to see how sensitive the answer is.

| Estimated particle depolarization | V4.10 subtype | Assigned ratio at 532 nm (sr) |
| ---: | --- | ---: |
| 0.25 | Dust | 44 ± 9 |
| 0.12 | Polluted dust | 55 ± 22 |
| 0.03 | Elevated smoke | 70 ± 16 |

<a id="theory-10.32.2-p5"></a>
The limits are 0.20 and 0.075. Height matters too. With a depolarization of 0.12 and a base below 2.5 km above mean sea level, a layer over the ocean would be called dusty marine and given 37 sr [[5]](#kim18 "Kim et al. (2018) · p. 6109, Fig. 1; p. 6110, §2.1.1; p. 6116, Table 2 · V4 decision tree, dusty marine rule and 532 nm lidar ratios."). The ± is the spread assigned to a type. It does not say how often the type is wrong.

<a id="theory-10.32.2-p6"></a>
A subtype is an inference, not a chemical analysis. Near the ground, smoke and polluted continental aerosol look the same to this lidar. Smoke gets its own name only when the layer top is more than 2.5 km above ground, so pollution lifted to that height can be called smoke [[5]](#kim18 "Kim et al. (2018) · p. 6112, §2.1.3 · Smoke and polluted continental are indistinguishable in the boundary layer, and lofted pollution can be misclassified.").

### From a ratio to an optical depth

<a id="theory-10.32.2-p7"></a>
Return to the two invented layers. To use the ratio, solve the first section's echo for optical depth. Start with the layer nearest the lidar, because its loss dims everything beyond it.

<a id="theory-10.32.2-p8"></a>
As before, $\gamma$ is the integrated echo of one layer (sr⁻¹). Keep $T_{\mathrm{near}}$ for transmission to its near edge. Put a hat on an estimate. We assume a ratio $\hat S$ (sr) and retrieve an optical depth $\hat\tau$. For the lower haze, we estimate $\hat T_{\mathrm{near}}$ from the upper depth we just retrieved.

<a id="theory-10.32.2-eq1"></a>
[Equation 10.32.2.1](#theory-10.32.2-eq1)

$$
\begin{aligned}
\hat\tau&=-\frac12\ln\!\left(1-\frac{2\hat S\gamma}{\hat T_{\mathrm{near}}^2}\right),\\
0&\leq\frac{2\hat S\gamma}{\hat T_{\mathrm{near}}^2}<1 .
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Invert one layer, then step to the next</summary>

<a id="theory-10.32.2-p9"></a>
Return to [Equation 10.32.1.4](#theory-10.32.1-eq4). We still assume single scattering by particles alone and a constant ratio within each layer. Choose the depth that would reproduce the observed echo with our assumed ratio and estimated transmission.

<a id="theory-10.32.2-eq2" tabindex="-1"></a>
[Equation 10.32.2.2](#theory-10.32.2-eq2) · Isolate the layer transmission

$$
\begin{aligned}
\gamma&=\frac{\hat T_{\mathrm{near}}^2}{2\hat S}
\left(1-e^{-2\hat\tau}\right),\\
e^{-2\hat\tau}&=1-\frac{2\hat S\gamma}{\hat T_{\mathrm{near}}^2}.
\end{aligned}
$$

<a id="theory-10.32.2-p10"></a>
The logarithm gives [Equation 10.32.2.1](#theory-10.32.2-eq1). Its argument must be positive, and a physical optical depth cannot be negative. For the upper haze $\hat T_{\mathrm{near}}=1$. Its own estimated two-way transmission becomes $\hat T_{\mathrm{near},2}^2$ to the near edge of the lower haze. Use subscripts 1 and 2 for the upper and lower hazes and write $B$ for the estimated two-way transmission through both.

<a id="theory-10.32.2-eq3" tabindex="-1"></a>
[Equation 10.32.2.3](#theory-10.32.2-eq3) · Carry the loss down and add the two layers

$$
\begin{aligned}
\hat T_{\mathrm{near},2}^2&=1-2\hat S_1\gamma_1,\\
e^{-2\hat\tau_2}&=1-\frac{2\hat S_2\gamma_2}{\hat T_{\mathrm{near},2}^2},\\
B&=\hat T_{\mathrm{near},2}^2 e^{-2\hat\tau_2}\\
&=1-2\hat S_1\gamma_1-2\hat S_2\gamma_2,\\
\hat\tau_1+\hat\tau_2&=-\tfrac12\ln B .
\end{aligned}
$$

<a id="theory-10.32.2-p11"></a>
The last line multiplies the two transmissions and takes the logarithm. For an upper ratio of 25 sr $B$ is $1-0.16199-0.05696=0.78105$. The sum is 0.1236, which matches the program below.

</details>

### A wrong ratio aloft reaches the layer below

<a id="theory-10.32.2-p12"></a>
Suppose the lower haze has its correct ratio of 50 sr and only the upper one is wrong. Is the lower optical depth safe? Predict the direction of any error, then run this after the first section's program. Here we use the mean echoes without noise. The 25, 40 and 60 sr choices are illustrative. After your first run, try the assigned subtype ratios in the loop. The program also tries a separate, thicker layer, which we come to next.

```python
def retrieve(echo, assumed_ratio, two_way=1.0):
    """Layer optical depth, or nan when no optical depth fits."""
    remaining = 1 - 2 * assumed_ratio * echo / two_way
    return -0.5 * np.log(remaining) if 0 < remaining <= 1 else np.nan


upper, lower = layer_echoes(np.array([1.5e-4, 4e-5]), thickness, lidar_ratio)
print("S (sr)  upper   lower   sum")
for assumed_ratio in (25, 40, 60):
    upper_depth = retrieve(upper, assumed_ratio)
    lower_depth = retrieve(lower, 50, np.exp(-2 * upper_depth))
    total = upper_depth + lower_depth
    print(
        f"{assumed_ratio:4d}  {upper_depth:.4f}  {lower_depth:.4f}"
        f"  {total:.4f}"
    )

thick = layer_echoes(np.array([2e-3]), np.array([1000.0]), np.array([40.0]))[0]
print(f"thick layer {thick:.6f} sr⁻¹")
for assumed_ratio in (39, 40, 41):
    print(f"{assumed_ratio:4d}  {retrieve(thick, assumed_ratio):.3f}")
```

```text
S (sr)  upper   lower   sum
  25  0.0884  0.0352  0.1236
  40  0.1500  0.0400  0.1900
  60  0.2461  0.0489  0.2951
thick layer 0.012271 sr⁻¹
  39  1.575
  40  2.000
  41  nan
```

<a id="theory-10.32.2-p13"></a>
For the three subtypes, replace 25, 40 and 60 in the loop with 44, 55 and 70. Use the central values and keep the lower ratio at 50 sr. The sum is rounded separately.

| Upper subtype | Upper depth | Lower depth | Sum |
| --- | ---: | ---: | ---: |
| Dust | 0.168 | 0.042 | 0.209 |
| Polluted dust | 0.220 | 0.046 | 0.267 |
| Elevated smoke | 0.302 | 0.055 | 0.357 |
| Invented truth, 40 sr above | 0.150 | 0.040 | 0.190 |

<a id="theory-10.32.2-p14"></a>
The lower depth moves too. With 25 sr the upper haze seems too thin. The calculation then restores too little of the light lost on the way, so the lower haze comes out at 0.035 instead of 0.040. With 60 sr it restores too much and gives 0.049. The sum is 35% too low in the first case and 55% too high in the second. Young and colleagues warn of the same effect in the satellite data, where the errors build up from layer to layer [[6]](#young18 "Young et al. (2018) · p. 5723, §3.6 · Too low a ratio aloft makes lower layers too weak, too high a ratio does the reverse, and the errors are cumulative.").

<a id="theory-10.32.2-fig1"></a>
<img src="../../images/spaceborne-lidar/ratios.svg" width="440" alt="With upper lidar ratios of 25, 40 and 60 sr, upper optical depths are 0.088, 0.150 and 0.246. Lower depths are 0.035, 0.040 and 0.049." />

<a id="theory-10.32.2-p15"></a>
[Figure 10.32.2.1](#theory-10.32.2-fig1) · Read the two curves at the same horizontal position. We changed only the assumed upper ratio. Both echoes and the lower ratio of 50 sr stayed fixed. The lower plot expands the vertical scale so that the smaller error is visible.

<a id="theory-10.32.2-p16"></a>
More averaging cannot repair this, because every profile uses the same wrong ratio. A measured transmission can. If there is clean air above and below a layer, the signals on either side give its optical depth without an assumed ratio, as in [Section 10.27](elastic-lidar.md#theory-10.27.2-p39). Version 4 asks for at least 2.48 km of layer-free air on each side [[6]](#young18 "Young et al. (2018) · p. 5705, §2.2.1 · Minimum feature-free extent of 2.48 km above and below for a constrained retrieval."). The 2.5 km between our hazes would just pass. The lower haze would fail, with only 0.5 km of air beneath it. Our toy has no molecules, so it cannot make this test at all. Compare this choice of lidar ratio with [choosing a prior for a size distribution](../climate/inverse-problems.md#theory-9.7.2-p1). In each case, ask what the measurements alone can tell you.

### When the echo stops growing

<a id="theory-10.32.2-p17"></a>
The last rows of the program show a different failure. The layer has a true optical depth of 2 and a true ratio of 40 sr. An assumed 39 sr gives 1.575, and 41 sr gives no answer. Why does so small a change matter?

<a id="theory-10.32.2-p18"></a>
Light from deep in a thick layer hardly gets out. However thick the layer, its echo stays below a ceiling,

<a id="theory-10.32.2-eq4"></a>
[Equation 10.32.2.4](#theory-10.32.2-eq4)

$$
\gamma<\frac{T_{\mathrm{near}}^2}{2S}.
$$

<a id="theory-10.32.2-p19"></a>
Here $S$ is the true ratio. The assumed ratio of 41 sr would put the ceiling at 0.012195 sr⁻¹, below the measured echo. The true ceiling for this layer is 0.012500 sr⁻¹, and its echo is already 0.012271. Near the ceiling, a small error in $S$ stands for a large change in optical depth. Every row below assumes a true ratio of 40 sr and $T_{\mathrm{near}}^2=1$.

| True optical depth | Echo (sr⁻¹) | Ratio at which the solution fails (sr) | Local sensitivity (% depth per % ratio) |
| ---: | ---: | ---: | ---: |
| 0.15 | 0.003240 | 154.3 | 1.17 |
| 1 | 0.010808 | 46.3 | 3.2 |
| 2 | 0.012271 | 40.7 | 13.4 |
| 3 | 0.012469 | 40.1 | 67 |

<a id="theory-10.32.2-p20"></a>
A calibration error can also push an echo over the ceiling. Increase the last echo by 1% and it reaches 0.01259 sr⁻¹. Even the correct 40 sr then gives no solution. The last column holds only for very small errors. Use [Equation 10.32.2.1](#theory-10.32.2-eq1) directly for a step of 1 sr. At an optical depth of 3.5, a ratio 3% too low gives 1.74, about half the truth. Young and colleagues expect about the same loss on average for that case [[6]](#young18 "Young et al. (2018) · p. 5707, §2.2.3 · A 3% underestimate of the ratio at optical depth 3.5 gives an optical depth about 50% too low.").

<a id="theory-10.32.2-p21"></a>
The two directions of error look different. A ratio that is far enough too high has no solution, so the mistake shows. A ratio that is too low returns an ordinary number. The satellite team knows of no reliable test that catches it [[6]](#young18 "Young et al. (2018) · p. 5708, §2.2.4 · Divergence identifies a ratio that is too high, and no reliable metric identifies one that is too low."). Getting an answer does not make the ratio right. Our thin upper haze alone admits ratios below 154.3 sr. For both layers to fit, the estimated two-way transmission through both hazes, called $B$ in [Equation 10.32.2.3](#theory-10.32.2-eq3), must stay positive. With 50 sr below, the upper ratio must then stay below about 145.5 sr. Try 150 sr. The upper inversion works but leaves too little light for the lower echo.

<details class="theory-proof">
<summary>Show full derivation · How a small ratio error grows</summary>

<a id="theory-10.32.2-p22"></a>
Hold $\gamma$ and $T_{\mathrm{near}}$ fixed. Evaluate the sensitivity at the true values, where the hats can be dropped. Write [Equation 10.32.2.2](#theory-10.32.2-eq2) as $1-e^{-2\tau}=2S\gamma/T_{\mathrm{near}}^2$.

<a id="theory-10.32.2-p23"></a>
Let $\delta S$ and $\delta\tau$ be small changes in the ratio and the optical depth. Differentiate both sides, then replace $2\gamma/T_{\mathrm{near}}^2$ by $(1-e^{-2\tau})/S$.

<a id="theory-10.32.2-eq5" tabindex="-1"></a>
[Equation 10.32.2.5](#theory-10.32.2-eq5) · Relative error in optical depth

$$
\begin{aligned}
2e^{-2\tau}\,\delta\tau&=\left(1-e^{-2\tau}\right)\frac{\delta S}{S},\\
\frac{\delta\tau}{\tau}&=\frac{e^{2\tau}-1}{2\tau}\,\frac{\delta S}{S}.
\end{aligned}
$$

<a id="theory-10.32.2-p24"></a>
For a thin layer the factor tends to 1. At $\tau=2$ it is $(e^4-1)/4=13.4$, as in the table.

<a id="theory-10.32.2-p25"></a>
For the lower haze, hold its echo and ratio fixed. The transmission to it is $T_{\mathrm{near}}^2=e^{-2\tau_1}$. Thus $1-e^{-2\tau_2}=2S_2\gamma_2 e^{2\tau_1}$. Differentiate with respect to the upper depth and cancel the common factor of two.

<a id="theory-10.32.2-eq6" tabindex="-1"></a>
[Equation 10.32.2.6](#theory-10.32.2-eq6) · Error handed to the next layer

$$
\begin{aligned}
e^{-2\tau_2}\delta\tau_2
&=(1-e^{-2\tau_2})\delta\tau_1,\\
\delta\tau_2&=(e^{2\tau_2}-1)\delta\tau_1.
\end{aligned}
$$

<a id="theory-10.32.2-p26"></a>
Our lower haze takes on about 8% of a small error above it, with the same sign. A thicker lower layer would take on more.

</details>

### What does a quality flag count?

<a id="theory-10.32.2-p27"></a>
How often did the retrieval have to change the assumed ratio? CALIPSO files carry a quality flag that records how each solution was reached. The shares below are for layers found in both Version 3 and Version 4 during 2007–2010. That makes 170,244 aerosol layers and 1,654,974 clouds [[6]](#young18 "Young et al. (2018) · p. 5711, Table 2; p. 5712, Table 3 · Flag meanings, and V4 totals for layers identical in V3 and V4, 2007–2010.").

| Flag | What happened to the ratio | Aerosol layers | Clouds |
| ---: | --- | ---: | ---: |
| 0 | Assumed and left unchanged | 92.97% | 34.57% |
| 1 | Constrained by a measured transmission | 0.80% | 10.51% |
| 2 | Reduced until a solution existed | 0.58% | 5.35% |
| 16 | Opaque layer, starting ratio kept | 0.60% | 4.01% |
| 18 | Opaque layer, ratio reduced | 1.56% | 37.56% |

<a id="theory-10.32.2-p28"></a>
When you quote an average optical depth, say which flags you kept and what you divided by. Among all matched layers, flags 2 and 18 together account for 2.14% of aerosol and 42.91% of cloud. Both flags record a reduction. Young and colleagues recommend these five flags for analysis [[6]](#young18 "Young et al. (2018) · p. 5721, §3.5 · Flag selection.").

<a id="theory-10.32.2-p29"></a>
Retrieval failed for 3.49% of aerosol layers and 3.00% of clouds. Another 4.99% of clouds had flag 6, a reduced ratio with a suspect result. None of these percentages counts aerosol that was never detected.

<a id="theory-10.32.2-p30"></a>
Flag 0 means the algorithm kept the assumed ratio. It can still be wrong. For an opaque layer the starting ratio comes from the echo itself, by setting the transmission to zero [[6]](#young18 "Young et al. (2018) · pp. 5706–5707, §2.2.3, Eq. 1 · Initial ratio of an opaque layer from its integrated echo with zero transmittance.").

### Missed, or hidden?

<a id="theory-10.32.2-p31"></a>
Return to our two hazes. So far, light has reached both. Now put a cloud between them, at 2–3 km, with an optical depth of 5 and a ratio of 20 sr. Run this after the first two programs. It also turns the column around for a lidar on the ground, and it asks how thick the lower haze must be for a 95% chance of detection.

```python
column_extinction = np.array([1.5e-4, 5.0e-3, 4.0e-5])  # m⁻¹, haze, cloud, haze
column_thickness = np.array([1000.0, 1000.0, 1000.0])  # m
column_lidar_ratio = np.array([40.0, 20.0, 50.0])  # sr
clear = np.array([0, 2])  # the same column without the cloud

for view, step in (("space", 1), ("ground", -1)):
    order = clear[::step]
    without = layer_echoes(
        column_extinction[order],
        column_thickness[order],
        column_lidar_ratio[order],
    )[::step]
    cloudy = layer_echoes(
        column_extinction[::step],
        column_thickness[::step],
        column_lidar_ratio[::step],
    )[::step]
    print(f"{view}: clear, upper {without[0]:.2e}, lower {without[1]:.2e}")
    print(f"{view}: cloud, upper {cloudy[0]:.2e}, lower {cloudy[2]:.2e}")

# Smallest lower layer that would be detected 95% of the time from space
column = get_column_optics(column_extinction, column_thickness)
depths = column.layer_optical_depth
for sky, depth_above in (("clear", depths[0]), ("cloud", sum(depths[:2]))):
    for profiles in (1, 4):
        noise = noise_one_profile / np.sqrt(profiles)
        needed = (3 + NormalDist().inv_cdf(0.95)) * noise
        limit = retrieve(
            needed, column_lidar_ratio[-1], np.exp(-2 * depth_above)
        )
        print(f"{sky}, N={profiles}: lower optical depth limit {limit:.3f}")
```

```text
space: clear, upper 3.24e-03, lower 5.70e-04
space: cloud, upper 3.24e-03, lower 2.59e-08
ground: clear, upper 2.99e-03, lower 7.69e-04
ground: cloud, upper 1.36e-07, lower 7.69e-04
clear, N=1: lower optical depth limit 0.085
clear, N=4: lower optical depth limit 0.041
cloud, N=1: lower optical depth limit nan
cloud, N=4: lower optical depth limit nan
```

<a id="theory-10.32.2-p32"></a>
Under the cloud, the lower echo falls from $5.70\times10^{-4}$ to $2.59\times10^{-8}$ sr⁻¹. The cloud passes only $e^{-10}$, or 0.0045%, of the light on the round trip. Multiply by the 74% that survives the upper haze and only 0.0034% remains. In both skies one satellite profile may report nothing at 0.5–1.5 km. The two blanks do not mean the same thing.

| Lower haze, seen from space | Clear path | Cloud in the way |
| --- | --- | --- |
| Light that gets there and back | 74% | 0.0034% |
| Record it as | Searched, not detected | Not observed |
| Depth detected 95% of the time | 0.085 for one profile, or 0.041 for four | None at either averaging length |
| Does averaging help? | Yes, if the haze stays the same | About $8\times10^8$ independent profiles for a 50% chance |

<a id="theory-10.32.2-p33"></a>
To detect the haze 95% of the time, its mean echo must clear the threshold by 1.645 standard deviations. That takes $3+1.645=4.645$ times the noise. The code inverts this required echo to get the two clear-path limits. They assume 50 sr, known edges and the right correction for the upper haze. In the cloudy column the program prints `nan`, since even an endlessly thick lower haze would return at most $3.4\times10^{-7}$ sr⁻¹. That is far below either threshold. A blank alone cannot tell us which column to use. A reliable surface echo shows that some light got through. A missing surface echo alone is ambiguous. Check the cloud and opacity flags and look for returns below the cloud. If the path is uncertain, leave the sensitivity unknown.

<a id="theory-10.32.2-p34"></a>
Our uniform cloud hides its own far side. From above, 99% of its single-scattering echo comes from the top 0.46 km, where the round-trip transmission falls to about 1%. The true base lies a full kilometer below the top. In real clouds, light scattered several times can stay in view and make the echo fade more slowly. In a simulation by Young and colleagues, a cloud reaches from 10 down to 4 km, but the signal is gone near 7.5 km [[6]](#young18 "Young et al. (2018) · p. 5708, §2.2.3 and p. 5709, Fig. 2 · Simulated cloud from 10 to 4 km with total attenuation near 7.5 km."). The last visible echo from an opaque layer is an *apparent* base.

### Look from the other end

<a id="theory-10.32.2-p35"></a>
A lidar on the ground meets the lower haze first. The cloud does not dim that echo, which stays at $7.69\times10^{-4}$ sr⁻¹. The upper haze is now the hidden one, and its echo falls to $1.36\times10^{-7}$ sr⁻¹.

<a id="theory-10.32.2-fig2"></a>
<img src="../../images/spaceborne-lidar/profile.svg" width="440" alt="The satellite sees the upper haze and the cloud top at 3 km, losing the signal at 2.40 km. The ground lidar sees the lower haze and the cloud base at 2 km, losing the signal at 2.60 km." />

<a id="theory-10.32.2-p36"></a>
[Figure 10.32.2.2](#theory-10.32.2-fig2) · In this drawing we stop each beam three optical depths into the uniform cloud. This drawing uses a different cutoff from the 99% calculation. We draw the stop at 0.60 km inside either edge, where only 0.25% survives the round trip through that part of the cloud. We used the known cloud depth to draw these stops. Neither instrument measured the three optical depths. From above, the last visible height of 2.40 km gives an upper bound on the height of the base. From below, 2.60 km gives a lower bound on the height of the top. These bounds assume the signal dies inside a continuous cloud.

<a id="theory-10.32.2-p37"></a>
With enough averaging and the right ratios, the satellite gives 0.150 above the cloud and the ground lidar gives 0.040 below it. Together they recover the haze total of 0.190. Neither integrated cloud echo resolves the full cloud depth at this noise level. Using height-resolved signals where the beams overlap would be a different experiment.

<a id="theory-10.32.2-p38"></a>
The ground view also changes which layer inherits an error. When the path is clear, a wrong ratio for the lower haze now affects the upper one. Each separate inversion needs ratios.

<a id="theory-10.32.2-p39"></a>
If both calibrated lidars see both hazes at once through a clear gap, we can divide the two echoes of the lower haze. Its own contribution cancels for constant $S$ within the haze. Only the upper haze dims the view from space, so half the natural logarithm of $0.000769/0.000570$ gives its depth, about 0.15. The lower echo pair tells us about the upper haze because only one path crosses it. This comparison needs the same air and adequate signal from both ends. An opaque cloud takes away one of those echoes.

<a id="theory-10.32.2-p40"></a>
How precise is that estimate? For four profiles the noise on each mean is 0.000125 sr⁻¹. To first order, divide this by each lower echo, combine the two independent relative errors in quadrature and halve the result for the half logarithm. That gives a standard error of about 0.14 on a depth of 0.15. Both echoes can pass the threshold and still come out in the wrong order, giving an unphysical negative estimate. This rough uncertainty ignores selection by the threshold.

<a id="theory-10.32.2-p41"></a>
We gave both lidars the same invented noise to isolate the effect of direction. A real ground lidar has its own noise and [cannot use its lowest heights](elastic-lidar.md#theory-10.27.1-p14) without a correction.

### A check from the ground

<a id="theory-10.32.2-p42"></a>
Can a ground lidar find a layer the satellite missed along a clear path? On 5 September 2021, at about 04:16 UTC, CALIPSO passed 6.5 km from a Raman lidar at Mindelo, Cabo Verde. The sky over the station was free of cloud, and dust reached almost 6 km. Floutsi and colleagues averaged the ground lidar from 03:41 to 04:40 UTC and compared the two at 532 nm [[7]](#floutsi "Floutsi et al. (2026) · §3.3.1, pp. 1910–1911 · Overpass time and distance, cloud-free Raman average and dust layer.").

<a id="theory-10.32.2-p43"></a>
The satellite side of the comparison was LIVAS, a climatology built from CALIPSO profiles and supplied here in 60 m steps. It is a further product, not the CALIPSO file itself. This LIVAS dataset came from Version 4.5 [[7]](#floutsi "Floutsi et al. (2026) · §2.1.2, p. 1905 · LIVAS derived from CALIPSO Level 2 Version 4.5, with 60 m vertical resolution."), while the lidar ratios quoted above belong to Version 4.10. The case therefore does not test that earlier release.

<a id="theory-10.32.2-p44"></a>
The two profiles agree within uncertainty for both backscatter and extinction, except between 1.95 and 2.22 km. There LIVAS gave zero. Floutsi and colleagues suggest that CALIPSO probably failed to detect the aerosol [[7]](#floutsi "Floutsi et al. (2026) · §3.3.1, p. 1911, and Fig. 9, p. 1912 · Agreement, the interval at zero and its likely cause."). To explain why the file shows zero, they refer back to the processing rule illustrated in their June 2022 comparison. LIVAS assigns zero to air classified as clear [[7]](#floutsi "Floutsi et al. (2026) · §3.2, pp. 1909–1910 · Clear-air features set to zero in LIVAS."). A zero in the file can therefore mean "searched and not found".

<a id="theory-10.32.2-p45"></a>
The instruments were 6.5 km apart at closest approach and the ground average spans an hour. Spatial or temporal variation could also contribute to the difference. Still, a weak return fits the evidence better than an opaque barrier. LIVAS still reported dust below the gap, so the beam had not ended there. An opaque cloud is a different case. Below it almost no light returns, and no practical average over unchanged air could recover our hidden haze. The Mindelo sky had no such cloud, so this comparison says nothing about air beneath one. The satellite uncertainty band in Figure 9 is broad. The plotted satellite profile ends around 0.8 km, leaving the air closest to the ground untested [[7]](#floutsi "Floutsi et al. (2026) · p. 1912, Fig. 9 · Visual estimate of the lower extent of the satellite profile and width of its shading.").

### What to record for the low haze

<a id="theory-10.32.2-p46"></a>
A partly transmitting cloud falls between the two cases. In the first line of the third program change the cloud extinction from 0.005 to 0.001 m⁻¹, keeping its thickness at 1000 m. Its optical depth falls to 1. The final two limits should read `nan` and 0.433. One profile has no finite 95% detection limit. Four can detect a lower depth of 0.433 with 95% probability. Report the poor sensitivity if the transmission is known. Even the absence of a finite limit at one averaging length does not establish opacity.

<a id="theory-10.32.2-p47"></a>
The report of 0.15 assumes 40 sr aloft. With the same upper echo and 60 sr we would retrieve 0.246. Using that larger loss would raise our inferred one-profile detection depth below from 0.085 to 0.105. Changing our assumption leaves the actual light and the chance of detecting it unchanged. For the fixed interval 0.5–1.5 km, the noise and number of profiles set the echo threshold. Converting that threshold to a 95% detection depth also requires a transmission and a lidar ratio. The last column uses the original 40 sr above and 50 sr below.

| Path to the lower haze | Record for a miss | Depth detected 95% of the time |
| --- | --- | --- |
| Clear gap | Not detected, one profile, threshold 0.000750 sr⁻¹ | 0.085 |
| Clear gap | Not detected, four profiles, threshold 0.000375 sr⁻¹ | 0.041 |
| Cloud of depth 1 | Not detected, one profile, threshold 0.000750 sr⁻¹ | No finite limit |
| Cloud of depth 1 | Not detected, four profiles, threshold 0.000375 sr⁻¹ | 0.433 |
| Opaque cloud | Not observed from space | No useful limit |

<a id="theory-10.32.2-p48"></a>
These depths assume we know the layer edges. A layer at the listed depth can still be missed in one trial out of twenty. For the clear path, change the last lidar ratio in the third program from 50 to 70 sr. The same one-profile miss now carries a 95% detection depth of 0.124. The less light the particles scatter back for a given extinction, the more haze it takes to find them.

### What can a column tell us near the ground?

<a id="theory-10.32.2-p49"></a>
A true column total bounds the contribution of any one layer. A sum over detected layers gives no such bound. A depth of 0.20 could hide below a cloud when the report lists 0.15 above it. It could never be part of a true total of 0.15. Each instrument in this chapter adds something and leaves something open.

| Observation | What it adds | What stays open near the ground |
| --- | --- | --- |
| [Sun photometer](sun-photometers.md) | Optical depth of the whole column, by day with a clear view of the Sun | Height |
| [Elastic lidar](elastic-lidar.md) | Heights of layers | The lidar ratio, and air below full overlap |
| [Raman or high-spectral-resolution lidar](raman-hsrl-lidar.md#theory-10.28-p1) | Extinction without an assumed lidar ratio | The lowest air, and thin layers in daylight |
| [Doppler lidar and cloud radar](doppler-lidar-cloud-radar.md) | Motion, cloud and drizzle | The amount of aerosol |
| [Satellite radiometer](satellite-radiometers.md) | Maps of optical depth | Height, ground brightness and cloudy areas |
| [Several angles and polarization](multiangle-polarimetry.md) | A tighter fit, if the model is right | Most of the height, and errors in the particle model |
| Lidar in space | Heights along a narrow track | The lidar ratio, weak layers and air under thick cloud |

<a id="theory-10.32.2-p50"></a>
Check the path before [choosing a row in the lower haze table](#theory-10.32.2-p47). If the cloud flags and echoes below the cloud leave transmission uncertain, record the sensitivity as unknown. In either sky, keep the 0.15 with the upper haze. To test for haze near the ground, look up from below the cloud. To check the layer height from inside the air, [compare an aircraft’s climb and descent](mobile-profiles.md#theory-10.33-p1). Why might they put the same boundary at different heights? Return to the [Part IV reading routes](../parts/observations-remote-sensing/index.md) or the [Part IV index](../parts/observations-remote-sensing/subject-index.md).

## Sources

<a id="caliop-l1"></a>
[1] C. A. Hostetler, Z. Liu, J. Reagan, M. Vaughan, D. Winker, M. Osborn, W. H. Hunt, K. A. Powell and C. Trepte (2006). *CALIOP Algorithm Theoretical Basis Document: Calibration and Level 1 Data Products*. PC-SCI-201, Release 1.0. [Record at NASA](https://ntrs.nasa.gov/citations/20250006623). P. 14, §3. P. 17, Eqs. 3.7–3.8. P. 19, §4.1.1. Pages are the printed ones. The document describes the design just before launch. Its calibration range is not the one used in Version 4. Return to [the normalized signal](#theory-10.32.1-p3) or [the first calibration range](#theory-10.32.1-p4).

<a id="kar"></a>
[2] J. Kar, M. A. Vaughan, K.-P. Lee and coauthors (2018). CALIPSO lidar calibration at 532 nm: version 4 nighttime algorithm. *Atmospheric Measurement Techniques* 11, 1459–1479. [doi:10.5194/amt-11-1459-2018](https://doi.org/10.5194/amt-11-1459-2018). §2.1, pp. 1461–1462. §2.2, pp. 1462–1463, Eqs. 2–4. The effect of a wrong ratio on $C$ is our calculation. Return to [the Version 4 range and the calibration constant](#theory-10.32.1-p5).

<a id="caliop-sibyl"></a>
[3] M. A. Vaughan, D. M. Winker and K. A. Powell (2005). *CALIOP Algorithm Theoretical Basis Document, Part 2: Feature Detection and Layer Properties Algorithms*. PC-SCI-202 Part 2, Release 1.01. [Record at NASA](https://ntrs.nasa.gov/citations/20250006627). P. 20, §3.2.1, Eqs. 3.1–3.3. Pp. 21–24, §3.2.2, Eq. 3.8. Pp. 27–28 and 30. P. 63, Table 5.3. §4.5, pp. 55–56. Pp. 64–66, Fig. 5.1. P. 67, Fig. 5.2 and p. 68, Table 5.4 disagree at 1 km for segment 3. We use the tabulated frequency of 0.004. Pages are the printed ones. P. 66 prints the halved limit as 0.0075, but half of 0.0015 sr⁻¹ is 0.00075 sr⁻¹. The lidar ratio of 20 sr is our calculation from Table 5.3. Return to [the attenuated scattering ratio](#theory-10.32.1-p7), [the threshold](#theory-10.32.1-p9), [the simulated layer](#theory-10.32.1-p10) or [the rejection limit](#theory-10.32.1-p11).

<a id="liu"></a>
[4] Z. Liu, J. Kar, S. Zeng and coauthors (2019). Discriminating between clouds and aerosols in the CALIOP version 4.1 data products. *Atmospheric Measurement Techniques* 12, 703–734. [doi:10.5194/amt-12-703-2019](https://doi.org/10.5194/amt-12-703-2019). §1, p. 704. Appendix A, p. 730. Pages 705–706 describe the five inputs and the Version 3 score in Eq. 1. Version 4 updates the distributions. See pp. 714–715, Table 1 for special cases. Return to [the Version 4 search](#theory-10.32.1-p9) or [the classification score](#theory-10.32.2-p2).

<a id="kim18"></a>
[5] M.-H. Kim et al. (2018). The CALIPSO version 4 automated aerosol classification and lidar ratio selection algorithm. *Atmospheric Measurement Techniques* 11, 6107–6135. [doi:10.5194/amt-11-6107-2018](https://doi.org/10.5194/amt-11-6107-2018). §2.1, Fig. 1, p. 6109. §2.1.1, Eqs. 1–2, p. 6110. §2.1.3, p. 6112. Table 2, p. 6116. The three depolarization ratios in our table are invented. Return to [the particle estimate](#theory-10.32.2-p3), [the subtype limits](#theory-10.32.2-p5) or [what a subtype means](#theory-10.32.2-p6).

<a id="young18"></a>
[6] S. A. Young et al. (2018). Extinction and optical depth retrievals for CALIPSO's Version 4 data release. *Atmospheric Measurement Techniques* 11, 5701–5727. [doi:10.5194/amt-11-5701-2018](https://doi.org/10.5194/amt-11-5701-2018). It describes Version 4.10. §2.2.1, p. 5705. §2.2.3, Eq. 1 and Fig. 2, pp. 5706–5709. §3.5, p. 5721. §2.2.4, p. 5708. Table 2, p. 5711. Table 3, p. 5712. §3.6, p. 5723. The flag shares in §3.5 differ from Table 3 and come without a stated sample, so we use the table. Return to [errors carried down](#theory-10.32.2-p14), [the clean-air test](#theory-10.32.2-p16), [the 3% example](#theory-10.32.2-p20), [ratios that are too low](#theory-10.32.2-p21), [the flags](#theory-10.32.2-p27), [flag selection](#theory-10.32.2-p28), [the opaque starting ratio](#theory-10.32.2-p30) or [the apparent base](#theory-10.32.2-p34).

<a id="floutsi"></a>
[7] A. A. Floutsi, K. Rizos, D. Trapon and coauthors (2026). On the representativeness of the ground-based lidar observations for satellite calibration/validation – the example of the archipelago of Cabo Verde. *Atmospheric Measurement Techniques* 19, 1901–1925. [doi:10.5194/amt-19-1901-2026](https://doi.org/10.5194/amt-19-1901-2026). §2.1.2, p. 1905. §3.2, pp. 1909–1910. §3.3.1, pp. 1910–1911. Fig. 9, p. 1912. The satellite profiles are LIVAS, derived from CALIPSO Level 2 Version 4.5. The contrast with an opaque cloud is ours. Return to [the overpass](#theory-10.32.2-p42), [the data product](#theory-10.32.2-p43), [the gap in the profile](#theory-10.32.2-p44) or [the uncertainty band](#theory-10.32.2-p45).
