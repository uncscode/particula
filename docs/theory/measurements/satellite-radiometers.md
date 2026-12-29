---
theorySection: true
theorySymbols:
  L: local-radiance-at-the-satellite@theory-10.30.1-p2
  E: local-solar-irradiance@theory-10.30.1-p2
  μ: local-cosine-from-vertical@theory-10.30.1-p2
  π: local-circle-constant@theory-10.30.1-p2
  ρ: local-reflectance-at-the-top@theory-10.30.1-p2
  τ: local-aerosol-optical-depth@theory-10.30.1-p5
  a: local-ground-reflectance@theory-10.30.1-p5
  T: local-haze-transmission@theory-10.30.1-p5
  s: local-haze-reflectance-from-below@theory-10.30.1-p6
  S: local-brightening-per-optical-depth@theory-10.30.1-p8
  k: local-path-light-coefficient@theory-10.30.1-p8
  h: local-dimming-coefficient@theory-10.30.1-p8
  c: local-bounce-coefficient@theory-10.30.1-p8
  ω: local-single-scattering-albedo@theory-10.30.1-p9
  p: local-phase-function@theory-10.30.1-p9
  b: local-share-scattered-across@theory-10.30.1-p10
  δ: local-small-error@theory-10.30.1-p20
  r: local-ground-red-to-infrared-ratio@theory-10.30.1-p17
  N: local-number-of-areas-kept@theory-10.30.2-p5
  j: local-area-index@theory-10.30.2-p5
description: Turn a satellite's red and infrared reflectance into aerosol optical depth, see what a wrong guess about the ground costs, and find out which places a mapped mean describes.
---

# 10.30 Satellite radiometers and aerosol maps

<a id="theory-10.30"></a>
<a id="theory-10.30-fig1"></a>
![Two possible scenes under the same satellite reading. On the left, marked A, haze of optical depth 0.176 lies over darker ground of red reflectance 0.05. On the right, marked C, the air is clear over brighter ground of 0.07. Both scenes read red 0.070 and shortwave infrared 0.100. The figure asks which ground it is.](../../images/satellite-radiometers/toc.svg)

<a id="theory-10.30-p1"></a>
A satellite looks straight down at a patch of ground and finds it brighter in red light than last week. Is there haze above it, or has the ground itself become paler? The lidars and radar of Sections [10.27](elastic-lidar.md) to [10.29](doppler-lidar-cloud-radar.md) sent out their own pulses, and the delay of each return told them how far away it came from. A radiometer that records reflected sunlight has no such clock. It gives us a reflectance, the brightness seen from space divided by the brightness that perfectly white, matte ground would have under the same Sun and no air. What the haze scatters and what the ground reflects arrive together, in that one number.

<a id="theory-10.30-p2"></a>
In our calculated scene the red reflectance rises from 0.050 to 0.070. Haze over unchanged ground can do that. So can clear air, if the ground now reflects 0.070 by itself. The haze would need a red optical depth of 0.176. That tells us how much of a direct beam gets through the column. For a vertical beam, about 84% remains in the beam, $e^{-0.176}$. Red is one band, a range of wavelengths recorded together as one value. A second band, in the shortwave infrared near 2.1 µm, helps because fine haze nearly disappears there while the ground still shows. But we need the ground in red. To use the infrared reading we need a rule relating the ground's reflectance in the two bands.

<a id="theory-10.30-p3"></a>
A map adds a different problem. It averages optical depth only over the places that pass a screen, a rule that here leaves out cloudy areas and bright soil. In a second calculated example the haze stays exactly as it was and some clouds move. The mean over the areas kept rises from 0.100 to 0.155, while the regional mean stays at 0.190. For an independent check we can turn to a Sun photometer, which stands on the ground and looks straight at the Sun. So we ask three things. What must be assumed to turn brightness into optical depth? Which places were allowed into the mean? And what can the photometer test?

## Knowledge graph

<a id="theory-10.30-fig2"></a>
<img src="../../images/satellite-radiometers/graph.svg" width="440" alt="Haze and ground both contribute to the red reading of 0.070. In this example the ground alone supplies the infrared reading of 0.100. Multiply it by the assumed ratio of ground red to ground infrared reflectance. A ratio of 0.5 gives scene A with optical depth 0.176. A ratio of 0.7 gives clear scene C. A matched Sun photometer can distinguish them. Matched pairs alone cannot test excluded areas. In a separate example of 100 areas, cloud and bright soil are left out. On day 2 cloud clears over 15 hazier areas while the haze stays the same, so 55 areas are kept instead of 40. The mean of the areas kept rises from 0.100 to 0.155 while the regional mean stays at 0.190." />

<a id="theory-10.30-p4"></a>
Start with the red reading, which haze and ground share. Turning it into an optical depth is called a retrieval, and it needs two things that the measurement does not supply. One is a model of the haze, which relates optical depth to brightness. We keep that model fixed. The other is a rule that estimates the red ground from the infrared ground. If the rule is wrong, haze appears that is not there, or real haze goes missing. Section 10.30.1 works out the sign and the size.

<a id="theory-10.30-p5"></a>
Now turn to the aerosol map, a separate example with 100 areas. Its mean can mislead in two ways. The areas left out may not resemble the rest, and the retrieval may be off even where it was made. A Sun photometer looks at the Sun, so the reflectance of the ground does not enter its reading. Matched with the satellite, it tests the values where both had a clear view. The matches cannot say what the map left out, and no optical depth, however well tested, says how much of the haze is near the ground. Section 10.30.2 separates the error in the values from the error in which areas they represent.

<a id="theory-10.30.1"></a>
## 10.30.1 Surface reflectance and spectral bands

### Radiance depends on the Sun, so divide it out

<a id="theory-10.30.1-p1"></a>
The satellite measures radiance, the power that arrives from a small cone of directions, per area, per steradian and per interval of wavelength. A low Sun lights the ground less, so the same ground gives less radiance. To compare scenes we divide by the sunlight that was available.

<a id="theory-10.30.1-p2"></a>
Let $L$ be the radiance leaving the top of the atmosphere toward the satellite, in W m⁻² sr⁻¹ µm⁻¹. Let $E_0$ be the solar irradiance on a surface that faces the Sun above the atmosphere, in W m⁻² µm⁻¹, and $\mu_0$ the cosine of the Sun's angle from vertical. Below, $\mu$ is the same cosine for the direction of view. The reflectance $\rho$ is

<a id="theory-10.30.1-eq1"></a>
[Equation 10.30.1.1](#theory-10.30.1-eq1)

$$
\rho=\frac{\pi L}{\mu_0E_0}.
$$

<a id="theory-10.30.1-p3"></a>
The $\pi$ carries the steradian. It is the factor that turns the radiance of a [surface equally bright in every direction](../optics/surface-and-sensor.md#flux-and-directional-reflectance) into its upward flux, so $\rho$ has no unit, and under clear, transparent air it equals the reflectance of such a ground. Take $E_0=1500$ W m⁻² µm⁻¹, a round value for red light, and a reflectance of 0.070. With the Sun at 53.1° from vertical, $\mu_0=0.6$ and the radiance is 20.1 W m⁻² sr⁻¹ µm⁻¹. With the Sun at 36.9°, $\mu_0=0.8$ and it is 26.7. The radiance has changed by a third and the ground has not changed at all. Some data files store $\rho\mu_0$ instead, so check before you divide.

### One brightness, many explanations

<a id="theory-10.30.1-p4"></a>
We now fix one setup, with one Sun, one view, one red band and one kind of haze, and use it for the calculations in this subsection, naming any change. A scene is then one choice of ground and optical depth within it. The setup is invented, not a satellite measurement. The Sun is 53.1° from the zenith and the satellite looks straight down. The band is at 650 nm. One even layer of haze covers flat ground that is equally bright in every direction. The haze scatters 95% of the light it intercepts and shares it among directions by a Henyey–Greenstein phase function, a simple standard shape, with an [asymmetry parameter](../optics/phase-functions.md#theory-8.4.2) of 0.5. Air molecules and gases are left out, and so are noise, cloud and light from neighbouring pixels.

<a id="theory-10.30.1-p5"></a>
Let $\tau$ be the optical depth of the haze in red light, measured straight up through the whole column. It is a [property of the column](../optics/population-extinction.md#theory-8.3.3-eq1), not of the air at the ground. Let $a$ be the reflectance of the ground in the same band. Three paths of light reach the satellite. Some light is scattered up by the haze and never touches the ground. Its reflectance is $\rho_{\mathrm{haze}}$. Some crosses the haze, reflects once from the ground and crosses the haze again. It adds $T_{\mathrm{down}}\,T_{\mathrm{up}}\,a$, where $T_{\mathrm{down}}$ and $T_{\mathrm{up}}$ are the shares that get through each time, direct and scattered light together.

<a id="theory-10.30.1-p6"></a>
The rest bounces between ground and haze first. The haze returns a share $s$ of the upward light to the ground, and the ground reflects a share $a$ of that, so each extra round multiplies the light by $s\,a$. All the rounds together give $T_{\mathrm{down}}\,T_{\mathrm{up}}\,a\,[1+s\,a+(s\,a)^2+\cdots]$. This is a geometric series, and for $s\,a<1$ the bracket sums to $1/(1-s\,a)$. The three paths add up to [[1]](#atbd-land "NASA Dark Target, land algorithm · §5, Eq. 28 · Reflectance at the top of the atmosphere from path reflectance, two transmissions, surface reflectance and atmospheric backscattering.")

<a id="theory-10.30.1-eq2"></a>
[Equation 10.30.1.2](#theory-10.30.1-eq2)

$$
\rho=\rho_{\mathrm{haze}}+\frac{T_{\mathrm{down}}\,T_{\mathrm{up}}\,a}{1-s\,a}.
$$

<a id="theory-10.30.1-p7"></a>
The left side is one measured number. The right side has two unknowns, the ground $a$ and the depth $\tau$, which sets the other four terms once the kind of haze is known. For thin haze the equation becomes a straight line in $\tau$, which shows what the two do to each other. Compare a [change in particle sizes that also leaves the readings unchanged](../climate/inverse-problems.md#theory-9.7.1-p4).

<a id="theory-10.30.1-eq3"></a>
[Equation 10.30.1.3](#theory-10.30.1-eq3)

$$
\rho\approx a+S(a)\,\tau,\qquad S(a)=k-h\,a+c\,a^2
$$

<a id="theory-10.30.1-p8"></a>
$S$ is the brightening per unit of optical depth. The first term, $k$, is light the haze sends straight to the satellite. The second, $h\,a$, is ground light lost because the haze dims it on the way down and up. The third, $c\,a^2$, is the first extra round, light that the haze sends back and the ground reflects a second time. None of them has a unit. For our haze and angles $k=0.118$, $h=0.704$ and $c=0.579$.

<details class="theory-proof">
<summary>Show full derivation · Haze that is thin enough to add up</summary>

<a id="theory-10.30.1-p9"></a>
Keep only terms in the first power of $\tau$. Let $\omega$ be the single-scattering albedo, the share of intercepted light that is scattered, and $p$ the phase function in sr⁻¹, which integrates to 1 over all directions as in [Equation 8.4.1.1](../optics/phase-functions.md#theory-8.4.1-eq1). Light scattered once by a thin layer has the radiance $\omega\,p\,E_0\,\tau/\mu$, the [thin limit found in Section 8.5](../optics/radiative-transfer.md#theory-8.5.3-p6). Put it into [Equation 10.30.1.1](#theory-10.30.1-eq1).

<a id="theory-10.30.1-eq4" tabindex="-1"></a>
[Equation 10.30.1.4](#theory-10.30.1-eq4) · light that never reaches the ground

$$
\rho_{\mathrm{haze}}=\frac{\pi\,\omega\,p}{\mu_0\,\mu}\,\tau=k\,\tau
$$

<a id="theory-10.30.1-p10"></a>
Now follow the sunbeam down. It crosses a slant depth $\tau/\mu_0$. Of the light intercepted there, a share $1-\omega$ is absorbed and a share $\omega\,b(\mu_0)$ is scattered back up, where $b(\mu)$ is the part of the scattered light that crosses to the other hemisphere. The rest still reaches the ground. On the way up the same holds for the direction of view, with $\mu$ in place of $\mu_0$, because a light path can be reversed.

<a id="theory-10.30.1-eq5" tabindex="-1"></a>
[Equation 10.30.1.5](#theory-10.30.1-eq5) · two crossings

$$
\begin{aligned}
T_{\mathrm{down}}\,T_{\mathrm{up}}&\approx1-h\,\tau,\\
h&=\frac{1-\omega+\omega\,b(\mu_0)}{\mu_0}+\frac{1-\omega+\omega\,b(\mu)}{\mu}
\end{aligned}
$$

<a id="theory-10.30.1-p11"></a>
Light leaving the ground is equally bright in every upward direction, so the share of its flux in a small range $d\mu$ is $2\mu\,d\mu$. Each direction meets a slant depth $\tau/\mu$, and the haze returns the share $\omega\,b(\mu)$ of what it intercepts. The two factors of $\mu$ cancel.

<a id="theory-10.30.1-eq6" tabindex="-1"></a>
[Equation 10.30.1.6](#theory-10.30.1-eq6) · light returned to the ground

$$
s\approx2\,\omega\,\tau\int_0^1b(\mu)\,d\mu=c\,\tau
$$

<a id="theory-10.30.1-p12"></a>
Insert the three results into [Equation 10.30.1.2](#theory-10.30.1-eq2), expand $1/(1-c\,\tau\,a)\approx1+c\,\tau\,a$ and drop $\tau^2$.

<a id="theory-10.30.1-eq7" tabindex="-1"></a>
[Equation 10.30.1.7](#theory-10.30.1-eq7) · the straight line

$$
\begin{aligned}
\rho&\approx k\,\tau+(1-h\,\tau)(1+c\,\tau\,a)\,a\\
&\approx a+(k-h\,a+c\,a^2)\,\tau
\end{aligned}
$$

<a id="theory-10.30.1-p13"></a>
With $\omega=0.95$, $\mu_0=0.6$ and $\mu=1$, the light turns through 126.9° and $p=0.0237$ sr⁻¹. The shares sent across are $b(0.6)=0.258$ and $b(1)=0.171$. Two limits check the result. Without haze $\rho=a$, and over black ground only $k\,\tau$ remains.

</details>

<a id="theory-10.30.1-p14"></a>
Over ground of 0.05, $S=0.084$. The line says that a rise of 0.02 needs an optical depth of $0.02/0.084=0.24$. That is too much, because it counts only the first scattering. In haze of this depth some light scatters twice or more, and the scene brightens faster. With every order of scattering included, the answer is 0.176. So use the line only for the first response to a trace of haze. From here on, optical depths come from the full calculation unless we name the straight line.

<a id="theory-10.30.1-p15"></a>
Now read the measurement backwards. Which pairs of ground and haze give a red reflectance of 0.070? In [Figure 10.30.1.1](#theory-10.30.1-fig1), follow the curve from left to right along the lower axis. Black ground needs an optical depth of 0.436. Paler ground needs less, and ground of 0.07 needs none. Every point on the curve fits exactly. The red band alone has limited the haze to between 0 and 0.44, for this kind of haze, and can do no more. The upper axis looks ahead to the second band. It divides each red ground by an infrared ground of 0.100, so A sits at $0.05/0.10=0.5$.

<a id="theory-10.30.1-fig1"></a>
![One falling curve of haze optical depth against the red reflectance of the ground, with the ratio of red to shortwave infrared ground reflectance on the upper axis. The curve starts at 0.436 over black ground, passes 0.345 at ground 0.02 and 0.239 at 0.04, and reaches zero at 0.07. A circle marked A lies at ground 0.05, ratio 0.5, haze 0.176. A square marked C lies at ground 0.07, ratio 0.7, clear air.](../../images/satellite-radiometers/fits.svg)

[Figure 10.30.1.1](#theory-10.30.1-fig1) · Every pair of ground and haze on the curve gives 0.070 in red and 0.100 in the shortwave infrared. The upper axis is the ratio of ground reflectances each pair would need. A is haze of 0.176 over ground of 0.05 and C is clear air over ground of 0.07. Calculated with all orders of scattering for one Sun, one view and an invented haze that is transparent in the shortwave infrared. These are exact fits without noise, not a retrieval from data.

### A second band moves the question to the ground

<a id="theory-10.30.1-p16"></a>
Small particles scatter much less light as the wavelength grows. Near 2.1 µm, fine haze such as smoke is almost transparent, while the ground is still bright. A band there sees mostly ground, but not in red. We still need a rule that connects the two.

<a id="theory-10.30.1-p17"></a>
Let $r$ be the ratio we assume between the ground's red reflectance and its infrared reflectance. It is not the ratio of the two readings at the satellite, because the red reading may contain haze. Let $\rho_{\mathrm{ir}}$ be the infrared reading. If the haze is fully transparent there, that reading is the infrared reflectance of the ground. The rule then estimates the red ground. A hat marks the estimate. If the ratio is right and the haze is transparent in the infrared, $\hat a$ equals the true $a$. The converse fails because two errors can cancel.

<a id="theory-10.30.1-eq8"></a>
[Equation 10.30.1.8](#theory-10.30.1-eq8)

$$
\hat a=r\,\rho_{\mathrm{ir}}.
$$

<a id="theory-10.30.1-p18"></a>
Assume $r=0.5$ and start from a clear scene with 0.050 in red and 0.100 in the infrared. Three changes each raise the red reflectance to 0.070.

| Scene | Ground, red | Ground, infrared | True $\tau$ | Red seen | Infrared seen | Retrieved $\tau$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Start | 0.05 | 0.10 | 0 | 0.050 | 0.100 | 0 |
| A · haze arrives | 0.05 | 0.10 | 0.176 | 0.070 | 0.100 | 0.176 |
| B · ground pales in both bands, ratio still 0.5 | 0.07 | 0.14 | 0 | 0.070 | 0.140 | 0 |
| C · ground pales in red only, ratio now 0.7 | 0.07 | 0.10 | 0 | 0.070 | 0.100 | **0.176** |

<a id="theory-10.30.1-p19"></a>
The second band earns its place by separating A from B. In B the infrared rises to 0.140, so the rule blames the ground. It is right to, because this ground kept the assumed ratio. The band cannot separate A from C. Their two readings are identical, and the retrieval reports haze of 0.176 in perfectly clear air. The new band brought one new measurement and one new unknown, the ratio. Only knowledge of the ground or a separate look at the haze can decide between A and C.

### What does a wrong ground cost?

<a id="theory-10.30.1-p20"></a>
Predict the sign first, over dark ground, where more haze means a brighter scene. If you believe the ground is brighter than it is, you credit the ground with light that came from the haze. The haze comes out too thin. Let $\delta a=\hat a-a$ be the assumed minus the true ground reflectance and $\delta\tau$ the resulting error in optical depth. The measured $\rho$ is fixed. For small errors, the brightness added by the change of ground and the brightness added by the change of haze must therefore cancel.

<a id="theory-10.30.1-eq9"></a>
[Equation 10.30.1.9](#theory-10.30.1-eq9)

$$
\begin{aligned}
0&\approx\frac{\partial\rho}{\partial a}\,\delta a+\frac{\partial\rho}{\partial\tau}\,\delta\tau,\\
\delta\tau&\approx-\frac{\partial\rho/\partial a}{\partial\rho/\partial\tau}\,\delta a.
\end{aligned}
$$

<a id="theory-10.30.1-p21"></a>
Both slopes belong to the true scene and include every order of scattering. The first, $\partial\rho/\partial a$, says how much the reading rises when the ground gets paler. It is always positive. The second, $\partial\rho/\partial\tau$, says how much the reading rises when the haze thickens. It sets the sign of the error, and where it is small a small mistake about the ground becomes a large mistake about the haze. In the limit of no haze the first slope is 1 and the second is $S(a)$, so $\delta\tau\approx-\delta a/S(a)$. At $a=0.05$ this straight line puts the cost of an error of 0.01 at 0.12 either way. It knows nothing of the limit at clear air, and 0.01 is not a small step. Solve the full problem for a clear scene over ground of 0.05. With the ground assumed to be 0.04, the retrieval returns 0.091. With 0.06, the line would give −0.12, but even clear air over that ground is brighter than the reading. No physical optical depth fits.

<a id="theory-10.30.1-p22"></a>
At an optical depth of 0.2 over the same ground the slopes are 0.874 and 0.134, and the estimated cost falls to $0.01\times0.874/0.134=0.065$. Solving the full problem for a true optical depth of 0.2 gives the errors below. An error of 0.01 is not quite small, so the two columns differ in size.

| True ground, red | Ground assumed 0.01 too bright | Ground assumed 0.01 too dark |
| ---: | ---: | ---: |
| 0.02 | −0.061 | +0.054 |
| 0.05 | −0.071 | +0.061 |
| 0.10 | −0.096 | +0.077 |

<a id="theory-10.30.1-p23"></a>
The same mistake costs more over paler ground, because there haze brightens the scene less. This is why such retrievals look for dark targets. NASA's Dark Target algorithm does this for MODIS, the radiometers on the Terra and Aqua satellites. Its documentation gives the same scale, an error of order 0.1 in optical depth for 0.01 in surface reflectance [[1]](#atbd-land "NASA Dark Target, land algorithm · §5.4 · An error of 0.01 in assumed surface reflectance leads to an error of order 0.1 in optical depth."). Our numbers belong to one invented haze and do not test that statement.

### Over pale ground, one reading can have two depths

<a id="theory-10.30.1-p24"></a>
How pale can the ground get before more haze stops brightening it? Over moderately pale ground the brightness first dips and then climbs. Thin haze takes away more light from the ground than it adds of its own, and thicker haze, which scatters light many times, brightens the scene again. The dip appears once the first trace of haze no longer brightens the scene. To find that ground, set $S(a)=0$ in [Equation 10.30.1.3](#theory-10.30.1-eq3). The root between zero and one is about 0.201. At optical depth 0.2 for this haze and these Sun and viewing angles, $\partial\rho/\partial\tau$ reaches zero only at about 0.300. Between those two ground reflectances the initial slope $S$ and the slope at 0.2 have opposite signs. Take ground of 0.220 under haze of 0.200 and assume it 0.001 too bright. There $S=-0.009$, which would predict too much haze. The slope at the true depth is $+0.039$, which predicts too little, and the full calculation returns 0.175. Use the slope at the depth you have.

<a id="theory-10.30.1-p25"></a>
On the falling side of the dip the error does change sign. Take haze of 0.100 and assume the ground 0.001 too bright. Over dark ground of 0.05, where there is no dip, the haze comes back as 0.092, too thin. Over ground of 0.35 we are on the falling side. The slope is $-0.039$, and it comes back as 0.126, too thick. For both we searched only between 0 and 0.2, to stay near the true depth. That limit was our choice, and the measurement does not supply it. Over the assumed ground of 0.351, an optical depth of 0.766 gives the same reading. [Equation 10.30.1.9](#theory-10.30.1-eq9) describes a small step along one branch of solutions. It cannot say which branch is real.

<a id="theory-10.30.1-p26"></a>
So one reading can have two answers even when the ground is known exactly. Ground of 0.260 reads 0.260 in clear air and again under haze of 0.200, with a dip of about 0.001 between. [The second program below](#theory-10.30.1-p36) finds such pairs. At the bottom of the dip, where the slope is zero, Equation 10.30.1.9 cannot be used at all. All these crossovers depend on the haze, the height of the Sun and the direction of view.

### A wrong ratio is a wrong ground

<a id="theory-10.30.1-p27"></a>
An error in the ratio passes straight into the estimated ground. Go back to dark ground, keep the infrared at 0.100 and the assumed ratio at 0.5, and let the true ratio vary.

| True ratio | Retrieved, true $\tau$ is 0 | Retrieved, true $\tau$ is 0.200 | Error at 0.200 |
| ---: | ---: | ---: | ---: |
| 0.40 | no solution | 0.133 | −0.067 |
| 0.50 | 0 | 0.200 | 0 |
| 0.55 | 0.051 | 0.232 | +0.032 |
| 0.60 | 0.096 | 0.264 | +0.064 |
| 0.70 | 0.176 | 0.325 | +0.125 |

<a id="theory-10.30.1-p28"></a>
In the first row the clear scene is darker than the assumed ground, and no positive optical depth can explain that. Doubt the ground, and count the failure. An average over many clean scenes needs its low errors as well as its high ones. Suppose noise gives two estimates, −0.02 and +0.02, for clear air. Their mean is zero. Replace the negative estimate with zero and the mean becomes 0.01. Drop it and the mean becomes 0.02. No real column has a negative optical depth, but an estimate can come out slightly negative, and keeping it stops the average from drifting upward. The MODIS Dark Target product keeps small negative values for this reason [[1]](#atbd-land "NASA Dark Target, land algorithm · §5.5 · Values from −0.05 to 0 are reported, −0.10 to −0.05 are reported as −0.05, and lower values are dropped."). The Python program below searches only from zero upward. With such a program, report the number of failed scenes beside the mean.

<a id="theory-10.30.1-p29"></a>
The transparent infrared is an assumption too. Change only that and give our haze half its red optical depth in the infrared, with the same scattering properties. The infrared reflectance rises from 0.100 to 0.107. The rule reads that as paler ground and estimates 0.054 in red, where the truth is still 0.050. A true 0.200 comes back as 0.175. Now use the wrong ratio too. With the infrared reading carried to eight places, 0.10737811, and a ratio of 0.46564427 instead of 0.5, the estimated red reflectance is back to 0.050 and the retrieved depth to 0.200. Agreement alone cannot verify either assumption. Desert dust has large particles and stays visible in the infrared, so for dust the assumption fails.

<a id="theory-10.30.1-p30"></a>
A known ratio is not always enough either. Suppose the ground reflects equally in both bands, and the haze has the same optical depth and scattering in both. Haze of 0.2 over ground of 0.15 then reads 0.161 twice, and so does clear air over ground of 0.161. The second band repeats the first. It helps only if haze and ground change differently from one band to the other.

### Run the two bands yourself

<a id="theory-10.30.1-p31"></a>
Particula predicts reflectance from optical depth. It has no retrieval in the other direction, so the program searches for the optical depth that matches the red band. It holds the measured numbers fixed and changes only the assumed ratio, then repeats the search for scene B.

```python
import numpy as np
from particula import optics
from scipy.optimize import brentq

red = np.array([650e-9])  # m
sun_cosine = 0.6  # Sun 53.1° from vertical
sun = optics.SolarInput(
    red, sun_cosine, direct_normal=1.0, diffuse_horizontal=0.0
)  # sunlight set to 1, so pi * radiance / sun_cosine is the reflectance


def red_reflectance(optical_depth, ground_red):
    """Return the reflectance seen from straight above."""
    haze = optics.SpectralColumn(
        red,
        interface_height_m=[2000.0, 0.0],
        optical_depth=[[optical_depth]],
        single_scattering_albedo=[[0.95]],
        phase_moments=[[0.5 ** np.arange(65)]],  # asymmetry 0.5
        sources=("invented haze",),
    )
    ground = optics.lambertian_surface(red, ground_red)
    light = optics.solve_shortwave(
        haze, sun, ground, streams=16, view_zenith_deg=0.0
    )
    return np.pi * light.radiance[0] / sun_cosine


def retrieve(measured_red, ground_red, lower=0.0, upper=1.0):
    """Return an optical depth between the limits that fits the red band."""
    if lower == 0.0 and abs(measured_red - ground_red) < 1e-9:
        return 0.0  # clear air over this ground already fits
    return brentq(
        lambda depth: red_reflectance(depth, ground_red) - measured_red,
        lower,
        upper,
    )


print("red    infrared  assumed ratio  ground red  optical depth")
for measured_red, measured_infrared, ratio in (
    (0.070, 0.100, 0.5),  # A, or C read with the wrong ratio
    (0.070, 0.100, 0.6),
    (0.070, 0.100, 0.7),  # C, clear air
    (0.070, 0.140, 0.5),  # B, clear air
):
    ground_red = ratio * measured_infrared
    depth = retrieve(measured_red, ground_red)
    print(
        f"{measured_red:.3f}  {measured_infrared:.3f}     {ratio:.1f}"
        f"            {ground_red:.3f}       {depth:.3f}"
    )
```

It prints:

```text
red    infrared  assumed ratio  ground red  optical depth
0.070  0.100     0.5            0.050       0.176
0.070  0.100     0.6            0.060       0.101
0.070  0.100     0.7            0.070       0.000
0.070  0.140     0.5            0.070       0.000
```

<a id="theory-10.30.1-p32"></a>
The first three rows have the same measurements. Haze falls from 0.176 to nothing because we changed our mind about the ground. The search works here because red reflectance rises steadily over these dark surfaces as optical depth increases from 0 to 1.

<a id="theory-10.30.1-p33"></a>
Try two changed readings before running them. A clear scene over ground with a true ratio of 0.6 reads 0.060 in red and 0.100 in the infrared. The assumed 0.5 makes the ground 0.01 too dark, so expect false haze. Add `(0.060, 0.100, 0.5)` to the list and the program gives 0.096. Next, let clear ground pale in both bands, to 0.070 and 0.120. Its infrared did rise, but not by enough for a ratio of 0.5, and `(0.070, 0.120, 0.5)` gives false haze of 0.101.

<a id="theory-10.30.1-p34"></a>
The other results above come from the same two functions. Make a reading with the true ground, then retrieve it with the wrong one. For example, `retrieve(red_reflectance(0.2, 0.06), 0.05)` returns 0.264, the 0.60 row of the ratio table, and `retrieve(0.05, 0.04)` returns the 0.091 of the clear scene. For a slope, step a little to each side and divide by the whole step.

- **Pale ground.** Set `reading = red_reflectance(0.1, 0.35)`. Then `retrieve(reading, 0.351, 0.0, 0.2)` gives 0.126 and `retrieve(reading, 0.351, 0.2, 1.0)` gives 0.766. The default limits miss both.
- **Ground slope, 0.874.** `(red_reflectance(0.2, 0.051) - red_reflectance(0.2, 0.049)) / 0.002`
- **Haze slope, 0.134.** `(red_reflectance(0.201, 0.05) - red_reflectance(0.199, 0.05)) / 0.002`
- **Haze that shows in the infrared.** The haze keeps its scattering properties, so the same function serves both bands. The infrared reading is `red_reflectance(0.1, 0.10)`, which is 0.107. Half of it is the estimated red ground, and `retrieve(red_reflectance(0.2, 0.05), 0.5 * red_reflectance(0.1, 0.10))` returns 0.175.

<a id="theory-10.30.1-p35"></a>
Now make the search fail. Put a ratio of 0.8 in the first row. Clear air over that ground already gives 0.080, and haze only adds to it. No depth reaches 0.070, and the search raises an error. The assumed ground is too bright.

<a id="theory-10.30.1-p36"></a>
Over pale ground a failed search does not prove that nothing fits. The search needs one prediction above the measurement and one below it, at the two ends of its range. In a dip both ends can lie above, with two answers between them. So find where the curve turns before you search. Run the next program after the original first block. For ground reflectance 0.26 it samples the curve at steps of 0.1 in optical depth. We assume a single dip in this example. A coarse grid alone cannot establish that assumption. It refines the lowest point between the neighbouring steps, then searches the falling side and the rising side separately.

```python
from scipy.optimize import minimize_scalar

ground_red = 0.26
depths = np.linspace(0.0, 1.0, 11)
predicted = [red_reflectance(depth, ground_red) for depth in depths]
lowest = np.argmin(predicted)
if lowest == 0 or lowest == len(depths) - 1:
    raise ValueError("No interior minimum found on this grid.")
turn = minimize_scalar(
    red_reflectance,
    bounds=(depths[lowest - 1], depths[lowest + 1]),
    args=(ground_red,),
    method="bounded",
    options={"xatol": 1e-8},
)
if not turn.success:
    raise RuntimeError(turn.message)
print(f"lowest red {turn.fun:.6f} at optical depth {turn.x:.3f}")
for measured_red in (0.2595, 0.258932):
    thinner = retrieve(measured_red, ground_red, 0.0, turn.x)
    thicker = retrieve(measured_red, ground_red, turn.x, 1.0)
    print(f"{measured_red:.6f}  optical depth {thinner:.3f} or {thicker:.3f}")
```

It prints:

```text
lowest red 0.258930 at optical depth 0.094
0.259500  optical depth 0.024 or 0.170
0.258932  optical depth 0.089 or 0.098
```

<a id="theory-10.30.1-p37"></a>
Both depths fit each reading, and the red band cannot choose. The second pair is easy to miss. The predictions at 0, 0.1 and 1 all lie above 0.258932, so splitting the search at 0.1 finds nothing. The turning point lies below the reading and gives each search the change of sign it needs. A reading exactly at the lowest point has one fit, where the curve touches it without crossing. A lower reading, such as 0.2589, has none between 0 and 1. A search that succeeds can hide an answer too. `retrieve(0.26, 0.26)` accepts clear air and returns 0, yet `retrieve(0.26, 0.26, 0.1, 1.0)` returns the 0.200 we met above.

<a id="theory-10.30.1-p38"></a>
So unless you know the ground is dark, work in this order.

1. Calculate the curve at several depths across the range you allow, and refine every turning point. Finer steps guard against a narrow dip.
2. Compare the reading with the turning points and with both ends, within the precision of the measurement. A match there is a fit.
3. Search each stretch between them, and report every depth found. If noise would blur two close depths, report the range.
4. If nothing fits, check the search limits, measurement uncertainty, ground rule and haze model. Even an exact fit needs an independent check. In scene C the wrong ground rule fits both readings and invents haze.

<a id="theory-10.30.1-p39"></a>
In the second program set `ground_red = 0.28` and replace `(0.2595, 0.258932)` with `(0.2790,)`. You should find 0.036 and 0.263.

### The rule has a history

<a id="theory-10.30.1-p40"></a>
We now leave our invented setup for the real MODIS processing. Our fixed ratio of 0.5 is the early form of its rule. Up to Collection 4, the fourth version of the data, that processing took red and blue ground reflectance as 1/2 and 1/4 of the value at 2.1 µm, and took aerosol to be transparent there [[2]](#kaufman "Kaufman et al., preprint · PDF p. 1, §1 · Red and blue surface reflectance as fixed fractions of the 2.1 µm value, with aerosol transparent there.") [[1]](#atbd-land "NASA Dark Target, land algorithm · §§5.4–5.5 · Fixed ratios and a transparent 2.11 µm channel in Collection 4 and earlier."). The physical idea was that chlorophyll darkens leaves in visible light while liquid water darkens them in the shortwave infrared [[1]](#atbd-land "NASA Dark Target, land algorithm · §5.4 · Chlorophyll and liquid water as the proposed reason for the correlation."). That explains why the two go together in vegetation. It does not fix the number.

<a id="theory-10.30.1-p41"></a>
Collection 5 replaced the fixed red ratio with a straight line in the 2.11 µm reflectance. Its slope and intercept both depend on the angle through which the light is scattered. The slope also depends on how green the ground is. Collection 6 kept the line and corrected the direction of the greenness term. Its greenness index compares the measured reflectances at 1.24 and 2.11 µm and rises with vegetation. As it rises, one part of the slope falls from 0.58 over sparse vegetation to 0.48 over dense vegetation [[1]](#atbd-land "NASA Dark Target, land algorithm · §5.4, Eqs. 31–35 · Slope and intercept of the red to 2.11 µm relation, with scattering angle and a shortwave vegetation index."). This retrieval also allows for aerosol at 2.11 µm and solves three channels together, blue, red and 2.11 µm [[1]](#atbd-land "NASA Dark Target, land algorithm · §§5.1 and 5.5 · Three reflectances give optical depth, a model weight and the 2.11 µm surface reflectance, with aerosol allowed at 2.11 µm.").

<a id="theory-10.30.1-p42"></a>
Where do such coefficients come from? The team fitted the surface relation to satellite scenes matched to low optical depths from AERONET, a ground network of Sun photometers. They then adjusted the coefficients by trial and error to improve the global results [[1]](#atbd-land "NASA Dark Target, land algorithm · §5.4 · Final coefficients differ from the regressions after adjustment."). AERONET retrievals also supplied the aerosol models, which are assigned beforehand by place and season [[1]](#atbd-land "NASA Dark Target, land algorithm · §5.3 · Aerosol models from clustered AERONET retrievals, with the fine model prescribed by region and season."). So the network that tests the product also helped to build it.

<a id="theory-10.30.1-p43"></a>
Would a wrong rule show in the map? It can, as haze that follows the ground. In 2010 Levy and colleagues compared Collection 5 with photometers at 550 nm, using only the highest quality retrievals (flag 3 on a scale from 0 to 3). Where the photometer optical depth was below 0.15, the mean satellite error exceeded +0.03 over scenes with a greenness index below 0.2. It fell below −0.03 where the index exceeded 0.6 [[3]](#levy10 "Levy et al. (2010) · §5.3 and Fig. 9, p. 10412 · Error against the shortwave infrared vegetation index at 550 nm, quality flag 3 and low photometer optical depth."). That paper describes its index with bands at 1.6 and 2.1 µm, not the 1.24 µm of the Collection 6 document, so do not carry its limits of 0.2 and 0.6 over to the slope above. In 2013 the team reported that the Collection 5 code had the greenness term the wrong way round, and that Collection 6 corrected it [[4]](#levy13 "Levy et al. (2013) · §4.4, PDF p. 16 · The vegetation dependence was reversed in the Collection 5 legend, equation and code."). The signs of the errors fit a ground taken as too dark in dry, pale places and too bright in green, dark ones. Connecting the two findings is our reading, not a result of either paper.

<a id="theory-10.30.1-p44"></a>
So much for a single reading. Before trusting an average of such values, ask which places were let in.

<a id="theory-10.30.2"></a>
## 10.30.2 Cloud selection, spatial support and validation

### The map moves and the aerosol does not

<a id="theory-10.30.2-p1"></a>
Cloud would be read as haze, and Section 10.30.1 showed why pale ground is risky. So a screen removes both. The spatial support of the map, the set of areas its mean describes, is whatever remains.

<a id="theory-10.30.2-p2"></a>
Imagine a region of 100 equal areas, again invented, with optical depths back at the 650 nm of our setup in Section 10.30.1. In 40 of them the optical depth is 0.10 over dark ground, always in view. Another 30 hold thicker haze of 0.30 over dark ground, but clouds cover them. The last 30 have 0.20 over bright soil that our screen rejects. The haze is the same on both days and its true mean over the region is $0.4\times0.10+0.3\times0.30+0.3\times0.20=0.190$. On day 1 the map keeps only the first 40 areas. On day 2 half of the clouds have moved on, and 15 of the hazier areas come into view.

<a id="theory-10.30.2-p3"></a>
In [Figure 10.30.2.1](#theory-10.30.2-fig1), compare which areas are kept on the two days, then compare the means. Day 1 gives 0.100. Day 2 gives $(40\times0.10+15\times0.30)/55=0.155$. The map has risen by 55%, and no particle was added.

<a id="theory-10.30.2-fig1"></a>
![A ten by ten grid shows optical depth 0.10 in 40 areas, 0.30 in 30 and 0.20 in 30 areas of bright soil, the same on both days. On day 1 only the 40 areas at 0.10 are kept. On day 2, 15 of the 30 cloudy areas clear, marked by a dark outline, so 55 are kept. The soil is left out on both days. Bars show the mean of the areas kept, 0.100 and then 0.155, both short of a dashed line at the true 0.190.](../../images/satellite-radiometers/map.svg)

[Figure 10.30.2.1](#theory-10.30.2-fig1) · The haze is the same on both days, with a true mean of 0.190. On day 1 the map keeps 40 of 100 areas, with a mean of 0.100. On day 2 half of the cloudy areas clear (dark outline), 55 are kept and the mean is 0.155. The bright soil is screened out on both days. The region is invented and every value kept is correct, so the whole gap to 0.190 is selection.

<a id="theory-10.30.2-p4"></a>
Average only the 40 areas kept on both days and the mean is 0.100 twice. This removes the effect of a changing set of areas, and no more. These common areas are 40% of the region, and they cannot speak for the rest. Now change the case drawn above. Let the haze in the 15 areas still under cloud on day 2 drop from 0.30 to 0.10. The true regional mean falls to 0.160. The map still rises to 0.155 and the common areas still show no change. Before we go on, put those 15 areas back at 0.30, so that the region again averages 0.190 on both days.

### Two errors that can hide each other

<a id="theory-10.30.2-p5"></a>
Number the areas kept with $j$, from 1 to $N$. The true optical depth of area $j$ is $\tau_j$ and the retrieved value is $\hat\tau_j$. Write $\bar\tau_{\mathrm{region}}$ for the true mean over the whole region. The error of the mapped mean then splits into two parts.

<a id="theory-10.30.2-eq1"></a>
[Equation 10.30.2.1](#theory-10.30.2-eq1)

$$
\frac1N\sum_{j=1}^{N}\hat\tau_j-\bar\tau_{\mathrm{region}}
=\underbrace{\frac1N\sum_{j=1}^{N}\tau_j-\bar\tau_{\mathrm{region}}}_{\text{selection}}
+\underbrace{\frac1N\sum_{j=1}^{N}(\hat\tau_j-\tau_j)}_{\text{retrieval}}
$$

<a id="theory-10.30.2-p6"></a>
This is exact, since the true mean of the areas kept was added and subtracted. Areas of unequal size need weights. Now relax the screen on day 2 and admit the soil. The setup is that of Section 10.30.1, with the Sun 53.1° from the zenith, a view straight down, the same haze model, a transparent infrared and an assumed ratio of 0.5. The dark areas really have that ratio, so their values stay correct. The soil has an infrared reflectance of 0.20 and a true ratio of 0.6. Its red ground is taken as 0.10 instead of 0.12, and the true 0.200 comes back as 0.357. Even this soil is darker in red than the 0.201 where the dip first appears. The error comes from the assumed ratio.

| Map | Areas kept | Map mean | Selection error | Retrieval error | Total error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Day 1 | 40 | 0.100 | −0.090 | 0 | −0.090 |
| Day 2 | 55 | 0.155 | −0.035 | 0 | −0.035 |
| Day 2, soil admitted | 85 | 0.226 | −0.019 | +0.055 | +0.036 |

<a id="theory-10.30.2-p7"></a>
More coverage brought the areas kept closer to the region and the map no closer to the truth. The total error changed sign and kept nearly the same size.

### What a real screen removes

<a id="theory-10.30.2-p8"></a>
So far whole areas entered the mean or stayed out. In a real product the same choice is made earlier too, among the pixels inside each value on the map. Take the Collection 6 land algorithm for MODIS. It reports one value for each retrieval cell, nominally 10 by 10 km straight below the satellite, and each cell holds 400 pixels of 0.5 km. It masks cloud, snow, ice and inland water, keeps pixels with a 2.11 µm reflectance between 0.01 and 0.25, then drops the brightest 50% and the darkest 20% of those left. At most 120 remain, and the main procedure needs at least 12 [[1]](#atbd-land "NASA Dark Target, land algorithm · §5.5 and Eqs. 43–44 · Box size, masks, reflectance limits, sorting, the minimum number of pixels, and the fallback for brighter ground."). So one value can rest on 3% of the pixels in its cell. With fewer than 12, a fallback for brighter ground may run, and its result is given quality flag 0 on a scale from 0 to 3. If you then keep only flag 3, you leave out those places as well. Our soil, at 0.20, would pass that reflectance limit. Rejecting it was our choice.

<a id="theory-10.30.2-p9"></a>
A screen can fail in both directions. If it misses cloud, the retrieval reads cloud as haze. Return to our 650 nm example. Take the dark ground of scene A with a true optical depth of 0.10, and let cloud with a reflectance of 0.4 in both bands cover a small part of it. Mix the reflectances by area in each band. Again take half the infrared reading as the red reflectance of the ground. Cloud raises that estimate too, offsetting some of the extra red light. With 1% cover the retrieval returns 0.117, with 2% 0.133 and with 5% 0.182. If the screen is too strict, it removes the event. One of the MODIS cloud tests looks for brightness that varies from pixel to pixel, and it also removed dense smoke. Collection 6 loosened it and still loses part of a plume [[5]](#atbd-app "NASA Dark Target, appendices · Appendix A2.2 · The spatial variability test removed heavy smoke, and the revised test still misses part of a plume.").

### A test that does not look at the ground

<a id="theory-10.30.2-p10"></a>
A [Sun photometer](sun-photometers.md#theory-10.26.1) measures how much the direct beam has faded. Placed under scenes A and C, it would read 0.176 and zero, and the tie that two bands could not break is gone. For a difference from the satellite to mean something, though, five things must match or be reported.

- **Wavelength.** Many products report at 550 nm and a photometer has its own channels. Suppose the optical depth falls with wavelength with an [Ångström exponent](sun-photometers.md#theory-10.26.1-eq11) of 1.3. Then the haze of scene A, 0.176 at 650 nm, has 0.218 at 550 nm, calculated before rounding. Comparing the two directly would show an error of 0.04 that neither instrument made.
- **Time.** Air moves between the overpass and the reading. [Section 10.4](column-representativeness.md#theory-10.4.3) turns a delay into a distance with the wind.
- **Footprint.** The satellite averages an area and the photometer looks along one line. Part of their difference is real variation between the two.
- **Quality.** Use the same quality flags as the map you want to judge, and state how many matches they removed.
- **Sites.** Keep apart the stations that helped to set the ground rule or the haze model. Agreement there shows a good fit. Agreement at stations held back shows that the rule transfers.

<a id="theory-10.30.2-p11"></a>
Levy and colleagues made such a test for Collection 5 over land, the version before the greenness correction. They centred a five-by-five block of retrieval cells, about 50 km across, on each Sun photometer. They needed at least five of the 25 satellite values and at least two photometer readings within 30 minutes of the overpass, and compared the two averages. The expected error allowed on either side was 0.05 plus 15% of the photometer optical depth. Across 85,463 matches from Terra and Aqua, 71.21% fell inside it. That number is for 650 nm, the wavelength of our example, and for retrievals at all quality levels [[3]](#levy10 "Levy et al. (2010) · Eq. 2, p. 10402, and Table 1, pp. 10404–10405 · Expected error over land, matching criteria and fraction inside it at 650 nm, all quality levels.").

<a id="theory-10.30.2-p12"></a>
Two limits belong with that number. A match could qualify even if the cell directly above the station was missing, so the comparison describes places and times with enough clear sky for both instruments. And the same network helped to develop the surface rule and the aerosol models. We do not know how many of these stations were held back.

<a id="theory-10.30.2-p13"></a>
Borrow that allowance for a thought experiment with our invented scene. At a true 0.200 it is ±0.080. A true ratio of 0.6 read with 0.5 gives an error of +0.064, which passes. Repeat that scene a hundred times and all hundred pass, each biased in the same direction. Clear the air over the very same ground and the error becomes +0.096, outside an allowance that has shrunk to ±0.050. So also plot the error against the reflectance and greenness of the ground. A pattern there points to the rule even when most matches pass.

<a id="theory-10.30.2-p14"></a>
Validation is also conditional on the sky. For the cloud test Levy and colleagues changed both the wavelength and the selection, to 550 nm and the highest quality retrievals (flag 3). The mean error was not significant where the cloud fraction was below 5% and approached 0.03 to 0.04 above 20%. The authors list several possible causes, including missed cloud, stray light from cloud edges, particles swollen by humidity, and a satellite and a photometer that sample different air [[3]](#levy10 "Levy et al. (2010) · §5.2 and Fig. 8, pp. 10411–10412 · Mean error at 550 nm against cloud fraction, quality flag 3, and its possible causes."). Do not call all of it cloud contamination.

<a id="theory-10.30.2-p15"></a>
Finally, the matches test the second part of [Equation 10.30.2.1](#theory-10.30.2-eq1), not the first. Put photometers in all 40 areas of day 1 and in all 55 of day 2. Let every match be perfect. The map still moves from 0.100 to 0.155 and misses 0.190 both times. A station under the cloud cannot help while the cloud is there, because it cannot see the Sun either. A station on the rejected soil could measure what the map left out, although it would have no satellite value to match.

### Take the rule to a city, or to another satellite

<a id="theory-10.30.2-p16"></a>
Keep the air and change the ground. Cities have less vegetation, and a rule made for vegetated land can assume a red ground that is too dark. Expect false haze over the city. Gupta and colleagues built a separate ground rule for cities, using stations in the continental United States, and added it to the Collection 6 retrieval. They compared the highest quality retrievals (flag 3) at 550 nm in US cells with more than 20% urban cover. The mean error fell from 0.075 to −0.007 and the share of matches inside that study's expected error, again built from 0.05 and 15%, rose from 58.6 to 85.3% [[6]](#gupta "Gupta et al. (2016) · Eqs. 10–11, p. 3300, prose, p. 3301, and Table 3, p. 3302 · Urban bias and share inside the expected error before and after the new surface rule, continental United States."). The rule had been made from data in that same region, so this mostly shows a good fit.

<a id="theory-10.30.2-p17"></a>
The stronger evidence is the test elsewhere. With stations in the continental United States left out, the study included 50,948 matches at 302 stations across land types. In the urban subset the mean error at 550 nm again fell nearly to zero [[6]](#gupta "Gupta et al. (2016) · §6 and Fig. 8, p. 3305 · Evaluation outside the continental United States."). So the new rule travels, at least on average. Some of these stations may still have contributed to the older land model.

<a id="theory-10.30.2-p18"></a>
Now keep the ground and change the instrument. VIIRS is a newer radiometer that carries on the MODIS record. Its shortwave infrared band lies at 2.25 µm, against 2.11 µm for MODIS on Aqua [[7]](#dt-diff "NASA Dark Target, instrument differences · Tables 1 and 2 · Band wavelengths and nominal Level 2 nadir footprints, page updated 1 October 2025."). The visible bands shift too. In their VIIRS test, Levy and colleagues pointed out that vegetation looks brighter in the VIIRS blue band and darker in its red band than in the corresponding MODIS bands [[8]](#levy15 "Levy et al. (2015) · §3.4, pp. 4093–4094 · MODIS surface ratios do not carry over to the VIIRS bands."). The ground rule has to be worked out again for the new bands. To see how a band combines light at different wavelengths, follow the [red and near-infrared detector responses on Terra MODIS](../optics/surface-and-sensor.md#what-an-instrument-records).

<a id="theory-10.30.2-p19"></a>
The cells change as well. The products compared have nominal cells of 6 by 6 km for VIIRS and 10 by 10 km for MODIS, straight below the satellite [[7]](#dt-diff "NASA Dark Target, instrument differences · Tables 1 and 2 · Band wavelengths and nominal Level 2 nadir footprints, page updated 1 October 2025."). The smaller cell covers 36% of the area of the larger, so the two describe different pieces of ground and air. A validation of one product is a reason to test the other in the same way, not a result for it. We have not checked the ratios, screens or skill of the current VIIRS product, so we give none.

### Which observation can distinguish haze from brighter ground?

<a id="theory-10.30.2-p20"></a>
Return to the red reading of 0.070 and the infrared reading of 0.100. Can the ground alone explain them? In red it can, if ground of 0.07 is plausible. Clear air over that ground reads the same as haze of 0.176 over ground of 0.05.

<a id="theory-10.30.2-p21"></a>
The infrared then removes one explanation. If the ground had paled in both bands at the assumed ratio of 0.5, as in scene B, the infrared would read 0.140. It reads 0.100, so B is out, provided the haze is transparent there. A and C remain, because both predict exactly these two readings.

<a id="theory-10.30.2-p22"></a>
A Sun photometer can choose between them. Matched in place, time and wavelength, it reads 0.176 under A and zero under C. It settles that column only, and it gives neither the height of the haze nor the mass near the ground. For a map, ask which areas were kept. Our mean rose from 0.100 to 0.155 as cloud cleared over 15 hazier areas. The same 40 areas averaged 0.100 both days.

<a id="theory-10.30.2-p23"></a>
Report these with any satellite optical depth.

- **The wavelength, the product and its version**, since the ground rule changes between versions.
- **The ground rule and the haze model**, and whether your scene resembles the places they were made for.
- **What was kept.** Give the number of pixels used in each cell, the position of the cells kept on the map, what removed the others and how many retrievals failed.
- **For a change in time, two pairs of means.** Give the mean over the areas kept on both dates beside the mean over all areas kept, and the share of the region that the common areas cover.
- **The matched test**, with its wavelength, time window, area and quality selection, and whether its stations had helped to set the rule.
- **That the value belongs to a whole column.** [Section 10.4](column-representativeness.md#theory-10.4.1) shows what else you need to reach the air near the ground.

<a id="theory-10.30.2-p24"></a>
Our example left out noise, calibration error, air molecules, uneven ground and wrong haze models, each of which widens the range of fits. It also looked only straight down. At a slant the ground and the haze change differently. Could several views of one place separate A from C without a rule for the ground's colour? That is the question for the next section, on [multiangle imaging and polarimetry](multiangle-polarimetry.md#theory-10.31-p1).

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="atbd-land"></a>
[1] NASA Dark Target. *Algorithm Theoretical Basis Document: Land Algorithm* (Collection 6). [Page at NASA](https://darktarget.gsfc.nasa.gov/atbd-land-algorithm). §5, Eq. 28. §§5.1 and 5.3–5.5, Eqs. 30–35 and 43–44. The text beside its Fig. 16 says that the red to 2.11 µm relation rises with greenness. We follow its Eq. 35, in which the slope falls, in agreement with [4]. Its Eq. 32 writes 2.12 µm for the band that the other equations call 2.11 µm. Return to [the claim](#theory-10.30.1-p6), [the claim](#theory-10.30.1-p23), [the claim](#theory-10.30.1-p28), [the claim](#theory-10.30.1-p40), [the claim](#theory-10.30.1-p41), [the claim](#theory-10.30.1-p42) or [the claim](#theory-10.30.2-p8).

<a id="kaufman"></a>
[2] Y. J. Kaufman, N. Gobron, B. Pinty, J.-L. Widlowski and M. M. Verstraete. *Theoretical Basis for the Surface Spectral Reflectance Relationships Used in the MODIS Aerosol Algorithm*. Preprint. [Copy at NASA](https://ntrs.nasa.gov/citations/20020043308). PDF p. 1, §1. We read the preprint, not a journal version. Return to [the claim](#theory-10.30.1-p40).

<a id="levy10"></a>
[3] R. C. Levy, L. A. Remer, R. G. Kleidman, S. Mattoo, C. Ichoku, R. Kahn and T. F. Eck (2010). Global evaluation of the Collection 5 MODIS dark-target aerosol products over land. *Atmospheric Chemistry and Physics* 10, 10399–10420. [doi:10.5194/acp-10-10399-2010](https://doi.org/10.5194/acp-10-10399-2010). Eq. 2, p. 10402. §3.2 and Table 1, pp. 10404–10405, all quality levels. §§5.2–5.3, Figs. 8 and 9, pp. 10411–10412, 550 nm and quality flag 3. §5.3 describes the greenness index with 1.6 and 2.1 µm, which differs from the 1.24 µm in Eq. 32 of [1]. Return to [the claim](#theory-10.30.1-p43), [the claim](#theory-10.30.2-p11) or [the claim](#theory-10.30.2-p14).

<a id="levy13"></a>
[4] R. C. Levy, S. Mattoo, L. A. Munchak, L. A. Remer, A. M. Sayer, F. Patadia and N. C. Hsu (2013). The Collection 6 MODIS aerosol products over land and ocean. *Atmospheric Measurement Techniques* 6, 2989–3034. [doi:10.5194/amt-6-2989-2013](https://doi.org/10.5194/amt-6-2989-2013). §4.4, PDF p. 16. Return to [the claim](#theory-10.30.1-p43).

<a id="atbd-app"></a>
[5] NASA Dark Target. *Algorithm Theoretical Basis Document: Appendices*. [Page at NASA](https://darktarget.gsfc.nasa.gov/atbd-appendices). Appendix A2.2. Return to [the claim](#theory-10.30.2-p9).

<a id="gupta"></a>
[6] P. Gupta, R. C. Levy, S. Mattoo, L. A. Remer and L. A. Munchak (2016). A surface reflectance scheme for retrieving aerosol optical depth over urban surfaces in MODIS Dark Target retrieval algorithm. *Atmospheric Measurement Techniques* 9, 3293–3308. [doi:10.5194/amt-9-3293-2016](https://doi.org/10.5194/amt-9-3293-2016). Eqs. 10–11, p. 3300. Comparison in prose, p. 3301. Table 3, p. 3302. §6 and Fig. 8, p. 3305. §7, pp. 3305–3306. The authors note that the stations may overlap with those used for the older land rule. Return to [the claim](#theory-10.30.2-p16) or [the claim](#theory-10.30.2-p17).

<a id="dt-diff"></a>
[7] NASA Dark Target (updated 2025). *Instrument Differences*. [Page at NASA](https://darktarget.gsfc.nasa.gov/products/viirs-modis/instrument-differences). Tables 1 and 2. We use it only for the two wavelengths and the two nominal cell sizes. Return to [the claim](#theory-10.30.2-p18) or [the claim](#theory-10.30.2-p19).

<a id="levy15"></a>
[8] R. C. Levy, L. A. Munchak, S. Mattoo, F. Patadia, L. A. Remer and R. E. Holz (2015). Towards a long-term global aerosol optical depth record: applying a consistent aerosol retrieval algorithm to MODIS and VIIRS-observed reflectance. *Atmospheric Measurement Techniques* 8, 4083–4110. [doi:10.5194/amt-8-4083-2015](https://doi.org/10.5194/amt-8-4083-2015). §3.4, pp. 4093–4094. Return to [the claim](#theory-10.30.2-p18).
