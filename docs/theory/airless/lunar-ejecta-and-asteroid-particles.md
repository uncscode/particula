---
theorySection: true
theorySymbols:
  π: local-circle-constant@theory-24.5.1-p6
  x: local-east@theory-24.5.1-p2
  y: local-north@theory-24.5.1-p2
  α: local-right-ascension@theory-24.5.1-p5
  δ: local-declination@theory-24.5.1-p5
  c: local-direction-cosine@theory-24.5.1-p5
  s: local-step@theory-24.5.1-p7
  m: local-middle@theory-24.5.1-p7
  g: local-increment@theory-24.5.1-p7
  S: local-squared-error@theory-24.5.1-p7
  p: local-geometric-albedo@theory-24.5.1-p15
  R: local-range@theory-24.5.1-p15
  F: local-flux@theory-24.5.1-p15
  D: local-diameter@theory-24.5.1-p15
  E: local-kinetic-energy@theory-24.5.1-p15
  v: local-speed@theory-24.5.1-p15
  V: local-magnitude@theory-24.5.1-p18
  r: local-solar-distance@theory-24.5.1-p18
  φ: local-phase-angle@theory-24.5.1-p18
  b: local-phase-slope@theory-24.5.1-p18
  M: local-body-mass@theory-24.5.2-p2
  A: local-body-radius@theory-24.5.2-p2
  G: local-gravity-constant@theory-24.5.2-p3
  w: local-inertial-speed@theory-24.5.2-p2
  u: local-ground-speed@theory-24.5.2-p7
  k: local-launch-cosine@theory-24.5.2-p7
  h: local-relative-speed@theory-24.5.2-p7
  Q: local-specific-energy@theory-24.5.2-p10
  L: local-angular-momentum@theory-24.5.2-p10
  d: local-radial-distance@theory-24.5.2-p10
  z: local-inverse-distance@theory-24.5.2-p11
  f: local-radial-function@theory-24.5.2-p11
description: Predict a particle’s fourth position near Bennu, then test whether matching tracks on the Moon and Bennu reveal what launched the rocks.
---

# 24.5 Comparing lunar ejecta with asteroid particles

<a id="theory-24.5"></a>
<a id="theory-24.5-fig1"></a>
![Two imagined camera views show a rock at four positions, once above the Moon's cratered horizon and once beside Bennu, a small rubbly asteroid. The four positions match exactly. Words between the views ask whether the cause was the same.](../../images/bennu-ejecta/toc.svg)

<a id="theory-24.5-p1"></a>
*Ejecta* is material thrown off a surface, from a fine grain to a boulder. The word does not say what threw it or whether it comes back. Imagine a rock flying away from the Moon and another flying away from Bennu, a small asteroid. We drew both views for a thought experiment and put the four marks in the same places in each. Did the same process launch both rocks? Make a guess and say what persuaded you.

<a id="theory-24.5-p2"></a>
Each mark records a direction from the camera at one moment. Suppose the camera stays still. Place a second rock on the same line of sight, twice as far away at every instant. Would it leave the same four marks? How fast must it move compared with the first rock?

<a id="theory-24.5-p3"></a>
We start with a real particle near Bennu. You will predict its fourth direction from three, then score your forecast. Next, you will launch a pebble at the same speed on both worlds and follow where it goes.

## Knowledge graph

<a id="theory-24.5-p6"></a>
The map gives away the answers to both experiments. To try them first, [start with the four images](#theory-24.5.1-p1) and return here afterward.

<a id="theory-24.5-fig2"></a>
<img src="../../images/bennu-ejecta/map.svg" width="274" alt="Two separate experiments. In the first, images give directions and brightness, but neither alone gives distance. From a fixed camera, a rock twice as far away at every moment lies on the same rays. Matching the images takes twice the speed and diameter, hence 32 times the kinetic energy, for the same sunlight, albedo, phase, scattering pattern and density. Size also depends on albedo and phase. At the same distance, brightness and phase, raising albedo from 0.04 to 0.30 cuts the diameter to 0.37 of its value. The speed is relative to the camera, and the speed at release is not known. In the second, we choose a throw of 0.15 meters per second from the equator of a smooth-sphere Bennu with gravity only. Seen from the ground, one pebble leaves with the spin and one against it, both at 45 degrees. In a view that does not turn, the one with the spin escapes. The one against it rises almost straight up and returns. On the Moon both return. Neither a track nor a fate tells us by itself what launched a rock. Engine exhaust drove the rocks in Apollo landing film. At Bennu, impact and cracking remain possible. Marks at the source could help separate them.">

<a id="theory-24.5-p4"></a>
The top dashed arrows show what the images leave open. Neither direction nor brightness alone gives distance. Trace each ray from the fixed camera through two rocks. The one twice as far away at every instant moves twice as fast. To look equally bright it also needs twice the diameter, provided the two rocks share the same sunlight and three other things. One is *albedo*, how well a surface reflects light. Another is *phase angle*, the angle between the Sun and the camera as seen from the rock. The third is *scattering pattern*, how strongly the rock sends light in each direction.

<a id="theory-24.5-p7"></a>
At equal density the farther rock has eight times the mass. *Kinetic energy*, the energy of motion, is half the mass times speed squared, so in the camera’s frame it is $8\times2^2=32$ times as large. The *albedo + phase* box changes one assumption. It keeps the original distance, brightness and phase angle, and raises the albedo from 0.04 to 0.30. The rock then needs only 37% of its original diameter.

<a id="theory-24.5-p5"></a>
The second experiment starts over. We choose the launch speed, 0.15 m/s relative to the ground at Bennu’s equator. In the left view a person on the ground sees both pebbles leave at 45°. The right view does not turn with Bennu. The forward throw escapes. The ground’s motion nearly cancels the sideways part of the backward throw, so that pebble rises almost straight up and returns. Repeat both throws at the Moon’s equator and both return. Two dashed arrows meet at the last box. One brings the track, the directions recorded over time. The other brings the outcome of the flight. Even together they leave the launch mechanism open. In [Apollo landing film](#theory-24.5.2-p23) we know, because the engine’s exhaust drove the rocks. At Bennu, a meteoroid impact and cracking as rock heats and cools are both still possible. Fresh marks where a burst began could help separate them.

<a id="theory-24.5.1"></a>
## 24.5.1 Projection and photometry

### Where will the speck go next?

<a id="theory-24.5.1-p1"></a>
On 11 August 2019 a camera orbiting the asteroid Bennu caught the same small particle in four images, about 12.5 minutes apart. Each image gives a *direction*, the point on the sky where the particle appeared. It does not give a distance. From the first three directions below, predict the fourth. Write it as a signed pair, with east and north positive, and note the rule you used. You will score it against the measurement.

| Image | Minutes | East, x | North, y |
| ---: | ---: | ---: | ---: |
| 1 | 0.0 | 0.000° | 0.000° |
| 2 | 12.5 | 2.921° | −0.810° |
| 3 | 25.0 | 5.682° | −1.696° |
| 4 | 37.5 | ? | ? |

<a id="theory-24.5.1-p2"></a>
The positions come from the mission's public table of detections [[1]](#detections "OSIRIS-REx detection table (2026) · object 16, track 1082, first four rows by mid-exposure time · Right ascension, declination and time of each image."). They are the first four images of object 16, track 1082, in order of mid-exposure time. We drew them on a flat map that touches the sky at the first position, with $x$ pointing east and $y$ north, and rounded to three decimals. Every result below starts from the rounded numbers.

<a id="theory-24.5.1-p3"></a>
Our rule says that the particle keeps drifting at a steady rate. Three points rarely lie exactly on one line, so we choose the line with the smallest sum of squared misses at the three images. This is a *least-squares* fit, made once for $x$ and once for $y$. The time steps are nearly equal, so we treat them as equal. The line then reaches image 4 at

<a id="theory-24.5.1-eq1"></a>
[Equation 24.5.1.1](#theory-24.5.1-eq1)

$$
\begin{aligned}
\hat x_4&=\frac{-2x_1+x_2+4x_3}{3},\\
\hat y_4&=\frac{-2y_1+y_2+4y_3}{3}.
\end{aligned}
$$

<a id="theory-24.5.1-p4"></a>
The small numbers count the images, and a hat marks a forecast. At the time of image 2 the line sits at the average of all three positions, 2.868° east, close to the measured 2.921° but not on it. Its change per image is half the difference between the first and last, and image 4 lies two changes farther on. Moving the first point east makes the line less steep and shifts the forecast west, which explains the minus sign on $x_1$. Put in the three positions and you get 8.550° east and −2.531° north.

<details class="theory-proof">
<summary>Show full derivation · Equations 24.5.1.2 to 24.5.1.4, from sky directions to the forecast weights</summary>

<a id="theory-24.5.1-p5"></a>
The mission table lists each direction as a right ascension $\alpha$ and a declination $\delta$, the sky's versions of longitude and latitude. Follow a direction from the camera until it meets the flat map that touches the sky at image 1. With $c$ for the cosine of the angle from image 1, the map position in degrees is

<a id="theory-24.5.1-eq2" tabindex="-1"></a>
[Equation 24.5.1.2](#theory-24.5.1-eq2)

$$
\begin{aligned}
c&=\sin\delta\sin\delta_1\\
&\quad+\cos\delta\cos\delta_1\cos(\alpha-\alpha_1),\\
x&=\frac{180}{\pi}\,\frac{\cos\delta\sin(\alpha-\alpha_1)}{c},\\
y&=\frac{180}{\pi}\,\frac{1}{c}\bigl[\sin\delta\cos\delta_1\\
&\quad-\cos\delta\sin\delta_1\cos(\alpha-\alpha_1)\bigr].
\end{aligned}
$$

<a id="theory-24.5.1-p6"></a>
This is the *gnomonic*, or tangent-plane, projection. Picture each direction as an arrow one unit long. Its forward part, along the line to image 1, is $c$. Its east and north parts are the two numerators. Dividing by $c$ stretches the arrow until it reaches a map one unit ahead, which works only if the arrow points forward, $c>0$. Here $\pi\approx3.142$, and the factor $180/\pi$ makes one map unit equal one degree at image 1. Near image 4 the map stretches distances by up to about 2%.

<a id="theory-24.5.1-p32"></a>
Try it on image 2. The table gives $(\alpha,\delta)=(351.69305°,-13.95989°)$ for image 1 and $(354.71085°,-14.75000°)$ for image 2 [[1]](#detections "OSIRIS-REx detection table (2026) · object 16, track 1082, first two rows by mid-exposure time · Right ascension and declination, rounded here to five decimals."). Then $c=0.998603$, and the east and north parts are 0.050911 and −0.014113. Divide each by $c$ and multiply by $180/\pi$. You recover (2.921°, −0.810°).

<a id="theory-24.5.1-p34"></a>
The projection also turns the path of anything in straight, steady motion past a steadily moving camera into a straight line. Even then, the steps can be unequal if the distance changes.

<a id="theory-24.5.1-p7"></a>
Now number the three equal time steps $s=-1,0,1$, which puts image 4 at $s=2$. Choose the middle value $m$ and the change per step $g$ that make the sum of squared misses $S$ as small as possible.

<a id="theory-24.5.1-eq3" tabindex="-1"></a>
[Equation 24.5.1.3](#theory-24.5.1-eq3) · Least squares for three points

$$
\begin{aligned}
S&=(x_1-m+g)^2+(x_2-m)^2\\
&\quad+(x_3-m-g)^2,\\
\frac{\partial S}{\partial m}&=0
\;\Rightarrow\; m=\frac{x_1+x_2+x_3}{3},\\
\frac{\partial S}{\partial g}&=0
\;\Rightarrow\; g=\frac{x_3-x_1}{2}.
\end{aligned}
$$

<a id="theory-24.5.1-p8"></a>
Step forward to image 4 by adding two changes to the middle value.

<a id="theory-24.5.1-eq4" tabindex="-1"></a>
[Equation 24.5.1.4](#theory-24.5.1-eq4) · The forecast weights

$$
\begin{aligned}
\hat x_4&=m+2g\\
&=\frac{x_1+x_2+x_3}{3}+(x_3-x_1)\\
&=\frac{-2x_1+x_2+4x_3}{3}.
\end{aligned}
$$

<a id="theory-24.5.1-p9"></a>
The same steps give $\hat y_4$. The weights add to one, so a particle that never moves is forecast to stay put. The actual gaps were 750.5, 749.3 and 751.2 seconds. We test that small difference [after the scoring](#theory-24.5.1-p35).

</details>

### Open the fourth image

<a id="theory-24.5.1-p10"></a>
The fourth position was (8.251°, −2.644°). Score your own pair first. Subtract the measured pair from it, keeping the signs. Square the two differences, add them and take the square root. If you repeated the last step, for example, you wrote (8.443°, −2.582°). The differences are 0.192° and 0.062°, so you missed by 0.202°.

<a id="theory-24.5.1-p29"></a>
Now compare. The fitted line missed by 0.319°. Forecast minus measurement is +0.299° in $x$ and +0.113° in $y$. To go from the forecast to the particle, reverse both signs. Guessing that the particle stays at image 3 misses by 2.738°. Repeating the last step beats the line here, but one point cannot show which rule works better on other tracks, and neither rule names a force. The script scores the line and the stay-put guess. [Figure 24.5.1.1](#theory-24.5.1-fig1) shows the line's miss.

```python
"""Forecast a Bennu particle's fourth image position from its first three."""

from math import dist

# Degrees east and north of the first direction, on a flat sky plane
given_positions = [(0.000, 0.000), (2.921, -0.810), (5.682, -1.696)]

# A least-squares line through three equally spaced images, one step ahead
line_weights = (-2 / 3, 1 / 3, 4 / 3)
forecast = tuple(
    sum(
        weight * value
        for weight, value in zip(line_weights, coordinates, strict=True)
    )
    for coordinates in zip(*given_positions, strict=True)
)
print(f"Forecast: {forecast[0]:.3f}° east, {forecast[1]:.3f}° north")

# Only now look at the withheld fourth position
withheld_position = (8.251, -2.644)
line_miss = dist(forecast, withheld_position)
stay_put_miss = dist(given_positions[-1], withheld_position)
print(f"Straight line misses by {line_miss:.2f}°")
print(f"Staying at image 3 misses by {stay_put_miss:.2f}°")
```

```text
Forecast: 8.550° east, -2.531° north
Straight line misses by 0.32°
Staying at image 3 misses by 2.74°
```

<a id="theory-24.5.1-fig1"></a>
<img src="../../images/bennu-ejecta/forecast.svg" width="340" alt="Three dots move east and south across a flat sky map. The dashed line fitted to them reaches an open diamond at 8.550 east and 2.531 south. In the enlarged view the measured square lies 0.299 degrees west and 0.113 degrees south of the diamond.">

[**Figure 24.5.1.1.**](#theory-24.5.1-fig1) A steady drift comes close to the fourth position. Dots mark the three images used for the fit, and the dashed line extends it to image 4. East is right and north is up. The open diamond marks the forecast. The blue square marks the measured position, 0.32° away on the map. It lies southwest of the diamond. A particle that only lagged would be northwest of it, on the dashed line.

<a id="theory-24.5.1-p35"></a>
Does equal spacing matter? The images came at 0, 750.5, 1,499.8 and 2,251.0 seconds. Fit each coordinate against the first three times, then read both lines at the fourth. The forecast moves to (8.554°, −2.533°) and the miss to 0.323°. Uneven steps do not explain it.

<a id="theory-24.5.1-p11"></a>
The table gives each coordinate an uncertainty below 0.01° [[1]](#detections "OSIRIS-REx detection table (2026) · object 16, track 1082, ra_sig and dec_sig columns · One-sigma uncertainties for the four rows."). Independent errors of 0.01° in every coordinate would blur the comparison by about 0.018° in each direction. The actual misses, 0.299° in $x$ and 0.113° in $y$, are far larger.

<a id="theory-24.5.1-p30"></a>
Did the particle fall behind, or did it leave the line? A particle that simply lagged on this southeast track would sit back along the line, northwest of the forecast. At the measured $x=8.251°$ the fitted line is at $y=-2.442°$. The particle was at $y=-2.644°$, about 0.20° farther south. It fell short and also left the line. These directions alone cannot say whether gravity was the reason, because two other effects can move the fourth point.

<a id="theory-24.5.1-p25"></a>
The first is perspective. A particle starts 10 m in front of a still camera. Between images it drifts 1 m east and 1 m farther away. Dividing eastward offset by forward depth gives 0, 1/11, 2/12 and 3/13. The steps shrink although nothing pushes on the particle. In steady motion, perspective can make a particle lag along a straight track but cannot carry it off the line. The second effect is the camera's own motion. Its curved path around Bennu can bend the track. Invent a particle 1 km ahead. If the camera sits 3.5 m north of where steady motion would have put it, the particle appears about 0.20° farther south.

<a id="theory-24.5.1-p12"></a>
Analysts had already linked the four detections into one track, partly because they moved smoothly across the sky [[2]](#trajectories "Chesley et al. (2020) · PDS PDF p. 4 · Tracks are linked by compatible motion and generally show nearly uniform straight motion on the sky."). That favors a straight-line forecast. The first image also carries the flag `is_saturated` = 1, which means that at least one pixel contributing to its light was more than 97% saturated [[1]](#detections "OSIRIS-REx detection label (2026) · det.xml, field 14, is_saturated · 1 marks a detection with at least one contributing pixel more than 97% saturated. Row 1 of our four has the value 1."). We use its position, and no brightness from August enters this page.

### Double the distance

<a id="theory-24.5.1-p13"></a>
Now imagine two particles in front of a camera that stays fixed. The first is 1 km away and moves at 0.07 m/s. The second is always twice as far away in the same direction and moves at 0.14 m/s along a parallel path. Which one is in the images?

<a id="theory-24.5.1-p14"></a>
The images cannot tell you. Double every position measured from the camera and each direction stays exactly the same. A forecast could be perfect for both. To break the tie you need something with a known scale, such as a second camera watching at the same moment or a known pull of gravity acting over a long enough path. If the camera moves, only motion measured from it doubles. The particle's speed past Bennu need not.

<a id="theory-24.5.1-p26"></a>
The whole path has to double. Suppose you know only that a rock is twice as far away at one moment and crosses the sky at the same rate. Its sideways speed is twice as large, but its speed toward or away from you is unknown. The energies cannot yet be compared.

### Can brightness settle it?

<a id="theory-24.5.1-p15"></a>
Perhaps the farther particle would look fainter. It would if both were the same size, but we do not know the size. For a sphere in sunlight, the light reaching the camera grows with the sphere's area and its *geometric albedo* $p$, its brightness when lit from directly behind the viewer compared with an ideal flat, white, matte disk of the same width. The light fades with the square of the range $R$, the distance from the camera to the particle. Fix the light received, $F$, and the distance from the Sun. Fix the phase angle, between the Sun and the camera as seen from the particle, and the scattering pattern, how strongly the particle sends light in each direction. The [scattering angle](../optics/phase-functions.md#theory-8.4.1-p2) starts from the incoming ray’s direction of travel. The phase angle starts from the direction back toward the Sun. Let $D$ be the diameter, $v$ the speed measured from the fixed camera and $E$ the kinetic energy at that speed. If every position grows in step with $R$, then

<a id="theory-24.5.1-eq5"></a>
[Equation 24.5.1.5](#theory-24.5.1-eq5)

$$
\begin{aligned}
F&\propto\frac{pD^2}{R^2}
\;\Rightarrow\; D\propto R\sqrt{\frac{F}{p}},\\
E&\propto D^3v^2\propto R^5\left(\frac{F}{p}\right)^{3/2}.
\end{aligned}
$$

<a id="theory-24.5.1-p16"></a>
The second line assumes a fixed density, so mass grows as $D^3$. It also uses $v\propto R$, which holds because the whole path is scaled about a fixed camera. So $E$ is energy in the camera's frame, not the energy of a launch from Bennu. Now double the distance at every moment. By what factor does the mass grow? The speed squared? Multiply them, then check the first row.

| Change, with the same images and brightness | Diameter | Speed | Energy |
| --- | ---: | ---: | ---: |
| Distance doubled | × 2 | × 2 | × 32 |
| Albedo 0.30 instead of 0.04 | × 0.365 | × 1 | × 0.049 |
| Both | × 0.730 | × 2 | × 1.56 |

<a id="theory-24.5.1-p17"></a>
Distance enters the energy five times over, three through size and two through speed. A brighter surface pushes the other way, because a smaller particle can then supply the same light. These albedos are test values. Bennu's surface averages 0.044 [[3]](#photometry "Hergenrother et al. (2020) · printed p. 15, §4.2 · Global mean albedo 0.044 ± 0.011."). For three of its particles, assuming spheres of 2 g/cm³ gave normal albedos of 0.05 to 0.3, while assuming 0.04 gave densities of 0.7 to 1.7 g/cm³ [[4]](#events "Lauretta et al. (2019) · PDF p. 5 · Normal albedo under an assumed density and density under an assumed normal albedo for particles 1 to 3."). Normal albedo describes a patch lit and viewed straight on, so these values show the tradeoff without fixing ours.

### Would the camera have seen it?

<a id="theory-24.5.1-p18"></a>
For [dust on a collecting plate](../grains/cosmic-dust.md#theory-22.1.2-p8), we asked which arrivals made it into the catalog. Here a particle must be bright enough for the camera to detect it, and albedo helps decide that. To see how much, leave the August track and take the viewing conditions of 6 January 2019, when a burst of particles was photographed. Place one invented sphere there, 2.5 mm across. Astronomers give brightness as a *magnitude* $V$, larger for a fainter object. It depends on the sphere's size and albedo, its distances from the Sun ($r$) and camera ($R$), and the phase angle $\varphi$. Each degree of phase adds $b$ magnitudes.

<a id="theory-24.5.1-eq6"></a>
[Equation 24.5.1.6](#theory-24.5.1-eq6)

$$
\begin{aligned}
V&=5\log_{10}\!\left(\frac{1329\ \text{km}}{D\sqrt p}\,
\frac{rR}{(1\ \text{au})^2}\right)\\
&\quad+b\,\varphi.
\end{aligned}
$$

<a id="theory-24.5.1-p33"></a>
Why 5, and why 1329 km? A hundred times less light is five magnitudes fainter, so dividing the light by any factor adds 2.5 times that factor's base-ten logarithm. The light grows as $D^2$ and falls as $r^2$ and as $R^2$. Bringing those squares out of the logarithm doubles 2.5 to 5. Doubling $R$ adds $5\log_{10}2\approx1.5$, and doubling $D$ removes it. The 1329 km sets the zero of the scale. In this formula a sphere that wide, with $p=1$, has $V=0$ when it is 1 au from both the Sun and the camera at zero phase.

<a id="theory-24.5.1-p19"></a>
The first term is the published size relation with both distances put back in [[3]](#photometry "Hergenrother et al. (2020) · printed p. 15, §4.2 · Diameter from absolute magnitude and albedo, with constant 1.329 × 10⁸ cm."). Bennu was $r=0.897$ au from the Sun, where 1 au is 149.6 million km, about the average distance between Earth and the Sun. The phase angle was $\varphi=92.6°$, and the camera was 1.66 km from Bennu's center [[3]](#photometry "Hergenrother et al. (2020) · printed p. 17, §4.3.1 · Sun distance, camera range and phase angle for 6 January."). We use that distance for $R$. A particle near the surface could be nearer or farther by about one [Bennu radius](#theory-24.5.2-p3), 0.24 km, which shifts $V$ by about 0.3. Among 15 particles whose fitted slopes were positive, the average was $b=0.013$ magnitudes per degree [[3]](#photometry "Hergenrother et al. (2020) · printed p. 13 and Table 1, p. 15 · Mean phase coefficient 0.013 ± 0.005."). Using one slope for every albedo is our simplification, since bright and dark surfaces need not dim with phase at the same rate.

<a id="theory-24.5.1-p20"></a>
In a five-second exposure, the camera's nominal limit was about $V=7.5$ [[3]](#photometry "Hergenrother et al. (2020) · printed p. 10, §3.2 · Limiting magnitude of a 5 s NavCam 1 image."). Take the dark sphere first, with $p=0.04$. Write its diameter in kilometers to match the 1329 km, and write $R$ in au to match $r$. The size part, the distance part and then the magnitude are

<a id="theory-24.5.1-eq7"></a>
[Equation 24.5.1.7](#theory-24.5.1-eq7)

$$
\begin{gathered}
\frac{1329}{2.5\times10^{-6}\sqrt{0.04}}=2.658\times10^{9},\\
0.897\times\frac{1.66}{149{,}600{,}000}\approx9.953\times10^{-9},\\
V\approx5\log_{10}(26.46)+0.013\times92.6\\
\approx8.32.
\end{gathered}
$$

<a id="theory-24.5.1-p31"></a>
Multiplying the first two factors before rounding gives about 26.46. Now change only the albedo to 0.30 and find $V$ yourself. Which sphere has $V\le7.5$?

| Albedo of the 2.5 mm sphere | Magnitude | Within the limit? |
| ---: | ---: | --- |
| 0.04 | 8.32 | No |
| 0.30 | 6.13 | Yes |

<a id="theory-24.5.1-p27"></a>
How small could each sphere be and still reach the limit? A sphere ten times wider is five magnitudes brighter, so the smallest diameter is $D_{\text{lim}}=D\times10^{(V-7.5)/5}$. Before rounding, the dark sphere has $V=8.316$, which is 0.816 too faint. It would have to be $2.5\ \text{mm}\times10^{0.816/5}=3.6$ mm across. The bright sphere could shrink to 1.3 mm.

<a id="theory-24.5.1-p21"></a>
The next table tests both answers. It moves the slope one standard deviation, 0.005 magnitudes per degree for those 15 particles [[3]](#photometry "Hergenrother et al. (2020) · printed p. 13 · Spread among the selected positive slopes."), either way. It also halves and doubles the distance. Each entry gives $V$, then whether it is within the limit.

| Distance $R$ | Slope $b$ (magnitudes per degree) | Albedo 0.04 | Albedo 0.30 |
| ---: | ---: | ---: | ---: |
| 1.66 km | 0.008 | 7.85, no | 5.67, yes |
| 1.66 km | 0.018 | 8.78, no | 6.59, yes |
| 0.83 km | 0.013 | 6.81, yes | 4.62, yes |
| 3.32 km | 0.013 | 9.82, no | 7.63, no |
| 3.32 km | 0.008 | 9.36, no | 7.17, yes |

<a id="theory-24.5.1-p28"></a>
At 1.66 km the slope changes neither answer. Halving the distance brings the dark sphere into view, and doubling it loses the bright one unless the slope is also shallow. These trial cases give no probability of detection.

<a id="theory-24.5.1-p22"></a>
Being bright enough does not guarantee being counted. The limit describes a sharp point of light, while a fast particle spreads its light along a streak. Others hide in Bennu's shadow, behind it or against its sunlit face. The authors did not correct their counts for such losses [[3]](#photometry "Hergenrother et al. (2020) · printed pp. 12–13, §3.7 · Observation biases, and the statement that the population has not been corrected."). So comparing counts at Bennu and the Moon would not tell us which releases more.

<a id="theory-24.5.1-p23"></a>
> Three images can forecast a fourth and still leave distance, size and energy open. Ask which of them was measured and which was assumed. Then ask which particles were too faint or too fast to be counted at all.

<a id="theory-24.5.1-p24"></a>
To follow the August particle in space we would need its distance at each exposure and the camera's motion. Without them, none of its motion carries into the next experiment. There we choose the speed and direction at release, relative to the ground. Would the same launch end the same way on both worlds?

<a id="theory-24.5.2"></a>
## 24.5.2 Gravity, rotation and escape

### Throw one pebble on two worlds

<a id="theory-24.5.2-p1"></a>
Stand on Bennu's equator and throw a pebble at 0.15 m/s, 15 centimeters each second. Aim 45° above the horizon. Throw one pebble the way the ground is turning and a second one the opposite way. Then repeat both throws on the Moon. Which of the four come back?

<a id="theory-24.5.2-p2"></a>
Start with the [escape test for a spherical Moon](regolith-and-ballistic-motion.md#theory-24.1.2-p22). There we could ignore rotation. On Bennu we need to keep track of the moving ground. Treat each world as a smooth, uniform sphere of mass $M$ and radius $A$ with no air, and let gravity be the only force after release. The camera's $v$ no longer applies. Let $w$ be the pebble's speed at release, measured from the center of the world along axes that do not turn. A pebble thrown upward from the surface never returns if $w$ is at least the *escape speed*,

<a id="theory-24.5.2-eq1"></a>
[Equation 24.5.2.1](#theory-24.5.2-eq1)

$$
w_{\text{esc}}=\sqrt{\frac{2GM}{A}},
$$

<a id="theory-24.5.2-p3"></a>
where $G$ is the gravitational constant. Bennu has $GM=4.8904$ m³/s² [[5]](#bennu-constants "JPL Small-Body Database, 101955 Bennu · physical parameters GM and rot_per · Mass times G, and rotation period.") and an average radius of 242.22 m [[6]](#bennu-shape "Daly et al. (2020) · table comparing terrain models, average radius · 242.22 ± 0.15 m."), which gives 0.201 m/s. The Moon has $GM=4.9028\times10^{12}$ m³/s² and a radius of 1,737.4 km [[7]](#moon-constants "JPL Planetary Satellite Physical Parameters · Moon row, DE440 · GM and mean radius."), which gives 2,376 m/s. Our throw of 0.15 m/s is slower than both. So do all four come back?

### Add the moving ground

<a id="theory-24.5.2-p4"></a>
One does not. We compare speeds in this center-based, nonrotating view, called an *inertial frame*. We gave the pebble's speed relative to the ground, and the ground is already moving. Its speed is the equatorial circumference divided by the rotation period. Bennu turns once in 4.296061 hours [[5]](#bennu-constants "JPL Small-Body Database, 101955 Bennu · physical parameters GM and rot_per · Mass times G, and rotation period."), so its equator travels at 0.098 m/s, almost half the escape speed. The Moon turns once in 655.72 hours [[8]](#moon-spin "NASA NSSDCA Moon Fact Sheet · sidereal rotation period · 655.720 hours."). Its equator moves at 4.62 m/s, only 0.2% of escape speed.

<a id="theory-24.5.2-p5"></a>
Split the throw into two parts. At 45°, 0.106 m/s points up and 0.106 m/s points along the ground. Spin changes only the part along the ground. With the spin on Bennu, the pebble moves along at $0.098+0.106=0.204$ m/s. Against it the two nearly cancel, leaving 0.008 m/s backward. Combine each with the upward part using Pythagoras. The table rounds only at the end. The table compares total inertial speed with escape speed, both in m/s.

| Throw | Speed | Escape | Fate |
| --- | ---: | ---: | --- |
| Bennu, with spin | 0.230 | 0.201 | Leaves |
| Bennu, against spin | 0.106 | 0.201 | Returns |
| Moon, with spin | 4.73 | 2,376 | Returns |
| Moon, against spin | 4.52 | 2,376 | Returns |

<a id="theory-24.5.2-p6"></a>
On this model Bennu, turning around changes the pebble's fate. Thrown against the spin, it climbs 94 m and falls back, by [Equation 24.5.2.5](#theory-24.5.2-eq5) in the derivation below. The usual estimate, upward speed squared over twice the surface gravity, gives only 67 m because it holds gravity constant. At 94 m, gravity on this small sphere has weakened to 52% of its surface value. On the Moon it rises about 3.5 mm whichever way it is thrown. Gravity barely changes over that height, and the lunar ground moves far below escape speed. A real pebble might not clear the grains around it.

<a id="theory-24.5.2-p7"></a>
The same rule works for any upward throw. Let $h$ be the launch speed relative to the ground. It is not a height. Let $u$ be the speed of the ground where you stand and $k$ the cosine of the angle between the throw and the ground's motion. The inertial speed $w$ follows from

<a id="theory-24.5.2-eq2"></a>
[Equation 24.5.2.2](#theory-24.5.2-eq2)

$$
w^2=h^2+u^2+2uhk.
$$

<a id="theory-24.5.2-p8"></a>
For our 45° throws $k$ is $1/\sqrt{2}$ with the spin and $-1/\sqrt{2}$ against it. A throw straight up has $k=0$, but the pebble keeps the ground's sideways motion. From Bennu's equator at 0.15 m/s that gives $w=0.179$ m/s, so it returns. Now try 0.10 m/s at 45° with Bennu's spin. Does the pebble still leave?

<a id="theory-24.5.2-p9"></a>
It returns, because $w$ is only 0.183 m/s. For a 45° throw at the equator of this sphere, the cutoff is about 0.119 m/s with the spin and 0.258 m/s against it. Between the two cutoffs, knowing how fast the pebble left the ground is not enough. You also need to know which way it went.

<a id="theory-24.5.2-p32"></a>
You need to know where it started, too. The ground's speed falls with the cosine of the latitude. At 60° latitude $u$ is half as large, so our first throw, 0.15 m/s at 45° with the spin, has $w=0.188$ m/s and returns. On this sphere its fate changes at a latitude of about 49.0°. These cutoffs belong to a smooth sphere of Bennu's average radius, not to a particular place on the uneven asteroid.

<details class="theory-proof">
<summary>Show full derivation · Equations 24.5.2.3 to 24.5.2.6, why a pebble falls back or leaves for good</summary>

<a id="theory-24.5.2-p10"></a>
Start with energy. Per kilogram of pebble, the sum of kinetic and gravitational energy, $Q$, stays constant in the inertial frame. The angular momentum per kilogram, $L$, also stays constant. It equals the distance from the center times the sideways velocity, with a sign for the direction around the center. For a throw along the equator we count motion with the spin as positive. Split the speed at distance $d$ into an outward part $\dot d$ and a sideways part $L/d$.

<a id="theory-24.5.2-eq3" tabindex="-1"></a>
[Equation 24.5.2.3](#theory-24.5.2-eq3) · Energy along the path

$$
\begin{aligned}
Q&=\tfrac12w^2-\frac{GM}{A},\\
\tfrac12\dot d^2&=Q+\frac{GM}{d}-\frac{L^2}{2d^2}.
\end{aligned}
$$

<a id="theory-24.5.2-p11"></a>
Write $z=1/d$. The right side becomes a function of $z$ alone.

<a id="theory-24.5.2-eq4" tabindex="-1"></a>
[Equation 24.5.2.4](#theory-24.5.2-eq4) · Outward motion as a function of inverse distance

$$
f(z)=Q+GM\,z-\tfrac12L^2z^2.
$$

<a id="theory-24.5.2-p12"></a>
The pebble leaves the surface moving outward, so $f(1/A)>0$. As it climbs, $z$ falls from $1/A$ toward 0, and $f(0)=Q$. The graph of $f$ is a straight line or bends downward, so it lies on or above the straight line joining those two ends.

<a id="theory-24.5.2-p13"></a>
If $Q\ge0$, then $f$ stays positive for every $z$ between 0 and $1/A$. The outward motion never stops and the pebble leaves. Setting $Q=0$ gives [Equation 24.5.2.1](#theory-24.5.2-eq1). If $Q<0$, then $f$ crosses zero exactly once on the way out. The pebble stops climbing there. On the way down it has the same speed at each height, so it meets the surface again. A smooth sphere with gravity alone allows no third fate for a pebble thrown upward from the ground.

<a id="theory-24.5.2-p14"></a>
When $Q<0$, the turning point, where $f=0$, is at

<a id="theory-24.5.2-eq5" tabindex="-1"></a>
[Equation 24.5.2.5](#theory-24.5.2-eq5)

$$
d_{\max}=\frac{GM+\sqrt{(GM)^2+2QL^2}}{-2Q}.
$$

<a id="theory-24.5.2-p15"></a>
Return to the equator and the 0.15 m/s throw against the spin, where $k=-1/\sqrt2$. The full rotation period of 4.296061 hours gives $u=0.098405$ m/s. Along the ground the throw contributes $hk=-0.106066$ m/s, so the sideways velocity is $u+hk=-0.007661$ m/s. Multiply by the radius to get $L=242.22\times(-0.007661)=-1.856$ m²/s. The minus sign means the pebble drifts slightly backward. Its energy is $Q=-0.014536$ m²/s². Together they give $d_{\max}=336.09$ m, which is 94 m above the surface. The sign of $Q$ alone decides whether a pebble leaves. How high a returning one climbs depends on $L$ as well.

<a id="theory-24.5.2-p39"></a>
For any other heading, use the whole sideways velocity, including the part across the spin. Throw due north at 45°, then straight up. Both have $k=0$ and $w=0.179$ m/s, so both return. The first moves sideways at $\sqrt{0.0984^2+0.1061^2}=0.145$ m/s, the second at only 0.098 m/s. They climb 808 m and 890 m.

<a id="theory-24.5.2-p35"></a>
For the launch speed needed to escape, measured relative to the ground, set $w=w_{\text{esc}}$ in [Equation 24.5.2.2](#theory-24.5.2-eq2) and keep the positive root. This holds here because $u<w_{\text{esc}}$.

<a id="theory-24.5.2-eq6" tabindex="-1"></a>
[Equation 24.5.2.6](#theory-24.5.2-eq6) · Launch speed needed relative to the ground

$$
h_{\text{esc}}=-uk+\sqrt{w_{\text{esc}}^2-u^2(1-k^2)}.
$$

<a id="theory-24.5.2-p16"></a>
With $k=\pm1/\sqrt{2}$ and the equator's $u$ this gives 0.11893 and 0.25810 m/s, the rounded cutoffs used above. Test the second against $w_{\text{esc}}=0.200947$ m/s. Keep $k$ exact, because rounding it to −0.71 would reverse the last result below. Thrown against the spin at 0.2580 m/s, the pebble has $w=0.200855$ m/s and returns. At 0.2582 m/s it has $w=0.201043$ m/s and leaves. If the ground did not move, $u=0$ and direction would drop out.

</details>

### Compare the model with tracked particles

<a id="theory-24.5.2-p17"></a>
Our upward throws either escape or land on their first pass. Did the tracked particles do the same? The spacecraft team fitted 390 paths near Bennu between December 2018 and September 2019, set aside 77 as unreliable and kept 313. Of these, 204 fell back before completing an orbit, 46 escaped and 63 circled Bennu more than once [[2]](#trajectories "Chesley et al. (2020) · §§5–5.1, Arizona PDF pp. 13–16, including 77 exclusions · 313 fitted particles, split 204, 63 and 46."). That is 65%, 15% and 20%.

<a id="theory-24.5.2-p18"></a>
Our surface throws cannot explain those 63 paths. A bound pebble with no sideways motion goes straight up and back. Any other bound path under inverse-square gravity is part of an ellipse with the world’s center at one focus. Our pebble starts at the surface moving up, so the part of the ellipse just behind it lies underground. It lands before it can complete the loop. A satellite released high above the surface can clear the ground all the way around.

<a id="theory-24.5.2-p33"></a>
So at least one assumption of our surface throw fails for them. In the view that does not turn, a pebble's *angular momentum* per kilogram is its distance from the center times its sideways speed. Our sphere's gravity pulls straight toward the center, so it cannot change that product. Sunlight can. Unless it pushes straight toward or away from the center, it exerts a torque, a twist about that center. The right push on part of the path can lift the lowest point above the ground before the particle comes back around [[2]](#trajectories "Chesley et al. (2020) · §5.1, Arizona PDF p. 14 · No multirevolution paths around a sphere. Solar radiation pressure can raise the low point."). Other pushes can lower it.

<a id="theory-24.5.2-p41"></a>
Sunlight also makes size matter again. Gravity gives every pebble at one place the same acceleration. The push of sunlight grows with a sphere's area, while mass grows with its volume. At the same distance from the Sun, and with the same density and optical properties, a sphere half as wide gets twice the acceleration from sunlight. The size, density and albedo that the images left open therefore affect the path too. Our gravity-only model does not forecast these percentages.

<a id="theory-24.5.2-p19"></a>
Nor do the percentages describe everything that left Bennu. Fast particles were gone before the camera could collect enough images. Slow ones landed too soon, and small ones were too faint. The catalog favors particles that stayed within a few kilometers of Bennu for at least a few hours. Their estimated diameters, each for a sphere of the same volume, ran from 2.2 to 61 mm [[2]](#trajectories "Chesley et al. (2020) · Figure 13 and §6, Arizona PDF p. 30 for selection · Equivalent-volume diameters and tracking bias."). Keep the word *tracked* whenever you quote the 65%.

### What does a path say about its cause?

<a id="theory-24.5.2-p20"></a>
The equations ask where the pebble started, how fast it moved and which way it went. Nothing in them asks what gave it that speed. In this model, two processes that release a pebble from the same place with the same velocity give it the same path. A path can rule out a process that could never supply that start. It cannot by itself choose among the rest.

<a id="theory-24.5.2-p21"></a>
Bennu's spin shows how ruling out works. Spin alone could release particles at no more than about 0.10 m/s, along the direction of rotation. The team saw particles moving against the rotation and others escaping, so spin was not the whole story [[4]](#events "Lauretta et al. (2019) · PDF p. 6, Rotational disruption · Maximum speed and direction from spin alone, and the paths observed."). Three possibilities remain for the largest bursts.

<a id="theory-24.5.2-p43"></a>
**Meteoroid impacts** can supply enough energy. In a model with weak, porous ground they favor late afternoon, when the three largest events occurred [[9]](#impacts "Bottke et al. (2020) · abstract · Impact energy, two-week cadence near perihelion and local time.").

<a id="theory-24.5.2-p44"></a>
**Cracking as rock heats and cools** also favors late afternoon. Modeled speeds reach about 2 m/s [[10]](#thermal "Molaro et al. (2020) · abstract · Exfoliation speeds and timing."). For the burst on 6 January, the highest speed estimated from two images was 3.3 m/s [[4]](#events "Lauretta et al. (2019) · PDF p. 4 and Table 1, PDF p. 9 · 6 January event, speeds from two images.").

<a id="theory-24.5.2-p45"></a>
**Water loss from heated minerals** was another possibility the discovery team considered [[4]](#events "Lauretta et al. (2019) · PDF pp. 8–9 · Three viable candidates for the primary mechanism."). The 2020 collection of papers included no dedicated study of it [[11]](#overview "Hergenrother et al. (2020) · abstract · Mechanisms studied and not studied.").

<a id="theory-24.5.2-p36"></a>
Does 3.3 m/s rule out cracking? And how did two images give a speed when four gave none for the August particle? The team used the pattern of the whole burst, any trails and possible starting points on Bennu's surface [[4]](#events "Lauretta et al. (2019) · PDF p. 4 · Particle patterns and trails give two possible surface sources per event. 6 January is the least constrained of the three largest."). A surface at a known distance can supply the scale that directions lack. Even so, this was the least constrained of the three largest events. Nor is 2 m/s an established ceiling for all cracking. The gap makes cracking harder to fit without excluding it.

<a id="theory-24.5.2-p22"></a>
Some smaller events could be particles bouncing after landing [[11]](#overview "Hergenrother et al. (2020) · abstract · Ricochet is consistent with observations."). Late afternoon fits both meteoroid impacts and thermal cracking. Activity that fades away from the Sun would not settle it either. Both models also expect more events when Bennu is closer to the Sun [[9]](#impacts "Bottke et al. (2020) · abstract · Fewer events expected farther from the Sun.") [[10]](#thermal "Molaro et al. (2020) · abstract · More frequent and energetic events expected near perihelion.").

<a id="theory-24.5.2-p34"></a>
Impact and cracking both remain. A path can still shift the odds between them. Imagine that the two occur equally often. Of 100 of each, suppose 80 impacts and 10 cracking events launch particles in our speed range. If the camera catches the same share of each within that range, a burst seen there favors impact 8 to 1. If it catches only 5 of those 80 impacts but all 10 cracking events, the same burst favors cracking 2 to 1. These numbers are invented. We have no measured launch or detection rates to use for Bennu here.

### Return to the matching tracks

<a id="theory-24.5.2-p23"></a>
The matching tracks in the opening were invented. A real film from the Moon can test the idea behind them. Apollo descent films caught rocks moving across the ground. Analysts followed some of them, estimated at 4–10 cm in diameter, through several frames and put their speeds at 11–30 m/s [[12]](#apollo "Metzger et al. (2011) · §4.4, ¶47 · Rocks followed between frames of Apollo descent film, with estimated sizes and speeds."). What launched them?

<a id="theory-24.5.2-p24"></a>
The lander did. Gas from its descent engine drove the rocks along [[12]](#apollo "Metzger et al. (2011) · §4.4, ¶¶46–47 · Plume model and rocks driven by the descent engine's exhaust in Apollo film."). The rocks were already moving when tracked, so those speeds cannot stand in for the speed at release.

<a id="theory-24.5.2-p25"></a>
What about lunar dust launched without a rocket? The Lunar Dust Experiment, LDEX, orbited the Moon and recorded grains striking its target. It counted grains larger than about 0.3 µm in radius. That is 0.6 µm in diameter, the measure used for the other particles here. The grains formed a cloud moving at typical speeds of hundreds of meters per second. The authors attribute that cloud to small meteoroids hitting the Moon [[13]](#ldex "Horányi et al. (2015) · p. 324 for the cause and size threshold, p. 325 for characteristic speeds · Impact detections from lunar orbit."). Each grain gave a pulse of charge and left no track to follow.

<a id="theory-24.5.2-p26"></a>
The Apollo film follows moving rocks, as at Bennu, but its cause was an engine. [LDEX counted impacts](ladee-impact-optical-limits.md#theory-24.3.1-p7) and saw no tracks, yet its cloud may share a cause with Bennu's particles, since impacts remain a candidate there [[9]](#impacts "Bottke et al. (2020) · abstract · Bennu's events could come from the same kinds of impacts that made the lunar cloud."). The instruments chose different sizes, speeds and places, so their counts cannot tell us which world throws off more material. We found no film that follows natural, centimeter-size lunar ejecta from frame to frame, though one may exist.

### Look where the pebble began

<a id="theory-24.5.2-p27"></a>
We propose looking at the ground as well as the sky. First, trace one burst back to a small patch. For two of Bennu's events, fitted paths fixed the latitude to within 0.4° [[4]](#events "Lauretta et al. (2019) · Table 1, PDF p. 9 · Latitude of the 19 January and 11 February sources, ±0.30° and ±0.37° at 3σ."). On our sphere that places the source within 2 m north or south of the estimate, assuming one source per burst. We also need its east–west position.

<a id="theory-24.5.2-p37"></a>
Next, ask what a new mark there might look like. For a meteoroid that hits with 7,000 J of kinetic energy, one model predicts a crater 14–16 cm wide in weak soil but a shallow scar only 6–7 cm wide in solid rock [[9]](#impacts "Bottke et al. (2020) · §5.1.2 · Crater diameters for generic soil and rock."). The mark depends on the ground as well as the impact. We would start with 1 cm per pixel, about six pixels across the smaller scar. Even then its shape could be hard to tell.

<a id="theory-24.5.2-p28"></a>
Set the rules before opening the later photographs. An unrelated meteoroid could have struck the patch between the two visits, so choose nearby patches as controls. Match soil with soil and rock with rock. Photograph source and control patches over the same interval, with the same pixel size and similar lighting. Record the area searched on each material and write down what each mark will count for. Then compare the images from before and after.

| New mark at the source | What it would favor |
| --- | --- |
| A fresh bowl-shaped crater | Impact, if such craters are rarer per square meter in controls on the same material |
| A missing sheet or shallow scar on rock | Undecided. An impact can break off a thin layer too. |
| No change that the images can resolve | No decision |

<a id="theory-24.5.2-p40"></a>
Why match the material? Suppose that no burst came from an impact. Over the interval, unrelated impacts leave 10 visible bowls in every 100 m² of soil and 1 in every 100 m² of rock. We invented these rates. Search 100 m² where bursts began, 80% of it soil, and 100 m² nearby, only 20% of it soil. How many bowls do you expect in each?

<a id="theory-24.5.2-p42"></a>
At the sources you expect $80\times0.10+20\times0.01=8.2$ bowls, and nearby $20\times0.10+80\times0.01=2.8$. The sources have almost three times as many, though no impact caused a burst. Within each material the expected rates per square meter are equal, though actual counts can fluctuate. If the controls lack one of the materials, that comparison stays undecided.

<a id="theory-24.5.2-p38"></a>
Even a real excess would leave a question. An impact might knock loose a sheet that heat had already cracked. Repeat the comparison for many bursts under the same rules, and report the patches never imaged.

<a id="theory-24.5.2-p29"></a>
Can similar tracks tell us that the same process launched the rocks? No. A track gives directions. Add distance and camera motion to estimate speed. Add gravity, spin and sunlight to work out where the rock goes. The cause needs evidence of its own. If you skipped [the map](#theory-24.5-fig2), try explaining it now.

<a id="theory-24.5.2-p30"></a>
> When two films look alike, ask what each camera measured and what had to be assumed to get a speed, a size and a fate. Then ask which observation would have come out differently if the cause were different.

<a id="theory-24.5.2-p31"></a>
Try that on [dust in a room](lunar-surface-to-cabin-air.md#theory-24.4.1-p2). Two bright specks drift the same way through a sunbeam. One was shaken from a blanket and the other rose from a shoe. Drag from the air soon wipes out a fine speck's launch speed, so their shared motion tells you about the air that carries them now. Near Bennu there is almost no air, and a rock's launch keeps shaping its path. Neither path names what started the motion. For that, look at the blanket and the shoe.

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="detections"></a>
[1] S. R. Chesley, A. S. French, A. B. Davis and others (2026). OSIRIS-REx detection parameters for particles ejected from Bennu, version 1.0. NASA Planetary Data System, `urn:nasa:pds:orex.derived_gravity:data:det::1.0`. [Data table](https://sbnarchive.psi.edu/pds4/orex/orex.derived_gravity_v1.1/data/det.csv) and [label](https://sbnarchive.psi.edu/pds4/orex/orex.derived_gravity_v1.1/data/det.xml). First released as [doi:10.6084/m9.figshare.11328398.v2](https://doi.org/10.6084/m9.figshare.11328398.v2). We use object 16, track 1082, the first four rows ordered by `mid_det_et` (field 5). The first of them has `is_saturated` (field 14) equal to 1. The label defines both fields.
Return to [24.5.1 ¶2](#theory-24.5.1-p2), [24.5.1 ¶32](#theory-24.5.1-p32), [24.5.1 ¶11](#theory-24.5.1-p11), [24.5.1 ¶12](#theory-24.5.1-p12).

<a id="trajectories"></a>
[2] S. R. Chesley, A. S. French, A. B. Davis and others (2020). Trajectory estimation for particles observed in the vicinity of (101955) Bennu. *Journal of Geophysical Research: Planets* 125, e2019JE006363. [doi:10.1029/2019JE006363](https://doi.org/10.1029/2019JE006363). [Archived copy](https://sbnarchive.psi.edu/pds4/orex/orex.derived_gravity_v1.1/document/chesley_et_al_2020.pdf), with [how tracks were linked, PDF p. 4](https://sbnarchive.psi.edu/pds4/orex/orex.derived_gravity_v1.1/document/chesley_et_al_2020.pdf#page=4). [University of Arizona copy](https://repository.arizona.edu/server/api/core/bitstreams/eef72903-f43e-4075-8feb-f586ec7a4564/content), cited by PDF page, which is the printed page plus one. Exclusions, p. 13. Orbital types, pp. 14–16. Selection, p. 30.
Return to [24.5.1 ¶12](#theory-24.5.1-p12), [24.5.2 ¶17](#theory-24.5.2-p17), [24.5.2 ¶33](#theory-24.5.2-p33), [24.5.2 ¶19](#theory-24.5.2-p19).

<a id="photometry"></a>
[3] C. W. Hergenrother, C. Maleszewski, J.-Y. Li and others (2020). Photometry of particles ejected from active asteroid (101955) Bennu. *Journal of Geophysical Research: Planets* 125, e2020JE006381. [doi:10.1029/2020JE006381](https://doi.org/10.1029/2020JE006381). [Archived copy](https://sbnarchive.psi.edu/pds4/orex/orex.derived_gravity_v1.1/document/hergenrother_et_al_2020.pdf), with [the camera limit, p. 10](https://sbnarchive.psi.edu/pds4/orex/orex.derived_gravity_v1.1/document/hergenrother_et_al_2020.pdf#page=10), [observation biases, p. 12](https://sbnarchive.psi.edu/pds4/orex/orex.derived_gravity_v1.1/document/hergenrother_et_al_2020.pdf#page=12), [the average phase slope, p. 13](https://sbnarchive.psi.edu/pds4/orex/orex.derived_gravity_v1.1/document/hergenrother_et_al_2020.pdf#page=13), [size and phase, p. 15](https://sbnarchive.psi.edu/pds4/orex/orex.derived_gravity_v1.1/document/hergenrother_et_al_2020.pdf#page=15) and [the 6 January geometry, p. 17](https://sbnarchive.psi.edu/pds4/orex/orex.derived_gravity_v1.1/document/hergenrother_et_al_2020.pdf#page=17). Its printed and PDF page numbers match.
Return to [24.5.1 ¶17](#theory-24.5.1-p17), [24.5.1 ¶19](#theory-24.5.1-p19), [24.5.1 ¶20](#theory-24.5.1-p20), [24.5.1 ¶21](#theory-24.5.1-p21), [24.5.1 ¶22](#theory-24.5.1-p22).

<a id="events"></a>
[4] D. S. Lauretta, C. W. Hergenrother and others (2019). Episodes of particle ejection from the surface of the active asteroid (101955) Bennu. *Science* 366, eaay3544. [doi:10.1126/science.aay3544](https://doi.org/10.1126/science.aay3544). [NASA copy](https://ntrs.nasa.gov/api/citations/20200000021/downloads/20200000021.pdf), with [inferred albedos, PDF p. 5](https://ntrs.nasa.gov/api/citations/20200000021/downloads/20200000021.pdf#page=5).
Return to [24.5.1 ¶17](#theory-24.5.1-p17), [24.5.2 ¶21](#theory-24.5.2-p21), [24.5.2 ¶44](#theory-24.5.2-p44), [24.5.2 ¶45](#theory-24.5.2-p45), [24.5.2 ¶36](#theory-24.5.2-p36), [24.5.2 ¶27](#theory-24.5.2-p27).

<a id="bennu-constants"></a>
[5] NASA Jet Propulsion Laboratory. *Small-Body Database*, 101955 Bennu (1999 RQ36), physical parameters. [API record](https://ssd-api.jpl.nasa.gov/sbdb.api?sstr=101955&phys-par=1), read 27 December 2026. $GM=4.8904\pm0.0009$ m³/s² and rotation period $4.296061\pm0.000002$ h. The escape speeds, ground speeds, fates and heights are our calculations.
Return to [24.5.2 ¶3](#theory-24.5.2-p3), [24.5.2 ¶4](#theory-24.5.2-p4).

<a id="bennu-shape"></a>
[6] M. G. Daly, O. S. Barnouin, J. A. Seabrook and others (2020). Hemispherical differences in the shape and topography of asteroid (101955) Bennu. *Science Advances* 6, eabd3649. [doi:10.1126/sciadv.abd3649](https://doi.org/10.1126/sciadv.abd3649). [Open full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7544500/), table comparing the previous and laser-altimeter terrain models.
Return to [24.5.2 ¶3](#theory-24.5.2-p3).

<a id="moon-constants"></a>
[7] NASA Jet Propulsion Laboratory. *Planetary Satellite Physical Parameters*, Moon, from DE440. [Table](https://ssd.jpl.nasa.gov/sats/phys_par/), read 27 December 2026.
Return to [24.5.2 ¶3](#theory-24.5.2-p3).

<a id="moon-spin"></a>
[8] NASA Space Science Data Coordinated Archive. *Moon Fact Sheet*. [Table](https://nssdc.gsfc.nasa.gov/planetary/factsheet/moonfact.html), read 27 December 2026.
Return to [24.5.2 ¶4](#theory-24.5.2-p4).

<a id="impacts"></a>
[9] W. F. Bottke, A. V. Moorhead, H. C. Connolly and others (2020). Meteoroid impacts as a source of Bennu's particle ejection events. *Journal of Geophysical Research: Planets* 125, e2019JE006282. [doi:10.1029/2019JE006282](https://doi.org/10.1029/2019JE006282). [Open full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7507787/), abstract and §5.1.2.
Return to [24.5.2 ¶43](#theory-24.5.2-p43), [24.5.2 ¶22](#theory-24.5.2-p22), [24.5.2 ¶26](#theory-24.5.2-p26), [24.5.2 ¶37](#theory-24.5.2-p37).

<a id="thermal"></a>
[10] J. L. Molaro, C. W. Hergenrother, S. R. Chesley and others (2020). Thermal fatigue as a driving mechanism for activity on asteroid Bennu. *Journal of Geophysical Research: Planets* 125, e2019JE006325. [doi:10.1029/2019JE006325](https://doi.org/10.1029/2019JE006325). [Open full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7507781/), abstract and §5, Observational Constraints on Ejection Events.
Return to [24.5.2 ¶44](#theory-24.5.2-p44), [24.5.2 ¶22](#theory-24.5.2-p22).

<a id="overview"></a>
[11] C. W. Hergenrother, C. D. Adam, S. R. Chesley and D. S. Lauretta (2020). Introduction to the special issue: Exploration of the activity of asteroid (101955) Bennu. *Journal of Geophysical Research: Planets* 125, e2020JE006549. [doi:10.1029/2020JE006549](https://doi.org/10.1029/2020JE006549). [Open full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7540007/), abstract.
Return to [24.5.2 ¶45](#theory-24.5.2-p45), [24.5.2 ¶22](#theory-24.5.2-p22).

<a id="apollo"></a>
[12] P. T. Metzger, J. Smith and J. E. Lane (2011). Phenomenology of soil erosion due to rocket exhaust on the Moon and the Mauna Kea lunar test site. *Journal of Geophysical Research* 116, E06005. [doi:10.1029/2010JE003745](https://doi.org/10.1029/2010JE003745). [Full text](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2010JE003745), §4.4, paragraphs 46–47.
Return to [24.5.2 ¶23](#theory-24.5.2-p23), [24.5.2 ¶24](#theory-24.5.2-p24).

<a id="ldex"></a>
[13] M. Horányi, J. R. Szalay, S. Kempf and others (2015). A permanent, asymmetric dust cloud around the Moon. *Nature* 522, 324–326. [doi:10.1038/nature14479](https://doi.org/10.1038/nature14479). [Author-hosted copy](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/15_horanyi_a.pdf), with [cause and threshold, p. 324](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/15_horanyi_a.pdf#page=1) and [speeds, p. 325](https://spacephysics.princeton.edu/sites/g/files/toruqf1376/files/media/15_horanyi_a.pdf#page=2).
Return to [24.5.2 ¶25](#theory-24.5.2-p25).
