---
theorySection: true
theorySymbols:
  H: local-orthonormal-columns@theory-10.31.2-p19
  B: local-upper-triangular-factor@theory-10.31.2-p19
  W: local-scaled-weights@theory-10.31.2-p19
  T: local-rotation-matrix@theory-10.31.1-p27
  r: local-pair-of-residuals@theory-10.31.1-p27
  d: local-systematic-change-in-readings@theory-10.31.2-p23
  μ: local-cosine-of-zenith-angle@theory-10.31.2-p4
  V: local-circular-polarization@theory-10.31.1-p15
  π: local-circle-constant@theory-10.31.1-p25
  ε: local-measurement-error@theory-10.31.2-p14
  χ: local-study-specific-misfit@theory-10.31.2-p38
  s: local-surface-reflectance@theory-10.31.2-p3
  a: local-intensity-per-optical-depth@theory-10.31.2-p3
  b: local-polarized-signal-per-optical-depth@theory-10.31.2-p3
  τ: local-aerosol-optical-depth@theory-10.31.2-p3
  y: local-reading@theory-10.31.2-p9
  x: local-vector-of-unknowns@theory-10.31.2-p9
  K: local-response-matrix@theory-10.31.2-p9
  C: local-error-covariance@theory-10.31.2-p10
  σ: local-standard-deviation@theory-10.31.2-p11
  δ: local-one-for-the-same-reading@theory-10.31.2-p11
  g: local-shared-brightness-error@theory-10.31.2-p11
  p: local-false-polarization@theory-10.31.2-p11
  z: local-intensity-in-polarized-rows@theory-10.31.2-p11
  i: local-reading-index@theory-10.31.2-p10
  j: local-second-reading-index@theory-10.31.2-p10
  J: local-weighted-misfit@theory-10.31.2-p12
  L: local-covariance-root@theory-10.31.2-p15
  A: local-scaled-response@theory-10.31.2-p15
  u: local-scaled-readings@theory-10.31.2-p15
  G: local-fit-matrix@theory-10.31.2-p16
  S: local-state-covariance@theory-10.31.2-p17
  D: local-gap-in-standard-errors@theory-10.31.2-p27
  Θ: local-scattering-angle@theory-10.31.1-p2
  θ: local-angle-from-vertical@theory-10.31.1-p2
  α: local-relative-azimuth@theory-10.31.1-p2
  k: local-direction-of-travel@theory-10.31.1-p3
  R: local-analyzer-reading@theory-10.31.1-p9
  I: local-total-stokes-reflectance@theory-10.31.1-p10
  Q: local-stokes-difference@theory-10.31.1-p10
  U: local-diagonal-stokes-difference@theory-10.31.1-p10
  ξ: local-analyzer-angle@theory-10.31.1-p9
  E: local-electric-field-component@theory-10.31.1-p12
  ψ: local-turn-of-the-axes@theory-10.31.1-p17
  P: local-degree-of-linear-polarization@theory-10.31.1-p24
description: Look at two matching scenes from the side, find out which new views tell them apart, and use an analyzer to measure light with a sign and a direction.
---

# 10.31 Multiangle imaging and polarimetry

<a id="theory-10.31"></a>
<a id="theory-10.31-fig1"></a>
![Two scenes on one scale. Scene A has haze over matte ground of red reflectance 0.050. Scene C has clear air over matte ground of 0.070. Seen straight down, both read 0.070. Seen at 45° from vertical on the far side, away from the Sun, A reads 0.115 and C still reads 0.070.](../../images/multiangle-polarimetry/toc.svg)

<a id="theory-10.31-p1"></a>
[Section 10.30](satellite-radiometers.md) ended with a tie. In scene A, haze hangs over ground that reflects 0.050 of the red light. In scene C, clear air lies over brighter ground that reflects 0.070. Looking straight down, the satellite reads a [reflectance](satellite-radiometers.md#theory-10.30.1-eq1) of 0.070 in both scenes. That number compares the brightness seen from space with what perfectly white matte ground would give under the same Sun with no air. Would they still match from the side?

<a id="theory-10.31-p2"></a>
Look from 45° off vertical, on the side away from the Sun, and A reads 0.115 while C stays at 0.070. Tilt by the same 45° toward the Sun's side and A reads 0.071, so the tie nearly returns. A second view helps only if it looks in a useful direction. The result also rests on an assumption. C stays at 0.070 because we made its ground matte, equally bright in every direction. Ground under clear air that brightened to 0.115 in that one direction would match A again.

<a id="theory-10.31-p3"></a>
In A the haze has an optical depth of 0.176, a measure of how much the direct beam weakens. About 84% of a vertical beam gets through without scattering or absorption. What else can we measure besides brightness? Light has an electric field that vibrates across the ray, and scattering can favor one direction of vibration. A polarimeter measures that preference by comparing readings through a polarizing filter. We write $I$ for total brightness and $Q$ for the filter reading at 0° minus the reading at 90°. Its sign depends on where we put zero. If a model matches the readings, could it still be wrong about the ground or the particles?

## Knowledge graph

<a id="theory-10.31-fig2"></a>
<img src="../../images/multiangle-polarimetry/graph.svg" width="440" alt="Map of seven linked ideas from three separate invented examples. New view, example 1: straight down, red reflectances of A and C are both 0.070. At a slant A reads 0.115 and C stays 0.070, if the ground is matte. Each view can supply its own signed Q. Signed Q, example 2: turning the axes changes Q from −0.014 to 0 for the same light and adds nothing new. Adding measured Q to I narrows the error bar in this fit. The focal idea, example 3, is that a small error bar can still miss. The fit assumes the wrong refractive index for the fine haze. For total optical depth, intensity alone gives 0.164 ± 0.055, a wide range that holds the true 0.150. Intensity and Q give 0.123 ± 0.008, a narrow range that misses it. Assumptions about the particles and sea surface shift the answer. The fifth ocean view withheld from the fit has differences of +0.0011 in I (+1.8 standard errors) and −0.0003 in Q (−0.3 standard errors) for the joint fit, both below the two-error warning threshold. A separate Sun photometer gives 0.150 ± 0.010, so the fit is 0.027 low (−2.2 combined standard errors), triggering a warning. The column test cannot resolve height." />

<a id="theory-10.31-p4"></a>
Start at **New view**. The bars compare looking straight down with looking 45° off vertical on the far side from the Sun. Moving the satellite collects light that left the scene in a different direction. Now look at **Signed Q**. Both dials show the same beam. Turning the axes changes the number we report, but only another measurement can give us new information.

<a id="theory-10.31-p5"></a>
**A small error bar can still miss.** In the ocean example a fit adjusts the surface and the particles together to match the readings. Adding measured $Q$ narrows the uncertainty in optical depth from 0.055 to 0.008. But check the **Assumptions**. With the wrong particles, the fit misses the truth by more than three times that smaller uncertainty. The **Withheld view** tests whether the fit predicts light from another direction. Here it raises no warning. The map gives each difference in standard errors (SE). The **Column** check compares the total with a separate Sun photometer and catches the error. The last box, **Height unknown**, shows what neither check can tell us.

<a id="theory-10.31.1"></a>
## 10.31.1 Angular sampling and Stokes conventions

### Which new view helps?

<a id="theory-10.31.1-p1"></a>
Keep the haze, the ground and the Sun of [Section 10.30](satellite-radiometers.md#theory-10.30.1-p4), and move only the satellite. The Sun is about 53.1° from vertical. We use the exact cosine, 0.6, throughout. The angle that matters to a particle is the one through which it turns the sunlight. That is the scattering angle. It is 0° for light that carries straight on and 180° for light sent back toward the Sun.

<a id="theory-10.31.1-p2"></a>
Let $\Theta$ be the scattering angle for light scattered once. Let $\theta$ be the angle of the view from vertical and $\theta_0$ the angle of the Sun from vertical. The relative azimuth $\alpha$ is the compass angle between the direction from the ground to the Sun and the direction from the ground to the satellite. At $\alpha=0$ the satellite is on the Sun's side, and at 180° it is on the opposite side. Then

<a id="theory-10.31.1-eq1"></a>
[Equation 10.31.1.1](#theory-10.31.1-eq1)

$$
\cos\Theta=-\cos\theta\cos\theta_0-\sin\theta\sin\theta_0\cos\alpha .
$$

<details class="theory-proof">
<summary>Show full derivation · The angle between two directions of travel</summary>

<a id="theory-10.31.1-p3"></a>
Write each direction of travel as a unit vector. The first component points along the ground toward the Sun's side, the second along the ground at right angles to it, and the third points up. Sunlight travels along $\mathbf k_0$, down and away from the Sun. The light we collect travels along $\mathbf k$, up to the satellite. The cosine of the angle between two unit vectors is their dot product.

<a id="theory-10.31.1-eq2" tabindex="-1"></a>
[Equation 10.31.1.2](#theory-10.31.1-eq2) · two directions and their product

$$
\begin{aligned}
\mathbf k_0&=(-\sin\theta_0,\;0,\;-\cos\theta_0),\\
\mathbf k&=(\sin\theta\cos\alpha,\;\sin\theta\sin\alpha,\;\cos\theta),\\
\cos\Theta&=\mathbf k_0\cdot\mathbf k
\end{aligned}
$$

<a id="theory-10.31.1-p4"></a>
Multiply matching components and add them to recover [Equation 10.31.1.1](#theory-10.31.1-eq1). Two cases check the signs. Straight down, $\theta=0$ and $\Theta=180°-\theta_0=126.9°$. With the satellite in line with the Sun, $\theta=\theta_0$ and $\alpha=0$, so $\cos\Theta=-1$ and the light comes straight back.

</details>

| View from vertical | Relative azimuth | $\Theta$ | A, haze | C, clear | A − C |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0°, straight down | any | 126.9° | 0.0700 | 0.0700 | 0.0000 |
| 45°, Sun's side | 0° | 171.9° | 0.0713 | 0.0700 | 0.0013 |
| 45°, across | 90° | 115.1° | 0.0848 | 0.0700 | 0.0148 |
| 45°, far side | 180° | 81.9° | 0.1149 | 0.0700 | 0.0449 |

<a id="theory-10.31.1-p5"></a>
The three slanted views share the same tilt, so light crosses the same slant depth of haze on its way out. They differ only in azimuth. Our haze scatters more light forward than back, so A brightens as $\Theta$ falls. A second view at azimuth 0° adds almost nothing, and one at 180° separates the scenes by 0.045. So report the scattering angles beside the number of views. The reflectances include every order of scattering, but $\Theta$ describes only light scattered once.

<a id="theory-10.31.1-p6"></a>
To repeat the table, open the [first program in Section 10.30](satellite-radiometers.md#theory-10.30.1-p31) and make three changes.

1. Change the first line of the function to `def red_reflectance(optical_depth, ground_red, zenith=0.0, azimuth=0.0):`.
2. In its call to `optics.solve_shortwave`, replace `view_zenith_deg=0.0` with `view_zenith_deg=zenith, relative_azimuth_deg=azimuth`.
3. At the end add `depth = retrieve(0.070, 0.050)`, then print `red_reflectance(depth, 0.050, 45.0, 180.0)` for A and `red_reflectance(0.0, 0.070, 45.0, 180.0)` for C.

<a id="theory-10.31.1-p7"></a>
The search for the depth still looks straight down, so A and C start from the same tie. You should get 0.1149 and 0.0700. This calculation follows brightness only. It says nothing about polarization, and the next example is separate from A and C.

### What does an analyzer add?

<a id="theory-10.31.1-p8"></a>
Stay on one ray and put an analyzer in front of the detector. An ideal linear analyzer is a filter that passes only the part of the electric field along its own axis. To describe its angle we need two axes at right angles to each other and to the ray. Call them parallel and perpendicular. The names refer to a chosen plane that contains the ray. [Section 8.4](../optics/phase-functions.md#theory-8.4.4) used the scattering plane, which holds the sunbeam and the ray. A data file may use another plane, such as the vertical plane through the ray, so look it up. Straight down, there is no unique vertical plane through the ray. For exact forward or backward scattering there is no unique scattering plane either. In either case specify a reference direction.

<a id="theory-10.31.1-p9"></a>
Let $R(\xi)$ be the reading with the analyzer axis at an angle $\xi$ from the parallel axis. We count $\xi$ as positive **from the parallel axis toward the perpendicular axis**. Words such as clockwise are not enough, because they reverse when you look along the ray from the other end. In the axes of Bohren and Huffman, which Particula follows, a positive turn is counterclockwise when you look the way the light travels [[1]](#bh "Bohren & Huffman (1983) · p. 51, Fig. 2.16, and p. 61, §3.2 · The turn from the parallel toward the perpendicular axis, and the perpendicular axis crossed with the parallel axis giving the direction of travel.").

<a id="theory-10.31.1-p10"></a>
Four settings give three numbers, the Stokes parameters $I$, $Q$ and $U$ [[1]](#bh "Bohren & Huffman (1983) · pp. 48–49, Eq. 2.80 · Stokes parameters from readings through polarizers at 0°, 90° and ±45°."). $I$ is the total. $Q$ compares the two axes, and $U$ compares the two diagonals between them.

<a id="theory-10.31.1-eq3"></a>
[Equation 10.31.1.3](#theory-10.31.1-eq3)

$$
\begin{aligned}
I&=R(0°)+R(90°),\\
Q&=R(0°)-R(90°),\\
U&=R(45°)-R(-45°).
\end{aligned}
$$

<a id="theory-10.31.1-p11"></a>
We scale every reading as a reflectance, by [the same factor as before](satellite-radiometers.md#theory-10.30.1-eq1), so none of the three has a unit. $I$ cannot be negative. $Q$ and $U$ can, and a negative $Q$ means that more light vibrates along the perpendicular axis than along the parallel one. At any other setting the analyzer reads [[1]](#bh "Bohren & Huffman (1983) · p. 54, unnumbered line after Eq. 2.87 · Irradiance passed by an ideal linear polarizer at an angle to the parallel axis.")

<a id="theory-10.31.1-eq4"></a>
[Equation 10.31.1.4](#theory-10.31.1-eq4)

$$
R(\xi)=\tfrac12\left(I+Q\cos2\xi+U\sin2\xi\right).
$$

<details class="theory-proof">
<summary>Show full derivation · From the field to the reading</summary>

<a id="theory-10.31.1-p12"></a>
Let $E_\parallel$ and $E_\perp$ be the complex amplitudes of the field along the two axes. Angle brackets mean an average over many vibrations. Leave out the constant that turns a squared field into a reflectance. The analyzer passes the part of the field along its axis, and the detector records the average of its square.

<a id="theory-10.31.1-eq5" tabindex="-1"></a>
[Equation 10.31.1.5](#theory-10.31.1-eq5) · what passes at the angle ξ

$$
\begin{aligned}
R(\xi)&=\left\langle\left|E_\parallel\cos\xi+E_\perp\sin\xi\right|^2\right\rangle\\
&=\langle|E_\parallel|^2\rangle\cos^2\xi+\langle|E_\perp|^2\rangle\sin^2\xi\\
&\quad+2\operatorname{Re}\langle E_\parallel E_\perp^*\rangle\sin\xi\cos\xi
\end{aligned}
$$

<a id="theory-10.31.1-p13"></a>
Set $\xi$ to 0° and 90° to get $\langle|E_\parallel|^2\rangle=(I+Q)/2$ and $\langle|E_\perp|^2\rangle=(I-Q)/2$. Set it to ±45° and subtract to get $U=2\operatorname{Re}\langle E_\parallel E_\perp^*\rangle$. Put these back and use $\cos^2\xi-\sin^2\xi=\cos2\xi$ and $2\sin\xi\cos\xi=\sin2\xi$ to reach [Equation 10.31.1.4](#theory-10.31.1-eq4). The angle is doubled because an analyzer turned by 180° is the same analyzer.

</details>

<a id="theory-10.31.1-p14"></a>
Take an invented beam with $I=0.070$, $Q=-0.014$ and $U=0$. Its total equals the reading of scenes A and C, but we chose its polarization freely. Equation 10.31.1.4 gives 0.028 at 0°, 0.042 at 90° and 0.035 on both diagonals. Each pair adds up to 0.070, which is a useful check on real data too. If the sums differ by more than their errors, the settings disagree about the same light.

<a id="theory-10.31.1-p15"></a>
Now suppose the instrument has only two analyzers at right angles, and they were mounted at +45° and −45°. Both read 0.035. Is the light unpolarized? No. That pair measures $U$, which is zero here, and it cannot see $Q$. Three settings 60° apart would be enough to find all three numbers. No linear analyzer alone can find the fourth Stokes parameter, $V$, which describes circular polarization. We set it to zero.

### Turn the axes and keep the light

<a id="theory-10.31.1-p16"></a>
In [Figure 10.31.1.1](#theory-10.31.1-fig1), compare the bars first. They are the same on both dials, because the light is the same. Only the axes have turned. Each dial measures 0° and 90° from its own axes, so on the right the diagonal bars have become the pair that gives $Q$.

<a id="theory-10.31.1-fig1"></a>
<img src="../../images/multiangle-polarimetry/analyzer.svg" width="440" alt="Two dials show the same four bars, seen looking the way the light travels: 0.028 horizontal, 0.042 vertical and 0.035 on each diagonal. With 0° horizontal, Q is −0.014 and U is 0. With the axes turned +45°, counterclockwise, the vertical bar lies at +45° and the horizontal bar at −45°, so Q′ is 0 and U′ is 0.042 − 0.028 = +0.014. The total 0.070 and the degree of linear polarization 0.20 stay the same. Two sketches below contrast turning the axes around one beam with moving the satellite to collect other light." />

[Figure 10.31.1.1](#theory-10.31.1-fig1) · One invented beam described with two sets of axes. Look along the direction the light travels. The length of a bar is the light an ideal analyzer passes at that angle. The angles 0° and 90° belong to each dial's own axes. Turning the axes changes $Q$ and $U$ and leaves the bars alone. Moving the satellite collects other light, which has to be measured again.

<a id="theory-10.31.1-p17"></a>
Turn both axes by an angle $\psi$, positive from parallel toward perpendicular. In the new axes [[1]](#bh "Bohren & Huffman (1983) · p. 51, Eq. 2.83 and Fig. 2.16 · Stokes parameters after a rotation of the reference axes.") [[2]](#mishchenko "Mishchenko et al. (2000) · p. 26, Eq. A25 · The same rotation, counted anticlockwise when looking in the direction of propagation.")

<a id="theory-10.31.1-eq6"></a>
[Equation 10.31.1.6](#theory-10.31.1-eq6)

$$
\begin{aligned}
Q'&=Q\cos2\psi+U\sin2\psi,\\
U'&=-Q\sin2\psi+U\cos2\psi.
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · Read the same dial from new axes</summary>

<a id="theory-10.31.1-p18"></a>
The light has not changed, so neither has the reading at any fixed position of the analyzer. A position at an angle $\xi$ from the new parallel axis lies at $\psi+\xi$ from the old one. Apply [Equation 10.31.1.3](#theory-10.31.1-eq3) in the new axes and read each value from [Equation 10.31.1.4](#theory-10.31.1-eq4) in the old ones.

<a id="theory-10.31.1-eq7" tabindex="-1"></a>
[Equation 10.31.1.7](#theory-10.31.1-eq7) · the new differences from the old readings

$$
\begin{aligned}
Q'&=R(\psi)-R(\psi+90°)\\
&=Q\cos2\psi+U\sin2\psi,\\
U'&=R(\psi+45°)-R(\psi-45°)\\
&=-Q\sin2\psi+U\cos2\psi
\end{aligned}
$$

<a id="theory-10.31.1-p19"></a>
The first result uses $\cos(2\psi+180°)=-\cos2\psi$, and the same for the sine. The second uses $\cos(2\psi\pm90°)=\mp\sin2\psi$ and $\sin(2\psi\pm90°)=\pm\cos2\psi$. The new total is $R(\psi)+R(\psi+90°)=I$. Square and add the two lines, and $Q'^2+U'^2=Q^2+U^2$. Turning the light by $\psi$ and keeping the axes would reverse the sign of $\psi$, so always say which one turned.

</details>

<a id="theory-10.31.1-p20"></a>
Particula does this step with `optics.rotate_stokes`. It takes $I$, $Q$, $U$ and $V$ in that order and an angle in radians. The program turns the axes of our beam and prints the readings along the new axes too.

```python
import numpy as np
from particula import optics

beam = np.array([0.070, -0.014, 0.0, 0.0])  # I, Q, U, V as reflectances

print("turn   at 0  at 90       Q       U  degree")
for turn_degrees in (0, 45, -45, 90):
    turned = optics.rotate_stokes(beam, np.deg2rad(turn_degrees))
    total, stokes_q, stokes_u, _ = np.round(turned, 12) + 0.0  # no -0
    along_parallel = (total + stokes_q) / 2
    along_perpendicular = (total - stokes_q) / 2
    degree = np.hypot(stokes_q, stokes_u) / total
    print(
        f"{turn_degrees:+4d}  {along_parallel:.3f}  {along_perpendicular:.3f}"
        f"  {stokes_q:+.3f}  {stokes_u:+.3f}    {degree:.2f}"
    )
```

It prints:

```text
turn   at 0  at 90       Q       U  degree
  +0  0.028  0.042  -0.014  +0.000    0.20
 +45  0.035  0.035  +0.000  +0.014    0.20
 -45  0.035  0.035  +0.000  -0.014    0.20
 +90  0.042  0.028  +0.014  +0.000    0.20
```

<a id="theory-10.31.1-p21"></a>
In the last row the sign of $Q$ has flipped although nothing happened to the light. The two axes traded places. Now start from the second row, with `beam = np.array([0.070, 0.0, 0.014, 0.0])`. Which turn brings back the first row? It is −45°, because it undoes the turn. No turn could bring back a degree that had changed.

<a id="theory-10.31.1-p22"></a>
A change of plane can even reverse the sign. In our 45° view at azimuth 90°, a single scattering of unpolarized sunlight by an ideal electric dipole gives $Q/I=-0.695$ in the scattering plane and $+0.390$ in the vertical plane through the view. Fitting one number to the other could make a change of axes look like a change of particles.

<details class="theory-proof">
<summary>Show full derivation · How the plane reverses the sign</summary>

In the scattering plane the parallel and perpendicular intensities are proportional to $\cos^2\Theta$ and 1. Here $\cos^2\Theta=0.18$, so $Q/I=(0.18-1)/(0.18+1)=-0.695$ and $U=0$. Project the incoming ray and the vertical onto the plane normal to the outgoing ray. Before projection their dot product is $-0.6$. Subtract the product of their components along the outgoing ray, $(-0.6/\sqrt{2})(1/\sqrt{2})$, to get $-0.3$. The squared lengths after projection are $1-0.18$ and $1-0.5$. The angle $\psi$ between the projected directions therefore satisfies

<a id="theory-10.31.1-eq9" tabindex="-1"></a>
[Equation 10.31.1.9](#theory-10.31.1-eq9) · the angle between the two planes

$$
\cos^2\psi=\frac{(-0.3)^2}{0.82\times0.5}=\frac{0.18}{0.82}.
$$

Now apply [Equation 10.31.1.6](#theory-10.31.1-eq6). Multiply $-0.695$ by $2(0.18/0.82)-1$ to get $+0.390$. The rest appears in $U$. Its magnitude divided by $I$ is $\sqrt{0.695^2-0.390^2}\simeq0.575$, with the sign set by the direction of the turn.

</details>

### Why keep the signs?

<a id="theory-10.31.1-p23"></a>
You could avoid the axes altogether. Turning them never changes $I$ or $Q^2+U^2$, so neither does it change the degree of linear polarization [[1]](#bh "Bohren & Huffman (1983) · p. 51, text after Eq. 2.83, p. 53, definition after Eq. 2.85, and p. 54, unnumbered line after Eq. 2.88 · Quantities unchanged by rotation, and the degree of linear polarization."),

<a id="theory-10.31.1-eq8"></a>
[Equation 10.31.1.8](#theory-10.31.1-eq8)

$$
P_{\mathrm{lin}}=\frac{\sqrt{Q^2+U^2}}{I}.
$$

<a id="theory-10.31.1-p24"></a>
$P_{\mathrm{lin}}$ is the linearly polarized share of the light, from 0 to 1 for a physical beam with $I>0$. For our beam it is 0.20 in every row above. That makes it a safe first comparison between two data sets whose axes you do not trust. The price is the direction. A beam with the same $I$ and $U$ but $Q=+0.014$ has the same degree as ours, yet one vibrates mostly along the parallel axis and the other mostly across it.

<a id="theory-10.31.1-p25"></a>
That lost sign can describe the particles. Take one sphere 1000 nm wide with a refractive index of 1.5, in light of 550 nm. At the scattering angles of our three slanted views, 81.870°, 115.104° and 171.870°, $Q/I$ in the scattering plane is +0.025, −0.300 and +0.340. The degree gives 0.025, 0.300 and 0.340. A model that predicts +0.300 at the middle view would pass on the degree and fail on $Q$. Use `optics.get_mie_coefficients(1.5, np.pi * 1000 / 550)`, pass those coefficients and the angles in radians to `optics.get_scattering_amplitudes`, then pass both amplitudes in order to `optics.get_mueller_matrix`. For unpolarized sunlight take `m[:, 1, 0] / m[:, 0, 0]`, where `m` is the resulting array of three matrices.

<a id="theory-10.31.1-p26"></a>
Averaging loses more. Mix equal amounts of our beam and the one with $Q=+0.014$. The mixture has $Q=0$ and a degree of zero, while the average of the two degrees is still 0.20. For the degree of the mixed beam, bring $Q$ and $U$ to shared axes, average $I$, $Q$ and $U$ with the same weights, and take the degree last. Noise also matters. In unpolarized light, random errors push $Q$ and $U$ both ways and average out, but a degree can never be negative. With independent Gaussian errors of 0.005 in $Q/I$ and in $U/I$, the length of the two-component error has a Rayleigh distribution with mean $0.005\sqrt{\pi/2}$, about 0.006.

<a id="theory-10.31.1-p27"></a>
The errors have axes too. Their covariance lists the variances of $Q$ and $U$ and how far the two errors move together, and it must be turned along with the data. Suppose $Q$ misses a model by 0.006 with an error of 0.010, and $U$ misses by −0.002 with an error of 0.003, independently. The misfit, the sum of the squared ratios, is $0.36+0.44=0.80$. Write the pair of residuals as $r$ and their two-by-two covariance as $C_r$. The weighted misfit is $r^{\top}C_r^{-1}r$. Let $T$ be the rotation given by the coefficients in [Equation 10.31.1.6](#theory-10.31.1-eq6). For a turn of 22.5°, use $r'=Tr$ and $C'_r=TC_rT^{\top}$. The rotations cancel in the product and the misfit stays at 0.80. Turn the residuals but keep the old weights and it becomes 3.64. A correct change of axes can never improve or spoil a fit. If yours does, check the covariance and the sign of the turn.

> A new view collects other light. Turning the axes describes the same light again. Keep $I$, $Q$ and $U$ with their signs, their axes and their covariance, and use the degree as a check.

<a id="theory-10.31.1-p28"></a>
We can now compare a model with each view in the same terms. But the surface is still unknown, and it need not be matte or leave light unpolarized. What change in the sea surface could hide a change in haze? In the next example we choose directions where $U$ vanishes and ask what $Q$ alone adds.

<a id="theory-10.31.2"></a>
## 10.31.2 Joint surface and aerosol inference

### Which change of haze could the surface hide?

<a id="theory-10.31.2-p1"></a>
We now have signed readings at several angles. To turn them into haze, we must fit the surface and the particles together. Before fitting, ask what could go wrong. Is there a change of haze that a change of surface would hide? Compare [how to choose a channel that separates two fits](../climate/inverse-problems.md#theory-9.7.2-p27) before taking another view.

<a id="theory-10.31.2-p2"></a>
Take a new invented scene, separate from scenes A and C and from the beam in the analyzer example. Thin haze lies over a dark ocean, seen at 865 nm with the Sun 60° from vertical. All five views lie in the vertical plane that contains the Sun. Four are used in the fit, at 45°, 30° and 15° from vertical on the Sun's side and straight down. The fifth looks 15° from vertical on the side away from the Sun ($\alpha=180^\circ$), toward the mirror reflection called glint. We set it aside for a later test. Use the plane containing the Sun and the vertical as the reference for all five views, including straight down. It is also the scattering plane. With unpolarized sunlight, spheres and single scattering, $U=0$, so each view gives two readings, $I$ and $Q$.

<a id="theory-10.31.2-p3"></a>
Let $s$ be the reflectance of the surface, assumed flat in angle and unpolarized. Let $\tau_{\mathrm{fine}}$ and $\tau_{\mathrm{coarse}}$ be the optical depths of small and large particles. For this exercise we add light scattered once to undimmed surface light. This linear approximation lets us study the fit but understates the brightness here. In the fifth view a fuller calculation adds about a quarter of the predicted haze signal. We check its limits below. Set $s=0.010$, $\tau_{\mathrm{fine}}=0.100$ and $\tau_{\mathrm{coarse}}=0.050$. At each view,

<a id="theory-10.31.2-eq1"></a>
[Equation 10.31.2.1](#theory-10.31.2-eq1)

$$
\begin{aligned}
I&=s+a_{\mathrm{fine}}\,\tau_{\mathrm{fine}}+a_{\mathrm{coarse}}\,\tau_{\mathrm{coarse}},\\
Q&=b_{\mathrm{fine}}\,\tau_{\mathrm{fine}}+b_{\mathrm{coarse}}\,\tau_{\mathrm{coarse}}.
\end{aligned}
$$

<a id="theory-10.31.2-p4"></a>
Here $a$ and $b$ are the brightness and the signed polarized signal added per unit of optical depth. They have no unit, and they depend on the kind of particle. The single-scattering albedo is the fraction of light removed from the direct beam that scatters instead of being absorbed. Each coefficient is that fraction times the first entry ($a$) or second entry ($b$) in the first column of the scattering matrix, divided by $4\mu_0\mu$, where $\mu_0$ and $\mu$ are the cosines of the Sun and view angles from vertical. The matrix is scaled so that its brightness element averages 1 over all directions. Both kinds here are spheres with a lognormal spread of number. The fine ones have a number median radius of 0.10 µm, a geometric standard deviation of 1.6 and a refractive index of 1.45. For the coarse ones the values are 0.60 µm, 2.0 and 1.40, with radii cut off at 20 µm. Particula's Mie functions gave the values below. We used 16,000 logarithmically spaced radii for the coarse particles to resolve narrow peaks in the scattering. We rounded them and use the rounded table as the model, so you need nothing else to repeat the example.

| View | 45° | 30° | 15° | Nadir (0°) | 15° withheld |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scattering angle | 165° | 150° | 135° | 120° | 105° |
| $a_{\mathrm{fine}}$ | 0.179 | 0.132 | 0.111 | 0.110 | 0.138 |
| $b_{\mathrm{fine}}$ | 0.000 | −0.010 | −0.029 | −0.055 | −0.090 |
| $a_{\mathrm{coarse}}$ | 0.308 | 0.159 | 0.059 | 0.043 | 0.052 |
| $b_{\mathrm{coarse}}$ | −0.030 | −0.023 | +0.007 | +0.004 | +0.003 |

<a id="theory-10.31.2-p5"></a>
Try a trade by hand. Add 0.050 of fine haze, remove 0.014 of coarse haze and darken the surface by 0.005. Straight down, $I$ changes by $0.050\times0.110-0.014\times0.043-0.005=-0.0001$. The change in $Q$ is $0.050\times(-0.055)-0.014\times0.004=-0.0028$. Repeat this at the other views.

| Change at the fitted views | 45° | 30° | 15° | 0° |
| --- | ---: | ---: | ---: | ---: |
| $I$ | −0.0004 | −0.0006 | −0.0003 | −0.0001 |
| $Q$ | +0.0004 | −0.0002 | −0.0015 | −0.0028 |

<a id="theory-10.31.2-p6"></a>
The total optical depth has risen by 0.036. Suppose each reading has random noise of 0.0005. The four changes in brightness are then about as small as the noise, and brightness alone would hardly notice the trade. Straight down, $Q$ moves by more than five times the noise. It responds to the fine haze, and a surface assumed to be unpolarized cannot cancel it. That assumption matters, and we shall break it below.

### Weigh the readings by their errors

<a id="theory-10.31.2-p7"></a>
Random noise is not the only error. If the instrument's calibration is wrong by 3%, every reading is too bright or too dark together. Such an error is shared. A fit that treats it as many separate errors gives the wrong weight to the differences between views.

<a id="theory-10.31.2-p8"></a>
We invent three errors. Every reading has its own random noise of 0.0005. One brightness error of 3% is shared by all readings, $I$ and $Q$ alike. One false polarization, 0.5% of $I$, is shared by all the $Q$ readings. Each is one standard deviation, and none is taken from a real instrument. We treat the three sources as independent of one another.

<a id="theory-10.31.2-p9"></a>
Stack the readings in a list $y$, first every $I$ and then every $Q$. Put the three unknowns in $x=(s,\tau_{\mathrm{fine}},\tau_{\mathrm{coarse}})$. [Equation 10.31.2.1](#theory-10.31.2-eq1) then becomes $y=Kx$ plus error. The columns of $K$ are the readings produced by one unit of each unknown. For views outside the plane of the Sun and the vertical, we could append $U$ readings to $y$ and their responses to $K$. We would also need their errors and correlations, all in the same axes as the readings.

<a id="theory-10.31.2-p10"></a>
The error covariance $C$ records the size of the errors and how they move together. For readings $i$ and $j$ it is

<a id="theory-10.31.2-eq2"></a>
[Equation 10.31.2.2](#theory-10.31.2-eq2)

$$
C_{ij}=\sigma_{\mathrm{noise}}^2\,\delta_{ij}+g^2\,y_{0,i}\,y_{0,j}+p^2\,z_i\,z_j.
$$

<a id="theory-10.31.2-p11"></a>
Here $\sigma_{\mathrm{noise}}=0.0005$, $g=0.03$ and $p=0.005$. The symbol $\delta_{ij}$ is 1 when $i$ and $j$ are the same reading and 0 otherwise, so noise appears only on the diagonal. In a $Q$ row $z$ is the $I$ of that view, and in an $I$ row it is zero. Here $y_0$ contains the noise-free readings of the original scene. We also take $z$ from that scene. We keep $C$ fixed even when we change the particles or surface. The fit uses only the rows and columns for readings we keep.

<a id="theory-10.31.2-p12"></a>
The best fit makes the weighted misfit $J$ as small as possible.

<a id="theory-10.31.2-eq3"></a>
[Equation 10.31.2.3](#theory-10.31.2-eq3)

$$
J(x)=(y-Kx)^{\top}C^{-1}(y-Kx)
$$

<a id="theory-10.31.2-p13"></a>
This is generalized least squares. If the errors were separate, it would divide each squared residual by its variance and add them. With shared errors, it also knows that a residual with the pattern of a brightness error is no great surprise. Gao and colleagues use a nonlinear model and divide a similar sum by the number of readings. Shared errors are often left out because their strength is poorly known [[3]](#gao23 "Gao et al. (2023) · abstract, p. 2067, and Eq. 1, p. 2070 · Cost function with an error covariance matrix, and correlation generally ignored for lack of knowledge.").

<details class="theory-proof">
<summary>Show full derivation · From shared errors to the best fit</summary>

<a id="theory-10.31.2-p14"></a>
Let the true unknowns be $x_{\mathrm{true}}$, so that $y=Kx_{\mathrm{true}}+\varepsilon$. The errors $\varepsilon$ average to zero and have covariance $C$. The idea is to rescale the readings until their errors are separate and of equal size. Ordinary least squares then applies.

<a id="theory-10.31.2-p15"></a>
Factor $C=LL^{\top}$ with $L$ lower triangular, the Cholesky factor. Define the scaled response $A$ and scaled readings $u$ by solving $LA=K$ and $Lu=y$. The scaled errors $L^{-1}\varepsilon$ have covariance $L^{-1}CL^{-\top}$, the identity matrix.

<a id="theory-10.31.2-eq4" tabindex="-1"></a>
[Equation 10.31.2.4](#theory-10.31.2-eq4) · an ordinary sum of squares

$$
\begin{aligned}
J(x)&=(u-Ax)^{\top}(u-Ax),\\
\frac{\partial J}{\partial x}&=-2A^{\top}(u-Ax)=0
\end{aligned}
$$

<a id="theory-10.31.2-p16"></a>
Solve for the fitted unknowns $\hat x$ and return to the original readings with $A^{\top}A=K^{\top}C^{-1}K$ and $A^{\top}u=K^{\top}C^{-1}y$. The matrix $G$ turns readings into unknowns.

<a id="theory-10.31.2-eq5" tabindex="-1"></a>
[Equation 10.31.2.5](#theory-10.31.2-eq5) · the fit and its error

$$
\begin{aligned}
\hat x&=Gy,\qquad G=(K^{\top}C^{-1}K)^{-1}K^{\top}C^{-1},\\
S&=GCG^{\top}=(K^{\top}C^{-1}K)^{-1}
\end{aligned}
$$

<a id="theory-10.31.2-p17"></a>
Since $GK$ is the identity, $\hat x-x_{\mathrm{true}}=G\varepsilon$. The fit is right on average, and its error covariance is $S=GCG^{\top}$. The first statement needs the model to predict the mean readings correctly. The second needs the right noise covariance and a fixed fit matrix. The three columns of $K$ must also be independent. If some trade changed no fitted reading at all, $K^{\top}C^{-1}K$ would have no inverse and no unique answer would exist.

<a id="theory-10.31.2-p18"></a>
The total $\hat\tau=\hat\tau_{\mathrm{fine}}+\hat\tau_{\mathrm{coarse}}$ adds two entries of $\hat x$ whose errors are linked, so its variance includes their covariance twice.

<a id="theory-10.31.2-eq6" tabindex="-1"></a>
[Equation 10.31.2.6](#theory-10.31.2-eq6) · error of the total

$$
\sigma_{\mathrm{fit}}^2=S_{\mathrm{fine,fine}}+S_{\mathrm{coarse,coarse}}+2\,S_{\mathrm{fine,coarse}}
$$

<a id="theory-10.31.2-p19"></a>
The program never forms an inverse. After solving $LA=K$, it factors $A=HB$ by QR. The columns of $H$ are perpendicular unit vectors, and $B$ is upper triangular. Since $H^{\top}H$ is the identity matrix, the normal equations reduce to $B\hat x=H^{\top}L^{-1}y$. To build the map from readings to answers, solve $L^{\top}W=H$ and then $BG=W^{\top}$. The code calls $W^{\top}$ `weights`. With eight readings this gives a three-by-eight matrix. Two zero columns put the withheld readings back in their original positions without using them in the fit.

</details>

### Run the fit with and without polarization

<a id="theory-10.31.2-p20"></a>
The program needs only NumPy. It fits the same scene twice, first with four $I$ readings and then with four $I$ and four $Q$. The true values are $s=0.010$, $\tau_{\mathrm{fine}}=0.100$ and $\tau_{\mathrm{coarse}}=0.050$. We draw no random noise. The readings are the average ones, and the errors are calculated from $C$.

```python
import numpy as np

# Views: 45, 30 and 15 degrees on the Sun's side, straight down, and
# 15 degrees on the glint side. By default we withhold the last view.
fine_intensity = np.array([0.179, 0.132, 0.111, 0.110, 0.138])
fine_polarized = np.array([0.000, -0.010, -0.029, -0.055, -0.090])
coarse_intensity = np.array([0.308, 0.159, 0.059, 0.043, 0.052])
coarse_polarized = np.array([-0.030, -0.023, 0.007, 0.004, 0.003])
ones, zeros = np.ones(5), np.zeros(5)

# Rows: five I readings, then five signed Q readings.
# Columns: surface reflectance, fine and coarse optical depth.
response = np.column_stack([
    np.r_[ones, zeros],
    np.r_[fine_intensity, fine_polarized],
    np.r_[coarse_intensity, coarse_polarized],
])
true_state = np.array([0.010, 0.100, 0.050])
scene = response @ true_state

random_noise = 0.0005  # separate in every reading
brightness_error = 0.03 * scene  # one 3% error, shared by all ten
false_polarization = 0.005 * np.r_[zeros, scene[:5]]  # shared by all Q
shared = np.outer(brightness_error, brightness_error)
shared += np.outer(false_polarization, false_polarization)
covariance = random_noise**2 * np.eye(10) + shared

hold = 4  # index of the view to withhold, from 0 through 4
kept = np.delete(np.arange(5), hold)
withheld = [hold, hold + 5]
fits = {"I only": kept, "I and Q": np.r_[kept, kept + 5]}


def fit_matrix(rows, assumed_covariance):
    """Return the matrix that turns readings into the three unknowns."""
    root = np.linalg.cholesky(assumed_covariance[np.ix_(rows, rows)])
    scaled_response = np.linalg.solve(root, response[rows])
    orthogonal, triangular = np.linalg.qr(scaled_response)
    weights = np.linalg.solve(root.T, orthogonal).T
    matrix = np.zeros((3, 10))  # withheld readings keep zero weight
    matrix[:, rows] = np.linalg.solve(triangular, weights)
    return matrix


def standard_error(weights, error_covariance):
    """Return one standard deviation of a weighted sum of readings."""
    return np.sqrt(weights @ error_covariance @ weights)


print("readings  surface        fine           coarse         total")
for name, rows in fits.items():
    matrix = fit_matrix(rows, covariance)
    matrix = np.vstack([matrix, matrix[1] + matrix[2]])  # add the total
    values = matrix @ scene
    errors = [standard_error(weights, covariance) for weights in matrix]
    print(f"{name:8s}", *(
        f" {value:.3f} ± {error:.3f}"
        for value, error in zip(values, errors, strict=True)
    ))
```

It prints:

```text
readings  surface        fine           coarse         total
I only    0.010 ± 0.007  0.100 ± 0.075  0.050 ± 0.020  0.150 ± 0.055
I and Q   0.010 ± 0.001  0.100 ± 0.008  0.050 ± 0.003  0.150 ± 0.008
```

<a id="theory-10.31.2-p21"></a>
Both fits return the truth, because we gave them the model that made the scene. The precision differs. The error of the total falls from 0.055 to 0.008. Doubling just the brightness readings would not do this. Reading the same four intensities twice, with fresh noise each time, gives 0.039, as the [last program](#theory-10.31.2-p32) shows. The $Q$ readings help because they respond to the trade that brightness hides.

<a id="theory-10.31.2-p22"></a>
Each ± is a conditional precision. It is the expected scatter of the answer **if** the particles, the surface and the error sizes are as assumed. It contains nothing for a wrong assumption. The fit also allows negative values, and the uncertainty of 0.075 on 0.100 of fine haze means that noise would sometimes produce one. The improvement of about seven times belongs to these invented errors and views. It is not a figure for any instrument.

### A narrower error bar can still miss the truth

<a id="theory-10.31.2-p23"></a>
Keep the true total at 0.150 and change the scene without telling the fit. Suppose the change adds a fixed pattern $d$ to the readings, so that $y=Kx_{\mathrm{true}}+d+\varepsilon$. The [fit matrix](#theory-10.31.2-eq5) $G$ turns that pattern into a shift $Gd$ in the average answer. The noise still contributes $G\varepsilon$. With $G$ and $C$ fixed, the error bar keeps its width as its center moves.

- **Changed index.** We change the fine particles’ refractive index from 1.45 to $1.55+0.02i$. The real part changes how the particles bend light. The imaginary part introduces absorption. To separate the effects we also try $1.45+0.02i$ and 1.55.
- **Windier.** The wind is 10 m/s. The glint for 5 m/s has already been subtracted, so the difference remains in the readings.
- **Polarized.** The light from the surface is 10% polarized, with $Q=-0.001$ in every view. The fit assumes zero.

<a id="theory-10.31.2-p24"></a>
Glint is the mirror-like reflection from wave facets, whose range of slopes widens with wind [[4]](#cox54 "Cox and Munk (1954) · p. 847 · Mean square slope of a clean sea surface as a linear function of wind speed."). We use their clean-sea mean square slope, 0.003 plus 0.00512 times the wind speed in meters per second at 41 feet above the sea. For this example we spread the slopes equally in all directions with a Gaussian distribution and use Fresnel reflection at a water index of 1.33. We ignore shadowing between waves. The program uses the results of this separate glint calculation as inputs. Rounded to four decimal places, the change in $(I,Q)$ is $(0.0007,-0.0003)$ straight down and $(0.0113,-0.0077)$ in the withheld view. Elsewhere both changes round to zero. We do not dim it by the haze, which a full calculation would.

<a id="theory-10.31.2-fig1"></a>
![Retrieved total optical depth for four scenes, each fitted with intensity only and with intensity plus polarization. The true total is 0.150 in every scene. With intensity only the results are 0.150 for the assumed scene, 0.164 for changed index, 0.185 for a windier sea and 0.150 for a polarized surface, each plus or minus 0.055. With polarization they are 0.150, 0.123, 0.152 and 0.163, each plus or minus 0.008.](../../images/multiangle-polarimetry/fits.svg)

[Figure 10.31.2.1](#theory-10.31.2-fig1) · Average retrieved total optical depth at 865 nm when the truth is 0.150. Bars show one standard deviation, conditional on the assumed particles, surface and errors. Adding $Q$ shortens every bar by the same amount, whether or not the assumptions hold. All scenes are invented.

<a id="theory-10.31.2-p25"></a>
With both parts of the index changed, the polarized fit gives $0.123\pm0.008$. The precise answer is wrong by more than three of its own standard deviations. The fit without polarization gives $0.164\pm0.055$, which is less precise and happens to lie nearer the truth. Look straight down for the reason. The new fine particles add $-0.041$ of $Q$ per unit of optical depth, where the fit expects $-0.055$. The fit takes the weaker signal for less haze. Change only the imaginary part and the joint fit gives 0.137. Change only the real part and it gives 0.127. The real part accounts for the larger shift here. The two shifts do not add because the scattering depends nonlinearly on the index.

<a id="theory-10.31.2-p26"></a>
The polarized surface pushes the other way. Fine haze also gives negative $Q$, so the fit books the surface's signal as haze and returns 0.163. The brightness-only fit is unaffected, because it never used the assumption. Polarization tightened the answer by relying on two more statements, about how particles polarize and how the surface does.

### Two tests that can fail for different reasons

<a id="theory-10.31.2-p27"></a>
What could expose these errors? The first test is the withheld view. Choose it before fitting, where rival models should disagree. We chose the view nearest the glint to test the wind assumption. Predict its $I$ and $Q$ from the fit, then compare. The second is a [Sun photometer](sun-photometers.md) beside the scene at the same wavelength, 865 nm. We give it a reading of 0.150 with an independent standard error of 0.010. It looks at the direct beam, so it needs neither the surface nor the particles' angular pattern. Let $D$ be the gap between the two totals, in units of their combined standard error.

<a id="theory-10.31.2-eq7"></a>
[Equation 10.31.2.7](#theory-10.31.2-eq7)

$$
D=\frac{\hat\tau-\tau_{\mathrm{photometer}}}{\sqrt{\sigma_{\mathrm{fit}}^2+\sigma_{\mathrm{photometer}}^2}}
$$

<a id="theory-10.31.2-p28"></a>
For the polarized fit, the combined error is $\sqrt{0.0078^2+0.010^2}=0.0127$. Variances add here because the two instruments share no error. The withheld view is different. It has the same 3% brightness error as the views in the fit, so its error and the prediction's error are linked. The program writes "reading minus prediction" as one weighted sum of all the readings and applies the full $C$ to it. Run it after the [NumPy ocean fit](#theory-10.31.2-p20) in the same session.

```python
changed_intensity = np.array([0.149, 0.112, 0.098, 0.102, 0.131])
changed_polarized = np.array([0.001, -0.004, -0.019, -0.041, -0.069])
index_change = np.r_[
    changed_intensity - fine_intensity,
    changed_polarized - fine_polarized,
]
extra_glint = np.array(
    [0, 0, 0, 0.0007, 0.0113, 0, 0, 0, -0.0003, -0.0077]
)
# Change only the imaginary part, then only the real part.
absorption_only = np.array([
    0.146, 0.110, 0.093, 0.094, 0.118,
    -0.002, -0.011, -0.028, -0.050, -0.081,
])
real_only = np.array([
    0.179, 0.132, 0.114, 0.116, 0.149,
    0.005, 0.001, -0.016, -0.040, -0.072,
])
cases = {
    "as assumed": scene,
    "imaginary": scene + 0.100 * (absorption_only - response[:, 1]),
    "real": scene + 0.100 * (real_only - response[:, 1]),
    "both": scene + 0.100 * index_change,
    "windier": scene + extra_glint,
    "polarized": scene - 0.001 * np.r_[zeros, ones],
    "3% too bright": 1.03 * scene,
}
photometer_depth, photometer_error = 0.150, 0.010

print("case           readings  surface   total  misfit"
      "  view I  view Q  photometer")
for case, readings in cases.items():
    for name, rows in fits.items():
        matrix = fit_matrix(rows, covariance)
        state = matrix @ readings
        residual = (readings - response @ state)[rows]
        misfit = residual @ np.linalg.solve(
            covariance[np.ix_(rows, rows)], residual
        )
        # Reading minus prediction, as one weighted sum of all readings.
        gap_weights = (np.eye(10) - response @ matrix)[withheld]
        view_gap = [
            weights @ readings / standard_error(weights, covariance)
            for weights in gap_weights
        ]
        total = state[1] + state[2]
        total_error = standard_error(matrix[1] + matrix[2], covariance)
        photometer_gap = (total - photometer_depth) / np.hypot(
            total_error, photometer_error
        )
        numbers = np.round([misfit, *view_gap, photometer_gap], 1) + 0.0
        print(f"{case:13s}  {name:8s}  {state[0]:7.4f}  {total:.4f}"
              f"  {numbers[0]:6.1f}  {numbers[1]:+6.1f}  {numbers[2]:+6.1f}"
              f"  {numbers[3]:+10.1f}")
```

It prints:

```text
case           readings  surface   total  misfit  view I  view Q  photometer
as assumed     I only     0.0100  0.1500     0.0    +0.0    +0.0        +0.0
as assumed     I and Q    0.0100  0.1500     0.0    +0.0    +0.0        +0.0
imaginary      I only     0.0103  0.1311     0.1    +0.1    -0.1        -0.3
imaginary      I and Q    0.0095  0.1371     0.7    -0.1    +0.1        -1.0
real           I only     0.0065  0.1786     0.0    -0.2    +0.8        +0.5
real           I and Q    0.0132  0.1273     5.7    +2.3    -0.8        -1.8
both           I only     0.0065  0.1640     0.2    -0.2    +0.7        +0.2
both           I and Q    0.0119  0.1226     1.3    +1.8    -0.3        -2.2
windier        I only     0.0057  0.1845     0.6    +4.3    -0.5        +0.6
windier        I and Q    0.0100  0.1516     1.1   +17.1    -8.5        +0.1
polarized      I only     0.0100  0.1500     0.0    +0.0    -0.1        +0.0
polarized      I and Q    0.0082  0.1634     7.1    -0.6    +0.6        +1.1
3% too bright  I only     0.0103  0.1545     0.0    +0.0    +0.0        +0.1
3% too bright  I and Q    0.0103  0.1545     0.0    +0.0    +0.0        +0.4
```

<a id="theory-10.31.2-p29"></a>
The last three columns count standard errors. The misfit is $J$ at the best fit. These readings have no random noise added. With the stated errors the expected misfit would rise by the number of fitted readings less the three fitted parameters, or 1 for brightness alone and 5 with polarization. For a correct linear model with Gaussian errors and known covariance, the minimized $J$ follows a chi-square distribution with that many degrees of freedom. About one noisy fit in twenty exceeds 3.8 for brightness alone or 11.1 for the joint fit. Use those limits on noisy measurements. The table shows only the mismatch before noise. For a single check chosen in advance, flag a gap larger than two standard errors in either direction. With Gaussian errors a correct model would trigger that warning about once in twenty trials. Checking several gaps gives more chances for a false alarm. Read the joint fits below.

- **Windier.** The withheld view misses by +17 standard errors in $I$ and −8.5 in $Q$. The photometer sees nothing wrong, and the total is indeed nearly right. This view catches the fault because it lies nearest the glint.
- **Both parts of the index changed.** The withheld $I$ and $Q$ differ from their predictions by $+0.0011$ and $-0.0003$ respectively, or $+1.8$ and $-0.3$ standard errors. The fitted total falls 2.2 combined standard errors below the photometer. The two residuals share errors (correlation −0.28), so they count as one pair of clues. Only the photometer crosses the threshold of two standard errors. Double its assumed error from 0.010 to 0.020 and the same gap falls to 1.3 combined standard errors. All three differences now pass the check even though the fit still gives 0.123 instead of 0.150. The misfit of 1.3 gives almost no warning.
- **Polarized.** Neither test sees much. The misfit rises by 7.1, which one noisy case might or might not reveal.
- **3% too bright.** Every result rises by 3%, and the withheld view agrees perfectly. It has the same error. An independent check could expose it, but the shift of 0.0045 is less than half our photometer’s standard error.

<a id="theory-10.31.2-p30"></a>
A large discrepancy calls for a check of the measurements, their errors and the model. Noise alone can occasionally produce one. The discrepancy cannot tell us whether to blame the particles or the surface. A passed test is weaker still. The photometer checks the total, not its division into fine and coarse, the absorption or the height.

> **Try a different view.** Set `hold = 0` in the [ocean fit](#theory-10.31.2-p20) to withhold the 45° view instead. Rerun that fit and then the [two tests](#theory-10.31.2-p28). Now the glint enters the fit. The joint misfit jumps to 299, while brightness alone gives a misfit of just 0.1 and an impossible negative surface reflectance. Restore `hold = 4` and rerun the [NumPy ocean fit](#theory-10.31.2-p20) before continuing. Changing the number alone leaves the old selection in memory.

### Which errors shrink when we repeat?

<a id="theory-10.31.2-p31"></a>
A tempting cure is to take more readings. Repeating the same views averages away the separate noise. The shared errors come back unchanged each time.

<a id="theory-10.31.2-p32"></a>
This program compares two fits. The first treats every error as separate. We list the error it claims and the one it actually has. The last column is the best fit, which uses the true covariance. Run it after the [NumPy ocean fit](#theory-10.31.2-p20) in the same session.

```python
print("readings  repeats  claimed  actual  best")
for name, rows in fits.items():
    for repeats in (1, 2, 25, 2500):
        true_covariance = random_noise**2 / repeats * np.eye(10) + shared
        # Treat every error as separate, so all of it shrinks with repeats.
        naive_covariance = np.diag(np.diag(covariance)) / repeats
        naive = fit_matrix(rows, naive_covariance)[1:].sum(axis=0)
        best = fit_matrix(rows, true_covariance)[1:].sum(axis=0)
        print(f"{name:8s}  {repeats:7d}"
              f"  {standard_error(naive, naive_covariance):7.4f}"
              f"  {standard_error(naive, true_covariance):6.4f}"
              f"  {standard_error(best, true_covariance):.4f}")
```

It prints:

```text
readings  repeats  claimed  actual  best
I only          1   0.1181  0.0561  0.0554
I only          2   0.0835  0.0398  0.0393
I only         25   0.0236  0.0121  0.0119
I only       2500   0.0024  0.0046  0.0046
I and Q         1   0.0084  0.0084  0.0078
I and Q         2   0.0060  0.0070  0.0065
I and Q        25   0.0017  0.0054  0.0047
I and Q      2500   0.0002  0.0053  0.0045
```

<a id="theory-10.31.2-p33"></a>
With $I$ and $Q$, 2500 repeats and the wrong covariance, the claimed error is 0.0002 and the actual one 0.0053. Even the best fit stops at 0.0045, which is 3% of 0.150. With enough repeats, brightness alone comes nearly as close to that limit. Adding $Q$ gets us close with far fewer readings. This floor follows from the form $Kx$ of our model. A gain of 3% multiplies every reading by 1.03, just as multiplying all three unknowns by 1.03 would. Adding views with that same gain cannot tell the two apart. A known extra source of light with a pattern the three columns of $K$ cannot reproduce could reveal the gain. The mistake can also go the other way. For one set of brightness readings, ignoring the link claims 0.118 where the actual error is 0.056. A shared 3% error leaves the pattern across views intact, but a fit that treats it as separate errors believes the pattern is blurred.

### What this example cannot show

<a id="theory-10.31.2-p34"></a>
The same simple model made the readings and fitted them, so no result here measures the accuracy of a real retrieval. Five omissions matter most.

- **Attenuation and repeated scattering.** Particula can check their combined effect on brightness. At this optical depth and surface, Particula's scalar solver makes the haze's part of $I$ 2 to 25% larger than [Equation 10.31.2.1](#theory-10.31.2-eq1) does, depending on the view. Compare the change with 3% of the **total** brightness. In the withheld view the solver gives 0.0305 instead of 0.0264. The gap of 0.0041 is about five times the calibration error of 0.00079. To repeat the fit, keep the original covariance and set `v = np.array([0.044067, 0.032576, 0.026173, 0.025977, 0.030549])`. These five reflectances, in table order, come from a separate run of `optics.solve_shortwave` with 32 streams per hemisphere over a matte surface of reflectance 0.010. With 24 streams the refitted total changes from 0.1885 to 0.1854. With `hold = 4`, compute `x = fit_matrix(fits["I only"], covariance)[:, :5] @ v`. The total `x[1:].sum()` rises from 0.150 to about 0.19. Even so, the withheld difference `v[4] - response[4] @ x` is less than 0.0001 in magnitude, well inside its expected error of 0.0022. The solver carries no polarization, so it says nothing about the error in $Q$. A real fit needs a polarized transfer calculation, which Particula does not have.
- **The particle library.** We used two kinds of sphere with fixed sizes and refractive indices. Real particles may be other sizes, mixed or not spherical.
- **The rest of the scene.** Air molecules, which also polarize light, are left out. So are gases, whitecaps, light from within the water and the haze's dimming of the surface.
- **Matching the images.** Each view must sample the same scene. Over flat ground a cloud 2 km high appears 2 km from its ground position in a view 45° from vertical. The cloud can also move between views. Either effect can put it in just one of the pixels we compare.
- **One wavelength and one plane.** Other bands and directions would change every number.

<a id="theory-10.31.2-p35"></a>
Can even perfect checks miss a mistake? Give the surface an invented change in brightness and polarization equal to `response @ [0, 0.030, -0.030]`. Leave the haze alone. Both fits now put 0.130 in fine haze and 0.020 in coarse haze. Every view agrees, and the photometer still reads their sum, 0.150. We chose the surface signal to mimic a transfer between particle sizes. This proves the ambiguity in the fit, without claiming that a real ocean produces that pattern.

### Does polarization help with a real scene?

<a id="theory-10.31.2-p36"></a>
In our invented scene we knew the right answer. Over a real ocean we can fit one scene twice, without and with polarization, and see what moves.

<a id="theory-10.31.2-p37"></a>
Gao and colleagues did this for two flights of the Research Scanning Polarimeter (RSP) past a platform off California, on 23 and 25 October 2017. The intensity fit used the reflectance in seven bands. The joint fit added the degree of linear polarization in five. Both adjusted 15 unknowns from 150 random starting points [[5]](#gao20 "Gao et al. (2020) · §§3–4, pp. 3943–3945 · Definition of the degree, bands used, 15 parameters and 150 starting points."). The degree is $\sqrt{Q^2+U^2}/I$. The joint fit never saw the signs of $Q$ and $U$, so this does not test the signed data in our example.

<a id="theory-10.31.2-p38"></a>
Their $\chi^2$ divides the weighted sum of squares by the number of readings. Our $J$ leaves the sum intact. The table gives means at 550 nm over fits whose $\chi^2$ lay within 1 of the best. Parentheses give the spread (standard deviation) among those solutions from different starts. Our earlier error bars came from propagating measurement errors [[5]](#gao20 "Gao et al. (2020) · Eq. 1, p. 3943, pp. 3944–3946 and Table 3, p. 3949 · Normalization, glint mask, best fits and spreads at 550 nm.").

| At 550 nm | 23 Oct, intensity | 23 Oct, joint | 25 Oct, intensity | 25 Oct, joint |
| --- | ---: | ---: | ---: | ---: |
| Fine-mode refractive index, real part | 1.47 (0.10) | 1.61 (0.02) | 1.44 (0.08) | 1.58 (0.03) |
| Coarse-mode refractive index, real part | 1.52 (0.12) | 1.56 (0.11) | 1.57 (0.10) | 1.53 (0.11) |
| Single-scattering albedo, both modes | 0.84 (0.07) | 0.92 (0.03) | 0.89 (0.09) | 0.94 (0.04) |
| Total optical depth | 0.037 (0.008) | 0.033 (0.004) | 0.040 (0.007) | 0.031 (0.004) |

<a id="theory-10.31.2-p39"></a>
The best $\chi^2$ rose from 0.6 to 2.8 on the first day and from 0.4 to 3.8 on the second when the team added polarization. The added readings exposed a mismatch. The model may miss some physics, or the assumed errors may be too small. On 23 October the team had already excluded views within 40° of the mirror reflection because their wind model did not reproduce the glint. Polarization narrowed the spread of the fine-mode index on both days but hardly the coarse-mode index. A narrow spread is not a small error. It is conditional on the model and its assumed errors. The authors describe an effective range of about 1.3 to 1.6 for the real index [[5]](#gao20 "Gao et al. (2020) · §4, p. 3945 · Effective range allowed for the real refractive index."), and the joint fit finished near the upper end. The reported 1.61 shows why the range must be read as approximate.

<a id="theory-10.31.2-p40"></a>
For accuracy we need another instrument. The platform carried a Sun and sky photometer in the Aerosol Robotic Network (AERONET). The team compared the flights with daily AERONET averages, so the instruments need not have sampled the same air. The comparisons give three different answers [[5]](#gao20 "Gao et al. (2020) · §2, p. 3942, and §4.1, p. 3947 · AERONET uncertainty and the comparison of index, albedo and optical depth.").

- **Refractive index moved closer.** Averaged over both modes by volume, it rose from 1.49 to 1.58 on the first day and from 1.48 to 1.56 on the second. AERONET gave 1.6.
- **Optical depth cannot decide.** AERONET gave 0.034. The intensity fit differs by 0.003 and 0.006, the joint fit by 0.001 and 0.003. Both differences on each day are smaller than 0.01, the low end of the stated uncertainty across wavelengths.
- **Single-scattering albedo moved away.** AERONET gave about 0.8, with a daily variation of 0.1. The joint fit is further from it on both days.

<a id="theory-10.31.2-p41"></a>
AERONET Version 3 limits the real index to 1.33–1.60. At three sites, when optical depth at 440 nm was below 0.2, the share of estimates that reached 1.60 ranged from 11.1% to 18.5% [[6]](#sinyuk "Sinyuk et al. (2020) · p. 3401 · Bounds on the real refractive index and behavior at low optical depth."). Those percentages describe other sites. In the aircraft comparison, both the joint fit and the ground estimate lie near their upper limits. A limit can squeeze the spread, so agreement here is weak evidence for the true index. AERONET infers the index and single-scattering albedo from the light it measures, with less certainty in air this clean, so neither change is a verdict. These two scenes show that polarization can tighten some properties of a thin haze. They do not show that it improves every property or scene.

### Three kinds of evidence from PACE

<a id="theory-10.31.2-p42"></a>
NASA's Plankton, Aerosol, Cloud, ocean Ecosystem (PACE) satellite carries two multiangle polarimeters, HARP2 and SPEXone. Keep three kinds of evidence apart.

<a id="theory-10.31.2-p43"></a>
**A design target** says what should be enough. From studies over land the PACE science team advised at least five views spanning at least 60° on either side of the vertical as seen from the ground. The team also set a target uncertainty of 0.005 in the degree of linear polarization [[7]](#pace-pol "PACE Technical Report Series, Vol. 3 (2018) · printed p. 6 · Recommended views and target uncertainty."). It is not a measured result.

<a id="theory-10.31.2-p44"></a>
**A synthetic test** says whether a method can recover its own kind of world. Aryal and colleagues built haze from six particle types with fixed dry sizes and refractive indices. They simulated 1,000 scenes, added random noise and retrieved them assuming the same six types. For simulated HARP2 and SPEXone measurements combined, including views of sun glint, they reported a root-mean-square error of 0.009 in optical depth [[8]](#aryal "Aryal et al. (2024), accepted manuscript · §2.1, PDF pp. 4–5, §3.2, PDF pp. 14 and 17, and Fig. 7 · Six components, 1,000 synthetic cases and optical depth error."). They fitted reflectance and the unsigned degree of linear polarization. They set the covariances between different measurements to zero. The authors warn that this may misstate performance with real data [[8]](#aryal "Aryal et al. (2024), accepted manuscript · §2.6, Eq. 24, PDF p. 11 · Observables, diagonal error covariance and its stated limitation.").

<a id="theory-10.31.2-p45"></a>
**An orbital test** compares satellite estimates with observations from the ground. Fu and colleagues retrieved haze from SPEXone with a different algorithm, RemoTAP, for 23 February to 31 August 2024. Against AERONET at 550 nm, the root-mean-square difference in optical depth was 0.053 for 393 matches over land and 0.043 for 264 over ocean [[9]](#fu25 "Fu et al. (2025) · Abstract, §3.1 and Fig. 1 · Period, number of matches and root-mean-square differences at 550 nm.").

<a id="theory-10.31.2-p46"></a>
Which scenes counted? Fu and colleagues required a retrieved cloud fraction below 0.05 in the pixel and below 0.10 in its neighbors. For an ocean pixel the neighbors also had to be ocean. The fit thresholds below belong to RemoTAP. Its model and error assumptions differ from those of the aircraft study, so the two studies’ misfit values cannot be compared directly. Fu and colleagues averaged the satellite estimates that passed the screens and fit test [[9]](#fu25 "Fu et al. (2025) · §§2.1–2.2 · Cloud and fit screens, AERONET version and level, matching distances, minimum counts and variability screen.").

| Satellite selection | Land | Ocean |
| --- | ---: | ---: |
| Fit statistic $\chi^2$ below | 5 | 10 |
| Distance from station, at most | 20 km | 50 km |
| Minimum valid estimates | 2 | 3 |

<a id="theory-10.31.2-p47"></a>
For the ground comparison they averaged cloud-screened AERONET Version 3 Level 1.5 observations within two hours on either side of the overpass. They excluded cases where AERONET optical depth varied by more than 0.05 or 30%, whichever was larger.

<a id="theory-10.31.2-p48"></a>
The scores therefore describe fairly steady air where both instruments returned a value. Land and ocean used different rules, so the two numbers do not rank them. Nor do they compare with the synthetic 0.009, which had another algorithm, other scenes and a known truth. They test the whole product. They cannot tell us what polarization added or whether fitting signed $Q$ and $U$ would outperform fitting the degree alone. Neither this comparison nor the aircraft table tests a view withheld as in our example.

### What is still missing?

<a id="theory-10.31.2-p49"></a>
In our ocean example, polarization helped separate haze from the surface. With the wrong particles the fit gave a precise but biased optical depth. Even the right optical depth describes a whole column. The same layer could lie at 1 km or 4 km. Passive views carry some information about height. In Aryal's synthetic test the root-mean-square error in layer height was about 1 km, for a single layer whose shape and 2 km width were assumed [[8]](#aryal "Aryal et al. (2024), accepted manuscript · Eq. 3, PDF p. 4, and §3.2 with Fig. 7, PDF p. 17 · Assumed Gaussian layer of fixed width and layer height error."). Such a fit cannot reveal a second layer or show where the haze ends.

<a id="theory-10.31.2-p50"></a>
To measure the profile, we can send our own light and time its return. For a satellite looking straight down, the light scattered at 4 km travels 6 km less on the round trip than the light scattered at 1 km. At about 300 meters per microsecond it arrives 20 microseconds earlier. The next section [takes that lidar into space](spaceborne-lidar.md#theory-10.32-p1).

[Part IV opening and symbols](../parts/observations-remote-sensing/index.md) · [Index for Part IV](../parts/observations-remote-sensing/subject-index.md)

## Sources

<a id="bh"></a>
[1] Craig F. Bohren and Donald R. Huffman (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156). Pages refer to the 1998 paperback edition. §2.11, pp. 48–49, Eq. 2.80. P. 51, Eq. 2.83 and Fig. 2.16. P. 53, definition after Eq. 2.85. P. 54, Eqs. 2.87–2.88 and the unnumbered lines beside them. §3.2, p. 61, the unnumbered relation between the axes and the direction of travel. The book calls the analyzer angle the smallest angle to the axis, which leaves out its sign. We take the sign from Fig. 2.16. Return to [the direction of a positive turn](#theory-10.31.1-p9), [the four settings](#theory-10.31.1-p10), [the analyzer reading](#theory-10.31.1-p11), [the turned axes](#theory-10.31.1-p17) or [the degree](#theory-10.31.1-p23).

<a id="mishchenko"></a>
[2] Michael I. Mishchenko, Joop W. Hovenier and Larry D. Travis, eds. (2000). *Light Scattering by Nonspherical Particles: Theory, Measurements, and Applications*. Academic Press. [Copy at NASA](https://www.giss.nasa.gov/staff/mmishchenko/books/Book_1.pdf). Chapter 1, Appendix, p. 26, Eq. A25. Return to [the turned axes](#theory-10.31.1-p17).

<a id="gao23"></a>
[3] M. Gao, K. Knobelspiesse, B. A. Franz, P.-W. Zhai, B. Cairns, X. Xu and J. V. Martins (2023). The impact and estimation of uncertainty correlation for multi-angle polarimetric remote sensing of aerosols and ocean color. *Atmospheric Measurement Techniques* 16, 2067–2087. [doi:10.5194/amt-16-2067-2023](https://doi.org/10.5194/amt-16-2067-2023). Abstract, p. 2067. §2.2, Eq. 1, p. 2070. Return to [the claim](#theory-10.31.2-p13).

<a id="cox54"></a>
[4] C. Cox and W. Munk (1954). Measurement of the roughness of the sea surface from photographs of the Sun's glitter. *Journal of the Optical Society of America* 44, 838–850. [doi:10.1364/JOSA.44.000838](https://doi.org/10.1364/JOSA.44.000838). P. 847. Return to [the claim](#theory-10.31.2-p24).

<a id="gao20"></a>
[5] M. Gao, P.-W. Zhai, B. A. Franz, K. Knobelspiesse, A. Ibrahim, B. Cairns, S. E. Craig, G. Fu, O. Hasekamp, Y. Hu and P. J. Werdell (2020). Inversion of multiangular polarimetric measurements from the ACEPOL campaign: an application of improving aerosol property and hyperspectral ocean color retrievals. *Atmospheric Measurement Techniques* 13, 3939–3956. [doi:10.5194/amt-13-3939-2020](https://doi.org/10.5194/amt-13-3939-2020). §2, p. 3942. §§3–4, pp. 3943–3945. §4.1, p. 3947. Table 3, p. 3949. The differences from AERONET optical depth are our subtraction. Return to [the aircraft fits](#theory-10.31.2-p37), [the averages and spreads](#theory-10.31.2-p38), [the index range](#theory-10.31.2-p39) or [the ground comparison](#theory-10.31.2-p40).

<a id="sinyuk"></a>
[6] A. Sinyuk et al. (2020). The AERONET Version 3 aerosol retrieval algorithm, associated uncertainties and comparisons to Version 2. *Atmospheric Measurement Techniques* 13, 3375–3411. [doi:10.5194/amt-13-3375-2020](https://doi.org/10.5194/amt-13-3375-2020). P. 3401. Return to [the claim](#theory-10.31.2-p41).

<a id="pace-pol"></a>
[7] PACE Science Team (2018). *PACE Technical Report Series, Volume 3*. NASA/TM-2018-219027. [Record at NASA](https://ntrs.nasa.gov/citations/20190001717). Printed p. 6, PDF p. 10. The report says that its advice on five views rests on studies over land. Return to [the claim](#theory-10.31.2-p43).

<a id="aryal"></a>
[8] K. Aryal, P.-W. Zhai, M. Gao, B. A. Franz, K. Knobelspiesse and Y. Hu (2024). Machine learning based aerosol and ocean color joint retrieval algorithm for multiangle polarimeters over coastal waters. Accepted manuscript. [Copy at NASA](https://ntrs.nasa.gov/citations/20240010948). [doi:10.1364/oe.522794](https://doi.org/10.1364/oe.522794). §2.1, Eq. 3 and Table 1, PDF pp. 4–5. §2.6, Eq. 24, PDF p. 11. §3.2, PDF pp. 14 and 17, and Fig. 7. We read the manuscript, not the journal version. Return to [the claim](#theory-10.31.2-p44) or [the claim](#theory-10.31.2-p49).

<a id="fu25"></a>
[9] G. Fu, J. Rietjens and colleagues (2025). Aerosol retrievals from SPEXone on the NASA PACE mission: First results and validation. *Geophysical Research Letters* 52, e2024GL113525. [doi:10.1029/2024GL113525](https://doi.org/10.1029/2024GL113525). Abstract, §§2.1–2.2, §3.1 and Fig. 1. Return to [the claim](#theory-10.31.2-p45) or [the claim](#theory-10.31.2-p46).
