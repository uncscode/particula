---
theorySection: true
theorySymbols:
  Z: local-geopotential-height@theory-7.1.1-p1
  g: local-gravity@theory-7.1.1-p1
  f: local-coriolis-parameter@theory-7.1.1-p2
  φ: local-latitude@theory-7.1.1-p2
  Ω: local-earth-rotation-rate@theory-7.1.1-p2
  x: local-eastward-distance@theory-7.1.1-p3
  y: local-northward-distance@theory-7.1.1-p3
  u: local-eastward-wind@theory-7.1.1-p3
  v: local-northward-wind@theory-7.1.1-p3
  t: local-time@theory-7.1.1-p3
  F: local-drag-acceleration@theory-7.1.1-p3
  p: local-pressure@theory-7.1.1-p6
  z: local-height@theory-7.1.1-p6
  ρ: local-air-density@theory-7.1.1-p6
  r: local-drag-rate@theory-7.1.1-p12
  V: local-wind-speed@theory-7.1.1-p9
  T: local-layer-mean-virtual-temperature@theory-7.1.2-p6
  R: local-specific-gas-constant@theory-7.1.2-p6
  κ: local-path-curvature@theory-7.1.2-p14
  c: local-fit-coefficient@theory-7.1.2-p24
  δ: local-angular-distance@theory-7.1.2-p23
  λ: local-longitude@theory-7.1.2-p23
  a: local-earth-radius@theory-7.1.2-p23
  π: local-circle-constant@theory-7.1.1-p15
description: Read the wind at two heights from two pressure maps, see why uneven warmth makes them differ, and try the method on a balloon flight over Miami.
---

# 7.1 Forces, balanced flow and general circulation

<a id="theory-7.1"></a>
<a id="theory-7.1-fig1"></a>
![Two tracers start one above the other on the 850 and 500 hPa pressure levels. After one hour the lower tracer has moved a short way east and the upper one much farther to the east-northeast. A plumb line drops the upper position onto the lower map, where a double arrow marks 68.5 km between them. The gap between the two maps is not to scale.](../../images/balanced-flow/toc.svg)

<a id="theory-7.1-p1"></a>
Consider a separate flight. The Miami balloon of [§1.4](../thermodynamics/hydrostatic-balance.md) left the ground on 31 May 2013 in a light wind of 3.6 m s⁻¹ from 95°. Wind directions are read clockwise from north and name where the wind comes from, so this one carried air almost due west. When the balloon passed 250 hPa, about 11 km up, the wind was 23.1 m s⁻¹ from 272°, blowing almost due east [[1]](#igra "Durre et al. (2016) · IGRA v2.2, station USM00072202, nominal 1 June 2013 00 UTC, released 31 May 23:01 UTC · Surface entry and 250 hPa entry, wind direction and speed."). A tracer is a marker that simply moves with the air. Why could the same column send one two different ways? Pressure at each height has its own pattern across the map, and that pattern steers the wind. Where the air is warmer on one side of the map than on the other, the pattern changes with height, and so does the wind. The picture shows a simpler case that we constructed. Two tracers start at the same place on the map, on two pressure levels, and after an hour of steady wind they are 68.5 km apart. We will work out that distance from two maps, each showing how high one pressure level lies. Then we take the method back to Miami and see where it beats the surface report and where it does not.

## Knowledge graph

<a id="theory-7.1-fig2"></a>
<img src="../../images/balanced-flow/graph.svg" width="480" alt="Concept map in five linked groups for one place at 45 degrees north. At the top, the focal contrast shows two winds, seen from above, in steady, straight, frictionless flow. The 850 hPa wind is 9.5 metres per second toward the east. The 500 hPa wind is 27.2 toward the east-northeast. A dashed arrow of 19.0 joins their tips and is labelled as the gap. If warmth were even and the lower slope stayed the same, both winds would be 9.5 with no gap. Three influences sit in the middle. Uneven warmth creates the gap and adds slope aloft. Over one walk of 500 kilometres from the cold northwest to the warm southeast, 300 km east and 400 km south, the 850 hPa surface rises 40 metres in all and the 500 hPa surface rises 140 metres. The extra 100 metres aloft gives the gap of 19.0. Earth's spin supplies the turn, to the right in the north, to the left in the south and none at the equator. The same height maps in the south flip both winds. Ground drag adds a third force and diverts air near the ground toward low heights. At the bottom, in straight flow, the push toward low heights balances the turn and the wind follows the height lines. The heaviest arrow runs from this balance to the top and says that it sets each wind. The thin arrows from warmth and spin to the top are shortcuts through the balance. On a bend the two forces differ, so the air accelerates toward the centre of the bend. Three sketches all use the lower slope, which would give 9.5 in straight flow. Two share a frame marked radius 500 km. Around a low the turn is weaker than the push and the wind is 8.2. Around a high the turn is stronger and the wind is 12.6. A third sketch in its own dotted frame shows a high of radius 250 km as a dotted arc with no arrowhead, labelled no balance. No steady frictionless balance exists there, which does not mean calm air. As support for the labels, the colours match the other figures, with teal for 500 hPa and rust for 850 hPa. Berry goes with warmth and the gap, and indigo with spin and the turn." />

<a id="theory-7.1-p2"></a>
Start with the two winds at the top, which belong to our constructed case. The dashed arrow between their tips is the difference between them, in direction as well as speed. Uneven warmth creates it. To see how, picture the 850 hPa surface, which joins all the points where the pressure is 850 hPa. It is not level. Walk 500 km toward the warm side, which here means 300 km east and 400 km south. The 850 hPa surface rises 40 m along the way and the 500 hPa surface rises 140 m, because the air between them is warmer there and takes up more room. Neither surface is steepest along this walk, so the 40 and the 140 m do not give the two winds. The extra 100 m does give the gap of 19.0 m s⁻¹, because the warmth changes fastest this way. Spread the warmth evenly, leave the lower surface as it is, and the gap closes. Both levels then share the lower wind. The contrast from place to place matters here. How warm the air is overall does not.

<a id="theory-7.1-p3"></a>
The panel at the foot of the map shows how each wind is made. A push toward low heights meets a sideways turn that comes from Earth’s spin. Warmth and spin act on the wind through this balance, so their direct arrows to the top are shortcuts. Take the same maps to the Southern Hemisphere and both winds reverse. At the equator there is no turn to balance the push, so this method has no answer there, although the air can still move. On a bend the two forces no longer cancel, and around a tight high they allow no steady wind at all. We return to bends in [§7.1.2](#theory-7.1.2-p14). Near the ground, drag joins in and the wind leans toward low heights. The two winds at the top leave drag out. Neither one is a ground report, since even 850 hPa is about 1.5 km up. Each of them begins with the push toward low heights. How hard is that push?

<a id="theory-7.1.1"></a>
## 7.1.1 Pressure gradients, rotation and friction

<a id="theory-7.1.1-p1"></a>
Pressure falls with height, so a place where the 850 hPa surface sits high also has high pressure when you compare places at one fixed height. Air is pushed from the high part of a pressure surface toward the low part. We describe the surface by its [geopotential height](../thermodynamics/hydrostatic-balance.md#theory-1.4.1-p3) $Z$ in m. The push on each kilogram is the slope of $Z$ along the pressure surface times standard gravity, $g_0=9.80665$ m s⁻². At a fixed height you would need the pressure gradient and the density of the air. On a pressure surface the slope is enough. Our constructed 850 hPa surface is steepest from south to north, where it falls from 1525 to 1475 m across 500 km. The slanted walk above climbed less, 40 m, because it did not follow the steepest line. The full slope is one part in 10,000, and it pushes air north at $9.8\times10^{-4}$ m s⁻². On its own, an hour of that push would bring still air to 3.5 m s⁻¹.

<a id="theory-7.1.1-p2"></a>
The push does not act on its own, because we measure wind from a turning Earth. Seen from the ground, moving air is deflected sideways, to its right in the Northern Hemisphere and to its left in the Southern. This is the Coriolis effect. It changes the direction of the wind and leaves the speed alone. Its strength is the wind speed times the *Coriolis parameter* $f=2\Omega\sin\varphi$, where $\Omega=7.292115\times10^{-5}$ rad s⁻¹ is Earth’s rotation rate and $\varphi$ is the latitude [[2]](#stull "Stull (2017) · §10.3.4, p. 297, Eq. 10.16 · Coriolis parameter. Stull prints 7.292116 × 10⁻⁵ for the rotation rate. We use the WGS 84 value."). It is positive in the north, zero at the equator and negative in the south [[3]](#sp "Seinfeld & Pandis (2016) · Ch. 21, p. 896, Eq. 21.2 · Coriolis parameter and its sign in each hemisphere."). At 45° N, $f=1.031\times10^{-4}$ s⁻¹.

<a id="theory-7.1.1-p3"></a>
Let $x$ be the distance east and $y$ the distance north, in m. The air moves east at $u$ and north at $v$, in m s⁻¹, and $t$ is time in s. Drag adds the accelerations $F_x$ and $F_y$. Following the moving air [[2]](#stull "Stull (2017) · §10.4, p. 301, Eq. 10.23 · Horizontal equations of motion. We write the pressure term as a height slope."),

<a id="theory-7.1.1-eq1"></a>
[Equation 7.1.1.1](#theory-7.1.1-eq1)

$$
\begin{aligned}
\frac{du}{dt}&=-g_0\frac{\partial Z}{\partial x}+fv+F_x, \\[4pt]
\frac{dv}{dt}&=-g_0\frac{\partial Z}{\partial y}-fu+F_y .
\end{aligned}
$$

<a id="theory-7.1.1-p4"></a>
Every slope of $Z$ is taken along the pressure surface. Check the signs with our map. Heights fall toward the north, so $\partial Z/\partial y$ is negative and the push in the second line is positive, toward the north. Air moving east has positive $u$, and $-fu$ pulls it south, to its right. The two can cancel. At what speed? Divide the push by $f$ and you get 9.5 m s⁻¹. Air moving east at that speed, without drag, has no reason to speed up, slow down or turn. It runs along the height contours with the low heights on its left.

<details class="theory-proof">
<summary>Show full derivation · From a pressure gradient to a sloping surface</summary>

<a id="theory-7.1.1-p6"></a>
Let $p$ be the pressure in Pa, $z$ the height in m, $\rho$ the air density in kg m⁻³ and $g$ the local gravity in m s⁻². The usual pressure force per kilogram is $-(1/\rho)\,\partial p/\partial y$ with $z$ held fixed. Now step north along the pressure surface. The pressure stays the same, so the change from moving north and the change from moving up must cancel. Use [hydrostatic balance](../thermodynamics/hydrostatic-balance.md#theory-1.4.1-eq1), $\partial p/\partial z=-\rho g$, for the second one.

<a id="theory-7.1.1-eq2" tabindex="-1"></a>
[Equation 7.1.1.2](#theory-7.1.1-eq2) · A step along the pressure surface

$$
\begin{aligned}
0&=\left(\frac{\partial p}{\partial y}\right)_{z}+\frac{\partial p}{\partial z}\left(\frac{\partial z}{\partial y}\right)_{p}, \\[4pt]
-\frac{1}{\rho}\left(\frac{\partial p}{\partial y}\right)_{z}&=-g\left(\frac{\partial z}{\partial y}\right)_{p}=-g_0\left(\frac{\partial Z}{\partial y}\right)_{p}.
\end{aligned}
$$

<a id="theory-7.1.1-p7"></a>
The density has cancelled. The last step uses $g\,dz=g_0\,dZ$. The same argument eastward gives the first line of [Equation 7.1.1.1](#theory-7.1.1-eq1). We used vertical balance only. Whether push and turn also balance sideways is a separate question. The equation leaves out two small effects, the turning of vertical motion and the bending of latitude lines on a round Earth.

</details>

### Balance takes time and room

<a id="theory-7.1.1-p8"></a>
Air released from rest does not start out in balance. It first moves toward the low heights and turns as it picks up speed. With a fixed push and no drag it overshoots, then loops around the balanced wind for good, once every 16.9 hours at 45° [[2]](#stull "Stull (2017) · §10.5.1, pp. 303–304 · Inertial oscillation about the geostrophic wind."). After the first hour on our lower map it has moved 6.3 km north and only 0.8 km east. Balance is therefore a statement about air that has already adjusted. How far from balance can the air be? With no drag, the departure from the balanced wind equals the acceleration divided by $f$, and it points at right angles to the acceleration. Air whose wind changes by 1 m s⁻¹ in an hour along its path is 2.7 m s⁻¹ away from balance at 45°. The derivation below shows why.

<a id="theory-7.1.1-p9"></a>
Distance gives a similar test. Air that crosses a wind pattern of size $L$ at speed $V$ accelerates by about $V^2/L$. Compare that with the turn, $fV$. The ratio $V/(fL)$ is the *Rossby number*, and balance is a good guide when it is much smaller than one [[2]](#stull "Stull (2017) · §10.5.2, p. 306 · Rossby number as inertia over Coriolis force. The stricter condition, much less than one, is ours."). A wind of 10 m s⁻¹ that varies over 1000 km gives about 0.1 [[3]](#sp "Seinfeld & Pandis (2016) · Ch. 21, p. 897, unnumbered box · Order of magnitude of the terms at synoptic scale."). The length $L$ is the distance over which the wind itself changes. The 500 km on our maps is only the ruler we used to measure a slope. These surfaces are flat planes and we hold $f$ at its 45° value, so the wind is the same all over each map.

<details class="theory-proof">
<summary>Show full derivation · The first hour from rest</summary>

<a id="theory-7.1.1-p14"></a>
Take the lower map, with a steady push toward the north and no drag. Write $V_{\mathrm{geo}}$ for the balanced speed, 9.51 m s⁻¹, so that the push is $fV_{\mathrm{geo}}$. Start the air from rest at $t=0$ in [Equation 7.1.1.1](#theory-7.1.1-eq1). The velocity below satisfies both lines, as you can check by differentiating it. One more integration gives the distances.

<a id="theory-7.1.1-eq3" tabindex="-1"></a>
[Equation 7.1.1.3](#theory-7.1.1-eq3) · Velocity and distance after a start from rest

$$
\begin{aligned}
u&=V_{\mathrm{geo}}\left(1-\cos ft\right),\qquad v=V_{\mathrm{geo}}\sin ft, \\[4pt]
x&=V_{\mathrm{geo}}\left(t-\frac{\sin ft}{f}\right),\qquad y=\frac{V_{\mathrm{geo}}}{f}\left(1-\cos ft\right) .
\end{aligned}
$$

<a id="theory-7.1.1-p15"></a>
After an hour $ft=0.371$, which gives $x=0.8$ km and $y=6.3$ km. The motion repeats when $ft=2\pi$, after 16.9 hours at 45°. Its average over a full loop is $V_{\mathrm{geo}}$ toward the east. Here $\pi$ is the ratio of a circle’s circumference to its diameter.

<a id="theory-7.1.1-p16"></a>
The rule for the departure comes from the same equations. Let $u_{\mathrm{geo}}$ and $v_{\mathrm{geo}}$ be the components of the balanced wind. The push is then $-fv_{\mathrm{geo}}$ toward the east and $fu_{\mathrm{geo}}$ toward the north. Without drag, [Equation 7.1.1.1](#theory-7.1.1-eq1) becomes $du/dt=f(v-v_{\mathrm{geo}})$ and $dv/dt=-f(u-u_{\mathrm{geo}})$. The departure is therefore as long as the acceleration divided by $|f|$, at right angles to it. In the Northern Hemisphere it lies to the left of the acceleration.

</details>

### Drag lets the air lean toward the low

<a id="theory-7.1.1-p10"></a>
Near the ground, drag slows the air. A slower wind is turned less, the push gains the upper hand and the air drifts across the contours toward low heights [[4]](#lohmann "Lohmann & Mahrt (2026) · §4.6.4, p. 135, text and Eq. 4.59 · Surface friction and flow toward low pressure."). For a feel of the size, add a drag that would slow freely moving air by a factor of $e$ in 5.4 hours. That is a rate of half of $f$. On our lower map the balanced speed falls by 11%, from 9.5 to 8.5 m s⁻¹, and the wind swings 27° toward the low. We chose this strength to show the pattern. Real drag varies with height, and it is one reason a surface report is a poor guide to the wind above [[3]](#sp "Seinfeld & Pandis (2016) · Ch. 21, pp. 900–901, Fig. 21.7 · Three-force balance and turning with height near the ground.").

<details class="theory-proof">
<summary>Show full derivation · Three forces in balance</summary>

<a id="theory-7.1.1-p12"></a>
Let drag oppose the wind in proportion to its speed, with a rate $r$ in s⁻¹, so $F_x=-ru$ and $F_y=-rv$. Write $V=\sqrt{u^2+v^2}$ for the speed. As before, $V_{\mathrm{geo}}$ is the balanced speed without drag. On our lower map the push is $fV_{\mathrm{geo}}$, toward the north. Set both accelerations in [Equation 7.1.1.1](#theory-7.1.1-eq1) to zero.

<a id="theory-7.1.1-eq4" tabindex="-1"></a>
[Equation 7.1.1.4](#theory-7.1.1-eq4) · Speed and lean with a linear drag

$$
\begin{aligned}
0&=fv-ru, \\
0&=fV_{\mathrm{geo}}-fu-rv, \\[4pt]
u&=\frac{V_{\mathrm{geo}}}{1+(r/f)^2},\qquad v=\frac{r}{f}\,u, \\[4pt]
V&=\frac{V_{\mathrm{geo}}}{\sqrt{1+(r/f)^2}} .
\end{aligned}
$$

<a id="theory-7.1.1-p13"></a>
The wind leans toward the low by the angle whose tangent is $r/f$. For $r/f=0.5$ the angle is 26.6° and the speed falls by a factor of 0.894. For $r/f=0.1$ they are 5.7° and 0.995. The lean grows in step with $r$ and the slowing with $r^2$, so for weak drag the direction gives it away first. Stull divides the drag by the depth of the air it acts on. In neutral air it also grows with wind speed. In sunny, unstable air it does not, and his solution has the same form as ours [[2]](#stull "Stull (2017) · §10.5.3, pp. 307–308, Eqs. 10.38–10.42 · Boundary-layer wind with bulk drag.").

</details>

<a id="theory-7.1.1-p11"></a>
Higher up, away from the ground, drag often matters less. Leave it out, and two forces remain. Together they set one wind for each level.

<a id="theory-7.1.2"></a>
## 7.1.2 Geostrophic and thermal wind balance

<a id="theory-7.1.2-p1"></a>
Set the accelerations and the drag to zero. The wind that is left is the *geostrophic wind*, with components $u_{\mathrm{geo}}$ and $v_{\mathrm{geo}}$ and speed $V_{\mathrm{geo}}$ [[2]](#stull "Stull (2017) · §10.5.1, p. 303, Eq. 10.29 · Geostrophic wind on a pressure surface."),

<a id="theory-7.1.2-eq1"></a>
[Equation 7.1.2.1](#theory-7.1.2-eq1)

$$
u_{\mathrm{geo}}=-\frac{g_0}{f}\frac{\partial Z}{\partial y},\qquad
v_{\mathrm{geo}}=\frac{g_0}{f}\frac{\partial Z}{\partial x} .
$$

<a id="theory-7.1.2-p2"></a>
It blows along the height contours, faster where they crowd together. Now add the upper map. At the centre the 500 hPa surface is 5700 m high. Over 500 km it falls 130 m toward the north and rises 60 m toward the east. Check the direction yourself. Keep the low heights on the left and point along the contours, then compare with the arrows. For the speed, divide the height change along an edge by 500 km and multiply by $g_0/f=9.51\times10^{4}$ m s⁻¹. The fall toward the north gives the eastward wind, and here 130 m gives 24.7 m s⁻¹. The rise toward the east gives the northward wind, and 60 m gives 11.4.

<a id="theory-7.1.2-fig1"></a>
<img src="../../images/balanced-flow/charts.svg" width="415" alt="Two contour maps of pressure-surface height share the same 500 by 500 kilometre area, north up, with contours every 10 metres. The 500 hectopascal map is above the 850 hectopascal map. At 500 hectopascals, 19 closely spaced contours slant up to the right, 25 degrees north of east. Corner heights are 5605 metres northwest, 5665 northeast, 5735 southwest and 5795 southeast. Teal arrows follow the contours at 27.2 metres per second, and a path from the centre covers 98 kilometres in one hour. At 850 hectopascals, five widely spaced level contours run west to east. Height is 1475 metres along the north edge and 1525 along the south. Rust arrows point east at 9.5 metres per second, and a path from the centre covers 34 kilometres in the same hour. On both maps the lower heights lie to the left of the wind." />

**Figure 7.1.2.1.** Heights of two pressure surfaces over the same 500 km square in our constructed case at 45° N, with the 500 hPa map above the 850 hPa map. Contours are 10 m apart on both, so closer contours mean a faster wind, and lower heights lie on its left. Each arrow, and each line from an open circle, covers one hour of steady travel at map scale. The lines show where air goes and do not forecast an aerosol plume.

<a id="theory-7.1.2-p3"></a>
The upper wind is nearly three times as fast and points 25° to the left of the lower one.

| Pressure level | East, north (m s⁻¹) | Speed (m s⁻¹) | Comes from | East, north in 1 h (km) | Distance (km) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 850 hPa | 9.51, 0 | 9.51 | 270° | 34.2, 0 | 34.2 |
| 500 hPa | 24.72, 11.41 | 27.23 | 245° | 89.0, 41.1 | 98.0 |
| Upper minus lower | 15.22, 11.41 | 19.02 | | 54.8, 41.1 | 68.5 |

<a id="theory-7.1.2-p4"></a>
Use the lower wind for the upper tracer and after one hour you misplace it by the 68.5 km of the opening. Subtract the two speeds alone and you get 17.7 m s⁻¹, which misses the change of direction. The distances assume that each wind holds steady for the hour and that each tracer moves with the air on its own level. They say where the air goes. Particles that settle, mix or wash out need more than this.

### The warmer column is thicker

<a id="theory-7.1.2-p5"></a>
Why should the upper surface slope differently? In [§1.4](../thermodynamics/hydrostatic-balance.md#theory-1.4.1-eq3) we stacked one column of air. The distance between two pressure levels was proportional to the mean virtual temperature of the air between them. Now stand a warmer column beside it. The same two pressures lie farther apart there. Even if the lower surface were level, the upper one would tilt, and a tilt drives a wind.

<a id="theory-7.1.2-p6"></a>
Take the upper geostrophic wind and subtract the lower one. This difference between two winds is called the *thermal wind* [[2]](#stull "Stull (2017) · §11.6, pp. 346–347, Eqs. 11.14–11.16 · Thermal wind as the vector difference between two levels.") [[4]](#lohmann "Lohmann & Mahrt (2026) · §4.6.5, p. 136, Eqs. 4.61–4.62 · Differential form, with T read as virtual temperature."). Write $\Delta u$ and $\Delta v$ for its components. Level 1 is the lower level at pressure $p_1$, level 2 the upper one at $p_2$, and $\Delta Z=Z_2-Z_1$ is the thickness. $\overline{T}$ is the mean of the virtual temperature $T_{\mathrm{vir}}$ of §1.4, in K, taken over the logarithm of pressure between the levels, and $R_{\mathrm{dry}}=287.05$ J kg⁻¹ K⁻¹. Then

<a id="theory-7.1.2-eq2"></a>
[Equation 7.1.2.2](#theory-7.1.2-eq2)

$$
\begin{aligned}
\Delta u&=-\frac{g_0}{f}\frac{\partial\,\Delta Z}{\partial y}
=-\frac{R_{\mathrm{dry}}}{f}\ln\!\left(\frac{p_1}{p_2}\right)\frac{\partial\overline{T}}{\partial y}, \\[4pt]
\Delta v&=\frac{g_0}{f}\frac{\partial\,\Delta Z}{\partial x}
=\frac{R_{\mathrm{dry}}}{f}\ln\!\left(\frac{p_1}{p_2}\right)\frac{\partial\overline{T}}{\partial x} .
\end{aligned}
$$

<a id="theory-7.1.2-p7"></a>
No air has to move at the thermal wind. It is what you add to the lower wind to get the upper one. In the Northern Hemisphere it has the cold air on its left, just as the geostrophic wind has low heights on its left. In our case the air between the levels is 4200 m thick at the centre, with a mean of 270.4 K. Over 500 km it gets 3.86 K warmer toward the east and 5.15 K colder toward the north. Those few degrees make up the whole 19 m s⁻¹ between the levels.

<details class="theory-proof">
<summary>Show full derivation · From two columns to two winds</summary>

<a id="theory-7.1.2-p8"></a>
Start with the thickness from [Equation 1.4.1.3](../thermodynamics/hydrostatic-balance.md#theory-1.4.1-eq3) and replace the virtual temperature by its mean over $\ln p$. Both pressures are fixed, so only $\overline{T}$ can vary from place to place.

<a id="theory-7.1.2-eq3" tabindex="-1"></a>
[Equation 7.1.2.3](#theory-7.1.2-eq3) · Thickness and its slope

$$
\begin{aligned}
\Delta Z&=\frac{R_{\mathrm{dry}}\overline{T}}{g_0}\ln\!\left(\frac{p_1}{p_2}\right), \\[4pt]
\frac{\partial\,\Delta Z}{\partial y}&=\frac{R_{\mathrm{dry}}}{g_0}\ln\!\left(\frac{p_1}{p_2}\right)\frac{\partial\overline{T}}{\partial y} .
\end{aligned}
$$

<a id="theory-7.1.2-p9"></a>
Write [Equation 7.1.2.1](#theory-7.1.2-eq1) at both levels, with the same $f$, and subtract. The slopes of $Z_2$ and $Z_1$ combine into the slope of $\Delta Z$. Put in the second line above and its eastward twin to get [Equation 7.1.2.2](#theory-7.1.2-eq2). With $\ln(850/500)=0.5306$, a thickness that falls 80 m toward the north gives a temperature change of $-9.80665\times80/(287.05\times0.5306)=-5.15$ K.

<a id="theory-7.1.2-p10"></a>
Take the temperature slope along a pressure surface. At a fixed height it is a different number. The pressure surface slopes, so walking along it also takes you up or down through air whose temperature changes with height. Two maps also fix only the mean between the levels. The wind halfway up depends on how the temperature contrast is spread through it. And one sounding cannot supply a horizontal contrast at all.

</details>

### Change one thing and predict

<a id="theory-7.1.2-p11"></a>
The short program below computes both winds from the height changes on the two maps. It prints three cases, and the Knowledge graph has already prepared you for all of them. They are the maps at 45° N, the same maps at 45° S, and an upper surface with the slope of the lower one, so that the thickness is even. Before you read on, predict two more. First make the air between the levels colder toward the east, by changing `60.0` to `-60.0`. Then restore it and carry the maps to 5° N, by changing `latitude = 45.0` to `latitude = 5.0`. What happens to each wind, and would you believe the answer?

```python
import numpy as np

rotation_rate = 7.292115e-5  # rad/s
gravity = 9.80665  # m/s²
map_distance = 500e3  # m
travel_time = 3600.0  # s
latitude = 45.0  # degrees north

# Rows are 850 and 500 hPa. Columns are the height change toward east and north.
height_change = np.array([[0.0, -50.0], [60.0, -130.0]])  # m


def geostrophic_wind(height_change, latitude):
    """Return eastward and northward air velocity (m/s)."""
    coriolis_parameter = 2 * rotation_rate * np.sin(np.deg2rad(latitude))
    if coriolis_parameter == 0:
        raise ValueError("geostrophic balance is undefined at the equator")
    height_gradient = height_change / map_distance
    eastward_wind = -gravity * height_gradient[:, 1] / coriolis_parameter
    northward_wind = gravity * height_gradient[:, 0] / coriolis_parameter
    return np.column_stack((eastward_wind, northward_wind))


even_thickness = height_change[[0, 0]]  # give both levels the 850 hPa slope
cases = {
    f"{latitude:g} N": geostrophic_wind(height_change, latitude),
    f"{latitude:g} S, same maps": geostrophic_wind(height_change, -latitude),
    f"{latitude:g} N, even thickness": geostrophic_wind(
        even_thickness, latitude
    ),
}
for name, case_wind in cases.items():
    displacement = case_wind * travel_time / 1000  # km
    separation = np.linalg.norm(displacement[1] - displacement[0])
    print(name, (case_wind.round(2) + 0.0).tolist(), "m/s")
    print("  separation after one hour", separation.round(1), "km")
```

```text
45 N [[9.51, 0.0], [24.72, 11.41]] m/s
  separation after one hour 68.5 km
45 S, same maps [[-9.51, 0.0], [-24.72, -11.41]] m/s
  separation after one hour 68.5 km
45 N, even thickness [[9.51, 0.0], [9.51, 0.0]] m/s
  separation after one hour 0.0 km
```

<a id="theory-7.1.2-p12"></a>
In the south both winds reverse and the tracers separate just as far. With an even thickness the two levels share one wind and nothing separates. Now for your predictions. With the air colder toward the east, the lower wind stays as it was and the upper one swings to the other side, 24.72 m s⁻¹ east and 11.41 south. The separation is again 68.5 km. At 5° N the lower map asks for 77 m s⁻¹, although its slope is as gentle as before. Do not believe it. So close to the equator the turn is weak, and air would have to move about 8 times faster than at 45° to balance the same push. It would also respond far more slowly. The loop of [§7.1.1](#theory-7.1.1-p8) takes 137 hours at 5°, against 16.9 at 45°, and real maps do not hold still that long. The Rossby number gives no warning here, because the wind on our flat maps does not change with distance. The program prints a number all the same.

### How long do these winds last?

<a id="theory-7.1.2-p13"></a>
We held both winds steady for an hour. Is that fair? Suppose the temperature contrast is the same at every height between the levels, and nothing heats or cools the air on its way. The lower wind travels 34.2 km in the hour, through air that gets 3.86 K warmer over every 500 km toward the east. So it brings in air that is 0.26 K colder. The upper wind brings the same cooling, because the thermal wind, which we add to get from one to the other, blows along the temperature contours and carries no warmer or colder air in. On our flat maps the cooling is then the same everywhere. The thickness falls evenly and keeps its slope, so the difference between the two winds lasts, and so does the 68.5 km. That the lower map also holds still for the hour is our assumption. Over a day real maps move and change shape, and you would have to follow them.

### A bend changes the speed

<a id="theory-7.1.2-p14"></a>
Our contours were straight, and real ones bend. Around a low the air must keep curving inward, so the push has to beat the turn, and the wind runs slower than geostrophic. Around a high the turn has to beat the push, and the wind runs faster. Let $\kappa$ be the curvature of the air’s path in m⁻¹, one over the radius, positive around a low and negative around a high. Keep $V_{\mathrm{geo}}$ for the geostrophic speed that the same slope would give along a straight path. The steady speed $V$ on the bend, without drag, is the *gradient wind* [[2]](#stull "Stull (2017) · §10.5.2, pp. 304–306, Eqs. 10.31–10.36 · Gradient wind around lows and highs. We combine the two cases through the sign of the curvature."),

<a id="theory-7.1.2-eq4"></a>
[Equation 7.1.2.4](#theory-7.1.2-eq4)

$$
V=\frac{2V_{\mathrm{geo}}}{1+\sqrt{1+4\kappa V_{\mathrm{geo}}/|f|}} .
$$

<a id="theory-7.1.2-p15"></a>
Bend the lower wind of 9.5 m s⁻¹ and keep the push the same. The radius here belongs to the path of the air. It is a different length from the 500 km across our maps.

| Path of the air | Steady speed (m s⁻¹) |
| --- | ---: |
| Straight | 9.5 |
| Around a low, radius 500 km | 8.2 |
| Around a high, radius 500 km | 12.6 |
| Around a high, radius 250 km | none |

<a id="theory-7.1.2-p16"></a>
In the last row the square root has no real value. Around a high, the turn has to beat the push and also hold the air on its bend. Faster air is turned more, in step with its speed. The pull needed to hold the bend grows faster, with the square. On a circle this tight, the turn always falls short. For this push, the smallest steady circle around a high has a radius of 369 km at 45°. At 30° the turn is weaker and the limit grows to 738 km. The air does not stop. It can still move on a path that is unsteady or less curved.

<details class="theory-proof">
<summary>Show full derivation · The smallest circle around a high</summary>

<a id="theory-7.1.2-p17"></a>
Measure forces toward the inside of the bend around a low. The push is $|f|V_{\mathrm{geo}}$ inward and the turn is $|f|V$ outward. What is left must supply the inward acceleration $\kappa V^2$. Around a high both forces swap sides. The curvature changes sign with them, so the same line covers both.

<a id="theory-7.1.2-eq5" tabindex="-1"></a>
[Equation 7.1.2.5](#theory-7.1.2-eq5) · Balance on a bend

$$
\begin{aligned}
\kappa V^2&=|f|V_{\mathrm{geo}}-|f|V, \\[4pt]
V&=\frac{-|f|+\sqrt{f^2+4\kappa|f|V_{\mathrm{geo}}}}{2\kappa} .
\end{aligned}
$$

<a id="theory-7.1.2-p18"></a>
Multiply top and bottom by $|f|+\sqrt{f^2+4\kappa|f|V_{\mathrm{geo}}}$ to get [Equation 7.1.2.4](#theory-7.1.2-eq4). This is the root that returns to $V_{\mathrm{geo}}$ when the path straightens. The square root is real only if $\kappa V_{\mathrm{geo}}\geq-|f|/4$. Around a high the radius must therefore be at least $4V_{\mathrm{geo}}/|f|$, which is 368.8 km here. At that limit the wind is twice the geostrophic speed. You can see the shortfall directly. On a circle of radius $R_{\mathrm{path}}$ around a high, the turn minus the pull that holds the bend is $|f|V-V^2/R_{\mathrm{path}}$. It is largest at $V=|f|R_{\mathrm{path}}/2$, where it equals $f^2R_{\mathrm{path}}/4$. For 250 km that is $6.6\times10^{-4}$ m s⁻², less than the push of $9.8\times10^{-4}$.

</details>

### Back to Miami

<a id="theory-7.1.2-p19"></a>
Now try the method on air that somebody measured. The balloon supplies the wind. For the heights we use maps from the NCEP/NCAR Reanalysis 1, on a grid 2.5° apart [[5]](#r1 "NCEP/NCAR Reanalysis 1 · Geopotential height on pressure levels, 1 June 2013 00 UTC. Data from NOAA PSL, Boulder, Colorado."). The reanalysis combines observations with a weather model [[6]](#kalnay "Kalnay et al. (1996) · Abstract, §2 and §5d · A fixed system assimilates balloon and other observations into a global model."). We fitted a smooth surface to the 16 grid points nearest the station, at 850 and at 250 hPa, and read off its slope and curvature. For the bend of the path we used the bend of the contours. The derivation below lists the [heights and fits](#theory-7.1.2-p23).

| Wind over Miami | 850 hPa | 250 hPa | Change, 850 to 250 hPa |
| --- | ---: | ---: | ---: |
| Balloon | 114°, 3.4 m s⁻¹ | 272°, 23.1 m s⁻¹ | 275°, 26.3 m s⁻¹ |
| Geostrophic, from the map | 127°, 6.1 m s⁻¹ | 299°, 15.4 m s⁻¹ | 301°, 21.4 m s⁻¹ |
| Gradient, with the bend | 127°, 5.7 m s⁻¹ | 299°, 18.4 m s⁻¹ | 301°, 24.0 m s⁻¹ |

<a id="theory-7.1.2-p33"></a>
How far does each fall from the balloon? The numbers below are lengths of vector differences. The surface report, 3.6 m s⁻¹ from 95°, stands in for the wind at both levels, so it predicts no change between them.

| Distance from the balloon wind | 850 hPa | 250 hPa | Change, 850 to 250 hPa |
| --- | ---: | ---: | ---: |
| Surface report | 1.2 m s⁻¹ | 26.7 m s⁻¹ | 26.3 m s⁻¹ |
| Geostrophic | 2.9 m s⁻¹ | 11.7 m s⁻¹ | 11.9 m s⁻¹ |
| Gradient | 2.5 m s⁻¹ | 10.7 m s⁻¹ | 11.6 m s⁻¹ |

<a id="theory-7.1.2-p20"></a>
At 250 hPa the surface report is wrong by more than the whole wind, and the maps cut that error by more than half. At 850 hPa the order is reversed, and the surface report comes closest. The maps also show the change between the levels, from a light southeasterly to a stronger wind with a large westerly part, though they miss it by about 12 m s⁻¹.

<a id="theory-7.1.2-p21"></a>
At 250 hPa the maps still miss by half the wind. Could the bend make up for it? A bend changes only the speed along the contours, and 10.5 of the missing 11.7 m s⁻¹ point across them, toward low heights. We are not even sure which way the contours bend. Fit the nearest 9 grid points instead of 16 and the curvature changes sign, and the gradient wind drops from 18.4 to 14.4 m s⁻¹.

<a id="theory-7.1.2-p22"></a>
What else could it be? The balloon is a single point, 21 minutes before the time of the map, and the map is smoothed over hundreds of kilometres [[6]](#kalnay "Kalnay et al. (1996) · Abstract and §5c · Model resolution T62, about 210 km."). But the reanalysis also has a wind of its own, for the same hour and the same grid. At 250 hPa that wind already lies 7.9 m s⁻¹ from the one we read off its heights, nearly all of it toward low heights [[5]](#r1 "NCEP/NCAR Reanalysis 1 · Eastward and northward wind at 250 hPa, interpolated to the station, 1 June 2013 00 UTC. Data from NOAA PSL, Boulder, Colorado."). The size depends on the grid points we fit, but a gap toward low heights [remains for every choice we tried](#theory-7.1.2-p34). The reanalysis may have used this very balloon, so its wind is not an independent witness. Even so, the balloon’s place and time are unlikely to be the main cause. The balance itself leaves out drag and any air that speeds up, slows down or turns. At Miami’s latitude each 1 m s⁻¹ per hour of acceleration leaves a departure of 4.4 m s⁻¹, more than at 45°. To explain the whole miss of 11.7, the wind along the path would have to change by 2.7 m s⁻¹ every hour. One flight cannot tell us which missing piece matters, so we name none.

<a id="theory-7.1.2-p30"></a>
How typical is this pair? We looked at eight levels before choosing it. From 400 to 150 hPa the maps miss by 6.2 to 15.9 m s⁻¹, so 250 hPa is neither the best of these levels nor the worst. At 500 hPa both winds are weak and point almost opposite ways. The derivation lists [all eight](#theory-7.1.2-p31). From 700 hPa upward the maps come closer than the surface report every time, though at 700 hPa only just. The method finds the broad pattern of this flight. Its wind at any one level is a first estimate that can be wrong by half the wind or more.

<details class="theory-proof">
<summary>Show full derivation · Repeat the Miami numbers</summary>

<a id="theory-7.1.2-p23"></a>
The station is at 25.75° N, 80.3833° W, where $f=6.33605\times10^{-5}$ s⁻¹. Place each grid point at its distance east, $x$, and north, $y$, of the station. Let $\varphi_0$ and $\lambda_0$ be the latitude and longitude of the station, $\varphi$ and $\lambda$ those of the grid point, $\delta$ the angle between them seen from Earth’s centre and $a=6371$ km Earth’s radius. This projection keeps distances and directions from the station true.

<a id="theory-7.1.2-eq6" tabindex="-1"></a>
[Equation 7.1.2.6](#theory-7.1.2-eq6) · Azimuthal equidistant coordinates

$$
\begin{aligned}
\cos\delta&=\sin\varphi_0\sin\varphi+\cos\varphi_0\cos\varphi\cos(\lambda-\lambda_0), \\[4pt]
x&=\frac{a\,\delta}{\sin\delta}\cos\varphi\sin(\lambda-\lambda_0), \\[4pt]
y&=\frac{a\,\delta}{\sin\delta}\left[\cos\varphi_0\sin\varphi-\sin\varphi_0\cos\varphi\cos(\lambda-\lambda_0)\right] .
\end{aligned}
$$

<a id="theory-7.1.2-p29"></a>
These are the archived heights in m at 00 UTC on 1 June 2013, stored to the nearest metre.

| 850 hPa | 85° W | 82.5° W | 80° W | 77.5° W |
| --- | ---: | ---: | ---: | ---: |
| 30° N | 1563 | 1569 | 1573 | 1579 |
| 27.5° N | 1550 | 1554 | 1559 | 1566 |
| 25° N | 1539 | 1544 | 1548 | 1555 |
| 22.5° N | 1531 | 1539 | 1545 | 1552 |

| 250 hPa | 85° W | 82.5° W | 80° W | 77.5° W |
| --- | ---: | ---: | ---: | ---: |
| 30° N | 10920 | 10923 | 10913 | 10888 |
| 27.5° N | 10951 | 10946 | 10933 | 10912 |
| 25° N | 10975 | 10967 | 10955 | 10942 |
| 22.5° N | 10990 | 10986 | 10980 | 10972 |

<a id="theory-7.1.2-p24"></a>
Fit a quadratic surface with coefficients $c_0$ to $c_5$ by ordinary least squares, every point weighted equally. Measure $x$ and $y$ in units of 1000 km. The slopes and second derivatives at the station can then be read from the coefficients, and they give the curvature of the height contour.

<a id="theory-7.1.2-eq7" tabindex="-1"></a>
[Equation 7.1.2.7](#theory-7.1.2-eq7) · Fitted surface and contour curvature

$$
\begin{aligned}
Z&=c_0+c_1x+c_2y+c_3x^2+c_4xy+c_5y^2, \\[4pt]
Z_x&=c_1,\quad Z_y=c_2,\quad Z_{xx}=2c_3,\quad Z_{xy}=c_4,\quad Z_{yy}=2c_5, \\[4pt]
\kappa&=\frac{Z_{xx}Z_y^2-2Z_{xy}Z_xZ_y+Z_{yy}Z_x^2}{\left(Z_x^2+Z_y^2\right)^{3/2}} .
\end{aligned}
$$

| Fit | $c_0$ | $c_1$ | $c_2$ | $c_3$ | $c_4$ | $c_5$ | $\kappa$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 850 hPa, 4 × 4 | 1551.15 | 23.638 | 31.431 | 2.579 | −5.182 | 29.148 | +0.75 |
| 850 hPa, 3 × 3 | 1549.91 | 22.439 | 33.431 | 14.703 | −2.069 | 45.329 | +1.25 |
| 250 hPa, 4 × 4 | 10952.76 | −48.398 | −86.958 | −48.332 | −25.816 | −7.735 | −0.56 |
| 250 hPa, 3 × 3 | 10950.58 | −52.525 | −85.244 | −24.713 | −75.188 | 1.683 | +0.32 |

<a id="theory-7.1.2-p25"></a>
Coefficients are in m per power of 1000 km and $\kappa$ is per 1000 km. The 3 × 3 fit drops the row at 30° N and the column at 85° W. Convert the slopes to m per m before using [Equation 7.1.2.1](#theory-7.1.2-eq1). Convert $\kappa$ to m⁻¹ before using [Equation 7.1.2.4](#theory-7.1.2-eq4), and lay the resulting speed along the geostrophic wind. We use the curvature of the contours for that of the air’s path. The two agree only if the pattern holds still.

<a id="theory-7.1.2-p26"></a>
To turn a report into components, multiply the speed by minus the sine of its direction for the eastward part and by minus the cosine for the northward part. The balloon was released at 23:01 UTC. It reached 850 hPa after 5 min 31 s and 250 hPa after 37 min 38 s, when it had drifted about 12 km east [[1]](#igra "Durre et al. (2016) · IGRA v2.2, station USM00072202, nominal 1 June 2013 00 UTC · Entries at 850 and 250 hPa, elapsed time and wind.").

| East, north (m s⁻¹) | 850 hPa, 4 × 4 | 850 hPa, 3 × 3 | 250 hPa, 4 × 4 | 250 hPa, 3 × 3 |
| --- | ---: | ---: | ---: | ---: |
| Balloon | −3.11, 1.38 | −3.11, 1.38 | 23.09, −0.81 | 23.09, −0.81 |
| Geostrophic | −4.86, 3.66 | −5.17, 3.47 | 13.46, −7.49 | 13.19, −8.13 |
| Gradient | −4.56, 3.43 | −4.66, 3.13 | 16.06, −8.94 | 12.29, −7.57 |
| Balloon minus geostrophic | 1.76, −2.28 | 2.07, −2.09 | 9.63, 6.68 | 9.89, 7.32 |
| Balloon minus gradient | 1.45, −2.05 | 1.55, −1.74 | 7.03, 8.13 | 10.79, 6.77 |

<a id="theory-7.1.2-p27"></a>
Subtract the components before you round, and never subtract the speeds. At 250 hPa the speeds differ by only 7.7 m s⁻¹ while the vectors differ by 11.7. Rounding the stored heights to 1 m usually moves the geostrophic wind by about 0.2 m s⁻¹ or less and does not reverse the curvature in either fit. The disagreement between the fits comes from the choice of grid points. For the temperature contrast, subtract $c_1$ and $c_2$ at 850 hPa from those at 250 hPa in the 4 × 4 fit and use [Equation 7.1.2.3](#theory-7.1.2-eq3) with $\ln(850/250)=1.2238$. The air between the levels gets colder toward the north and east, by 1.7 and 1.0 K over 500 km. In our constructed case the contrast toward the north was about three times as strong, 5.15 K, and the air got warmer toward the east. The Miami contrast restates the two maps and does not check them.

<a id="theory-7.1.2-p34"></a>
The reanalysis wind at 250 hPa, interpolated to the station, blows at 18.43 m s⁻¹ toward the east and −1.38 toward the north. Subtract the 4 × 4 geostrophic wind and 4.97 and 6.11 remain, a length of 7.9 m s⁻¹, of which 7.8 point toward low heights. With each of the 13 blocks of points described below, that last part stays between 5.5 and 11.9 m s⁻¹.

<a id="theory-7.1.2-p31"></a>
We chose 850 and 250 hPa after seeing the results at all eight levels below, each with the 4 × 4 fit.

| Level | Balloon | Geostrophic | Miss, geostrophic (m s⁻¹) | Miss, surface report (m s⁻¹) |
| --- | ---: | ---: | ---: | ---: |
| 850 hPa | 114°, 3.4 m s⁻¹ | 127°, 6.1 m s⁻¹ | 2.9 | 1.2 |
| 700 hPa | 110°, 2.4 m s⁻¹ | 138°, 2.9 m s⁻¹ | 1.3 | 1.4 |
| 500 hPa | 250°, 2.1 m s⁻¹ | 92°, 0.3 m s⁻¹ | 2.4 | 5.6 |
| 400 hPa | 258°, 7.8 m s⁻¹ | 325°, 4.1 m s⁻¹ | 7.2 | 11.3 |
| 300 hPa | 259°, 21.6 m s⁻¹ | 304°, 10.9 m s⁻¹ | 15.9 | 25.1 |
| 250 hPa | 272°, 23.1 m s⁻¹ | 299°, 15.4 m s⁻¹ | 11.7 | 26.7 |
| 200 hPa | 280°, 28.2 m s⁻¹ | 298°, 19.7 m s⁻¹ | 11.1 | 31.8 |
| 150 hPa | 290°, 22.5 m s⁻¹ | 306°, 20.9 m s⁻¹ | 6.2 | 26.0 |

<a id="theory-7.1.2-p32"></a>
The choice of grid points matters too. We repeated the fit at 250 hPa for all 13 blocks of 3 × 3 or 4 × 4 points that enclose the station. The geostrophic wind then ranges from 13.7 to 17.1 m s⁻¹ and from 292° to 315°. Many of these blocks put the station near an edge, so take the range as a stress test and not as an error bar.

</details>

<a id="theory-7.1.2-p28"></a>
So far each wind has belonged to one place and one moment. Would the same balance explain the winds that circle the whole globe?

<a id="theory-7.1.3"></a>
## 7.1.3 Global circulation

<a id="theory-7.1.3-p1"></a>
Change the subject from one evening to an average over months or years. Between about 40° N and 40° S, Earth absorbs more sunlight over a year than it sends out as infrared radiation. Nearer the poles it sends out more than it absorbs [[3]](#sp "Seinfeld & Pandis (2016) · Ch. 21, p. 891 and Fig. 21.1, p. 892 · Annual mean absorbed solar and emitted infrared radiation by latitude."). That keeps the tropics warm and the poles cold. Air and ocean carry heat poleward and soften the contrast without removing it. We know what a contrast in warmth does to the wind.

<a id="theory-7.1.3-p2"></a>
Where the air is colder toward the pole, [Equation 7.1.2.2](#theory-7.1.2-eq2) adds a wind from the west with height. It does so in both hemispheres, because in the south the temperature slope and $f$ both change sign [[3]](#sp "Seinfeld & Pandis (2016) · Ch. 21, p. 903, Eqs. 21.20–21.22 · Westerly shear in both hemispheres when air cools toward the pole."). The jet streams of the upper troposphere blow from the west, as this leads us to expect. In winter the subtropical jets reach about 40–80 m s⁻¹ [[2]](#stull "Stull (2017) · §11.8.2, p. 361 · Typical winter speeds of the subtropical jet.").

### Balance is blind to the overturning

<a id="theory-7.1.3-p3"></a>
There is another half to the circulation. For much of the year, air in the main Hadley cell rises on the summer side of the equator and sinks in the subtropics on the winter side. Between the two it moves north or south at about 3 m s⁻¹, poleward along the top of the winter side and back along the bottom [[2]](#stull "Stull (2017) · §11.2.3, pp. 332–333 · Seasonal Hadley cell, its ascent, descent and meridional speed."). Can we read it from a height map? Follow one pressure surface all the way around a circle of latitude and average the northward geostrophic wind. Angle brackets mark this average around the circle. Away from the equator, and where no mountain cuts the surface,

<a id="theory-7.1.3-eq1"></a>
[Equation 7.1.3.1](#theory-7.1.3-eq1)

$$
\langle v_{\mathrm{geo}}\rangle=0 .
$$

<a id="theory-7.1.3-p4"></a>
The northward wind needs a slope toward the east. Go once around the globe and you are back at the height you started from, so the climbs and descents cancel. The average east–west wind has no such rule, and jets can circle the whole Earth. So the balanced wind can describe much of a weather map and still show nothing of the average flow toward the pole. That flow is part of the departure from the balanced wind.

<details class="theory-proof">
<summary>Show full derivation · Once around a circle of latitude</summary>

<a id="theory-7.1.3-p7"></a>
A step $d\lambda$ of longitude, in radians, covers a distance $dx=a\cos\varphi\,d\lambda$ at latitude $\varphi$, where $a=6371$ km is Earth’s radius. The whole circle is $2\pi$ radians. Put this into [Equation 7.1.2.1](#theory-7.1.2-eq1) and average around the circle. Both $f$ and $\cos\varphi$ are constant there.

<a id="theory-7.1.3-eq2" tabindex="-1"></a>
[Equation 7.1.3.2](#theory-7.1.3-eq2) · Average of an eastward slope

$$
\begin{aligned}
\langle v_{\mathrm{geo}}\rangle&=\frac{1}{2\pi}\int_0^{2\pi}\frac{g_0}{f\,a\cos\varphi}\frac{\partial Z}{\partial\lambda}\,d\lambda \\[4pt]
&=\frac{g_0}{2\pi f\,a\cos\varphi}\left[Z(2\pi)-Z(0)\right]=0 .
\end{aligned}
$$

<a id="theory-7.1.3-p8"></a>
The last step needs one pressure, one latitude, $f\neq0$, a latitude short of the pole and heights that run unbroken around the circle. If a mountain range cuts through the pressure surface, the two ends of the gap can sit at different heights and the average need not vanish.

</details>

<a id="theory-7.1.3-p5"></a>
The overturning and the jets are linked all the same. At 15° N, a poleward flow of 3 m s⁻¹ is turned toward the east at $1.1\times10^{-4}$ m s⁻². Unopposed for a day, that would add 9.8 m s⁻¹ of wind from the west. Pressure forces, drag and large eddies oppose it. Now imagine the whole trip without them. Air that left the equator in a trade wind of 7 m s⁻¹ from the east would keep its angular momentum and reach about 125 m s⁻¹ at 30°, well above the observed jets [[2]](#stull "Stull (2017) · §11.8.2, p. 361, Eq. 11.19 and Fig. 11.41 · Angular momentum estimate from an initial wind of −7 m s⁻¹ and why observed jets are slower.").

### An average is nobody’s path

<a id="theory-7.1.3-p6"></a>
In the middle latitudes those eddies are the travelling highs and lows of daily weather. They carry much of the heat toward the poles, and on any one day the wind need not look like the average [[3]](#sp "Seinfeld & Pandis (2016) · Ch. 21, pp. 892–894, Fig. 21.2 · Schematic cells, daily weather and heat transport by midlatitude eddies."). The Ferrel cell, the middle cell in pictures of the circulation, is a weak average over jets that meander north and south [[2]](#stull "Stull (2017) · §11.2.3, p. 333 · Ferrel cell as a zonal average over meandering jets."). What keeps these winds moving against drag? On a pressure surface, the push toward lower heights does no work on air flowing along the contours. It supplies energy when the air crosses toward lower heights [[7]](#wh "Wallace & Hobbs (2006) · p. 299, Eq. 7.42 · The component of wind down the geopotential gradient gains kinetic energy from pressure work."). A zero average can also hide a real transport. Suppose air moves north at 10 m s⁻¹ around half of a latitude circle and south at 10 around the other half. Let the northward air carry 20 µg m⁻³ of aerosol and the southward air 10. The mean wind is zero, and yet the average transport is 50 µg toward the north through each square metre every second. To follow a plume, use the winds of its own days.

### Which wind carries the aerosol?

<a id="theory-7.1.3-p9"></a>
We asked why one column could send a tracer two ways. Each pressure surface has its own slope, so each level has its own balanced wind, and uneven warmth in the air between makes the slopes differ. Near the ground drag changes the wind as well, and no real wind is exactly in balance. Over Miami the surface report was the closest guide 1.5 km up and failed at 11 km. There the maps did better and still missed by half the wind. Is there anything better than a slope? The reanalysis wind was 4.7 m s⁻¹ from the balloon at 250 hPa and 2.1 at 850 hPa [[5]](#r1 "NCEP/NCAR Reanalysis 1 · Eastward and northward wind on pressure levels, interpolated to the station, 1 June 2013 00 UTC. Data from NOAA PSL, Boulder, Colorado."). It may have used that balloon. And it has to be the wind [of the day](#theory-7.1.3-p6), because an average can hide the transport.

> Ask for the wind at the height and hour of the aerosol, measured or from an analysis. If you have only heights and are well away from the equator, the slope of that pressure surface gives a first estimate. Over Miami it missed by half the wind at 250 hPa. A surface report describes the air near the ground, and it cannot tell you how far up it holds.

<a id="theory-7.1.3-p10"></a>
Once you have chosen a wind, [prescribed transport](prescribed-transport.md) moves a puff with it. Our winds changed direction with height. In [this example](../../studies/examples/gas-transport/turning_sounding.py) the wind changes direction with time instead. In both cases nothing mixed between levels. Real levels trade air with their neighbours, and a particle that is mixed from 850 to 500 hPa changes winds on the way. What stirs one level into another, and how deep does the stirring reach? [Section 7.2](boundary-layer.md) takes up that question.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="igra"></a>
[1] Imke Durre, Xungang Yin, Russell S. Vose, Scott Applequist, Jeff Arnfield, Bryant Korzeniewski and Bruce Hundermark (2016). *Integrated Global Radiosonde Archive (IGRA), Version 2*. NOAA National Centers for Environmental Information. [doi:10.7289/V5X63K0Q](https://doi.org/10.7289/V5X63K0Q). Version 2.2, station USM00072202, nominal 1 June 2013 00 UTC, accessed 22 December 2026. [Station file](https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/USM00072202-data.txt.zip). We use the surface entry at 1016.14 hPa and the entries at eight pressure levels from 850 to 150 hPa. The format has no quality flag for wind, and the files we checked do not give the height or averaging time of the surface reading. Return to [the two winds](#theory-7.1-p1) or [the timing](#theory-7.1.2-p26).

<a id="stull"></a>
[2] Roland Stull (2017). [*Practical Meteorology: An Algebra-based Survey of Atmospheric Science*](https://www.eoas.ubc.ca/books/Practical_Meteorology/), version 1.02b. University of British Columbia. Checked with the [list of reported errata](https://www.eoas.ubc.ca/books/Practical_Meteorology/prmet102/prmet-errata-2017-v1.02.html). P. 297, Eq. 10.16. P. 301, Eq. 10.23. Pp. 303–306, Eqs. 10.29 and 10.31–10.36. Pp. 307–308, Eqs. 10.38–10.42. Pp. 332–333. Pp. 346–347, Eqs. 11.14–11.16. P. 361, Eq. 11.19 and Fig. 11.41. Return to [the Coriolis parameter](#theory-7.1.1-p2), [the equations of motion](#theory-7.1.1-p3), [the adjustment](#theory-7.1.1-p8), [the Rossby number](#theory-7.1.1-p9), [bulk drag](#theory-7.1.1-p13), [the geostrophic wind](#theory-7.1.2-p1), [the thermal wind](#theory-7.1.2-p6), [the gradient wind](#theory-7.1.2-p14), [the jets](#theory-7.1.3-p2), [the Hadley cell](#theory-7.1.3-p3), [angular momentum](#theory-7.1.3-p5) or [the Ferrel cell](#theory-7.1.3-p6).

<a id="sp"></a>
[3] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). Chapter 21, pp. 891–894, Figs. 21.1–21.2, pp. 896–897, Eq. 21.2, pp. 900–901, Fig. 21.7, and p. 903, Eqs. 21.20–21.22. Return to [the sign of the turn](#theory-7.1.1-p2), [the order of magnitude](#theory-7.1.1-p9), [the wind near the ground](#theory-7.1.1-p10), [the radiation budget](#theory-7.1.3-p1), [westerlies in both hemispheres](#theory-7.1.3-p2) or [daily weather](#theory-7.1.3-p6).

<a id="lohmann"></a>
[4] Ulrike Lohmann and Fabian Mahrt (2026). *An Introduction to Clouds*, 2nd ed. Cambridge University Press. [doi:10.1017/9781009485654](https://doi.org/10.1017/9781009485654). §4.6.4, p. 135, text and Eq. 4.59. §4.6.5, p. 136, Eqs. 4.61–4.62. Return to [surface drag](#theory-7.1.1-p10) or [the thermal wind](#theory-7.1.2-p6).

<a id="r1"></a>
[5] NCEP/NCAR Reanalysis 1. Geopotential height and wind on pressure levels, 1 June 2013 00 UTC, accessed 22 December 2026. NCEP/NCAR Reanalysis 1 data provided by the NOAA PSL, Boulder, Colorado, USA, from their website at [psl.noaa.gov](https://psl.noaa.gov). [Height file for 2013](https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis/pressure/hgt.2013.nc.html). The wind files `uwnd` and `vwnd` sit beside it. Zero-based indices are time 604, levels 2 for 850 hPa and 8 for 250 hPa, latitudes 24–27 and longitudes 110–113. The table of eight levels uses levels 2, 3 and 5 to 10. The 13 blocks at 250 hPa lie within latitudes 23–28 and longitudes 109–114. Return to [the height maps](#theory-7.1.2-p19), [the analysed wind](#theory-7.1.2-p22) or [the closing comparison](#theory-7.1.3-p9).

<a id="kalnay"></a>
[6] Eugenia Kalnay and coauthors (1996). “The NCEP/NCAR 40-Year Reanalysis Project.” *Bulletin of the American Meteorological Society* 77(3), 437–471. [doi:10.1175/1520-0477(1996)077<0437:TNYRP>2.0.CO;2](https://doi.org/10.1175/1520-0477%281996%29077%3C0437%3ATNYRP%3E2.0.CO%3B2). Read in [NOAA’s text copy](https://www.cpc.ncep.noaa.gov/products/tools/cdrom/bams96/BAMSPAPR.ASC), abstract, §2, §5c and §5d. Return to [the height maps](#theory-7.1.2-p19) or [what is in the difference](#theory-7.1.2-p22).

<a id="wh"></a>
[7] John M. Wallace and Peter V. Hobbs (2006). *Atmospheric Science: An Introductory Survey*, 2nd ed. Academic Press. [ISBN 9780127329512](https://books.google.com/books?vid=ISBN9780127329512). P. 299, Eq. 7.42. Return to [pressure work](#theory-7.1.3-p6).
