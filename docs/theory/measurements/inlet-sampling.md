---
theorySection: true
theorySymbols:
  n: number-spectrum@theory-10.1.1-p2
  D: diameter@theory-10.1.1-p2
  η: local-sampling-efficiency@theory-10.1.1-p3
  U: local-air-speed@theory-10.1.1-p7
  τ: local-relaxation-time@theory-10.1.1-p5
  ρ: local-density@theory-10.1.1-p33
  C: local-slip-correction@theory-10.1.1-p33
  μ: local-air-viscosity@theory-10.1.1-p33
  K: local-inertia-weight@theory-10.1.1-p8
  L: local-tube-length@theory-10.1.1-p13
  w: local-settling-speed@theory-10.1.1-p13
  g: local-gravitational-acceleration@theory-10.1.1-p13
  ε: local-fall-number@theory-10.1.1-p13
  π: local-circle-constant@theory-10.1.1-p37
  s: local-sideways-position@theory-10.1.1-p15
  θ: local-chord-angle@theory-10.1.1-p16
  φ: local-emptied-chord-angle@theory-10.1.1-p16
  κ: local-particle-diffusivity@theory-10.1.1-p17
  k: local-boltzmann-constant@theory-10.1.1-p17
  T: local-temperature@theory-10.1.1-p17
  Q: local-volumetric-flow@theory-10.1.1-p17
  ξ: local-diffusion-number@theory-10.1.1-p17
  N: number-concentration@theory-10.1.2-p4
  r: local-tube-radial-position@theory-10.1.1-p19
  z: local-distance-along-tube@theory-10.1.1-p19
  ζ: local-scaled-distance@theory-10.1.1-p19
  y: local-particle-count@theory-10.1.2-p4
  t: local-time@theory-10.1.2-p4
  p: local-air-pressure@theory-10.1.3-p4
  σ: local-standard-uncertainty@theory-10.1.4-p1
description: Follow particles of three sizes from the wind through an inlet and a tube to a counter, calculate the fraction that arrives, and learn what the record can say about the air outside.
---

# 10.1 From ambient population to instrument inlet

<a id="theory-10.1"></a>
<a id="theory-10.1-fig1"></a>
![Particles of three sizes enter the inlet of a horizontal sampling tube that leads to a detector. Large particles settle to the floor of the tube, small ones diffuse to its wall and middle sizes reach the detector. Below, the fraction that enters the inlet and gets through is near one for middle sizes. It falls away for the smallest and the largest, and the area above the curve is labeled as lost.](../../images/inlet-sampling/toc.svg)

<a id="theory-10.1-p1"></a>
Which particles reach the detector? Stand an inlet in a 4 m s⁻¹ wind and draw 8 L min⁻¹ through 5 m of horizontal tube, 10 mm across. For spheres 0.1 µm in diameter, the air leaving the tube carries **99.5%** of the ambient concentration. That fraction is the *efficiency* at that size. At 3 nm it is **66%**, because diffusion takes the rest to the wall. At 10 µm it is **20%**. The wind crowds a few extra particles into the inlet, then gravity takes most of them to the floor. What leaves the tube is the ambient population multiplied by a curve that depends on size. Change the wind, the flow or the tube and that curve changes, while the air outside stays the same. To recover the air, subtract the counts seen when the inlet draws filtered air, then divide by the efficiency at each size. Do this only where enough particles arrive. Suppose the air holds five 10 µm particles per liter, and a counter takes 1 of the 8 L min⁻¹. In ten minutes it counts about ten, where a tube without losses would give 50.

## Knowledge graph

<a id="theory-10.1-fig2"></a>
![Concept map centered on reported concentration equals ambient times inlet, line and counter fractions at one size, for independent losses. The product is near one from tens of nanometers to about 1 µm and falls at both ends: labels name an assumed counter as the cause of the small-size cut and the inlet plus line as the cause of the large-size cut. Wind speed and particle size set inertia at the inlet. Coarse particles read high when wind outruns the inlet flow and low when it lags, and some strike the wall just inside. In the line, large particles settle and small ones diffuse; slower flow means more loss, and drying shifts size. One flow sets both, and line volume divided by flow sets the time lag. Three bar groups compare causes of fewer coarse counts at 1, 3 and 5 µm: tripling line length leaves 0.97, 0.80 and 0.44, and settling in the air leaves a similar 0.96, 0.74 and 0.44, so it mimics the line. A uniform decline leaves 0.44 at each size and does not. The reported fraction sets expected counts: 15 minus 4 blank counts gives 11 ± 4.4. On an axis of net counts, that result lies above the 6.2 mark, so it is detected; a second mark at 14.8 is the level to plan for next time. Low values stay in the time average, and flagged gaps at peaks bias it low.](../../images/inlet-sampling/graph.svg)

<a id="theory-10.1-p2"></a>
Follow the air through the map. At the inlet, particles with enough inertia to leave the streamlines feel the difference between wind and suction. A wind faster than the inlet flow makes the coarse concentration too high, and a slower one makes it too low. Next comes the *line*, the tube between inlet and counter. There large particles fall to the floor, small ones wander to the wall, and drying can shift every size. One flow sets both the inlet bias and the line losses. At the center, inlet, line and counter fractions multiply the ambient concentration at one size to give what is reported. That fraction sets how many counts to expect, and the blank must come off before we judge them. Counts become a time average, which stays honest only if we keep low values in. It lags the air outside by the volume of the line divided by the flow. At the top right, three causes lower the coarse counts. A uniform decline in the air looks different from a longer line, because it cuts every size alike. Settling in the air also takes the largest first, so it can mimic a longer line. How much does each step change our sample, starting with the wind at the inlet?

<a id="theory-10.1.1"></a>
## 10.1.1 Sampling geometry and transport

<a id="theory-10.1.1-p1"></a>
Keep one apparatus in mind for the whole section. A sharp-edged inlet faces straight into a wind of 4 m s⁻¹. It opens into a smooth, straight, horizontal, electrically conducting tube, the line, of inner diameter $D_{\text{tube}}=10$ mm and length 5 m. A pump draws 8 L min⁻¹, measured at the temperature and pressure of the tube, 298.15 K and 101,325 Pa. The air outside is at the same conditions. The particles are dry spheres of density 1000 kg m⁻³. They stick when they touch the wall, and they neither grow, evaporate nor collide on the way.

<a id="theory-10.1.1-p2"></a>
Let $n(D)$ be the [number concentration per unit diameter](../properties/size-distributions.md#theory-3.1.1-p1) $D$, in particles per cubic meter of air per meter of diameter, or m⁻⁴. Every concentration here refers to the same volume of air at the ambient temperature and pressure, except where we convert to standard conditions in [Section 10.1.3](#theory-10.1.3-p4). Inertia and settling depend on the [aerodynamic diameter](../properties/equivalent-diameters.md#theory-3.4.2-p1), the diameter of a sphere of density 1000 kg m⁻³ that settles as fast as the particle. Diffusion depends on the [mobility diameter](../properties/equivalent-diameters.md#theory-3.4.2-p10), the diameter of a sphere with the same drag per unit speed. For our spheres both equal $D$. For other particles, use the matching diameter in each factor below.

<a id="theory-10.1.1-p3"></a>
Three things must happen before a particle is recorded. It gets through the inlet, survives the line and triggers the detector. Give each step an efficiency $\eta$, the dimensionless ratio of the concentration after the step to the concentration before it. (Section 3.4 kept $\eta$ for the detector alone.) Each step can act only on the particles the previous one left, so the concentrations in between cancel and the ratios multiply. This works at one size, if a step treats those particles the same whatever happened to them before. Sampling texts multiply the inlet and line factors in this way [[1]](#vdw "von der Weiden et al. (2009) · p. 481, Eqs. 2–3, and p. 483, Eq. 20 · Inlet efficiency as a product over sampling and transport steps."), and we add the detector. The last two factors cannot exceed 1. The inlet factor can, because an inlet can collect large particles from air that never enters it. For paired samplers, check [which losses differ between the indoor and outdoor lines](../indoor/entry-air-exchange.md#theory-19.1.2-p17).

<a id="theory-10.1.1-eq1"></a>
[Equation 10.1.1.1](#theory-10.1.1-eq1) · From the air to the record

$$
n_{\text{record}}(D)=\eta_{\text{inlet}}(D)\,\eta_{\text{line}}(D)\,\eta_{\text{det}}(D)\,n_{\text{ambient}}(D).
$$

### Does the wind push extra particles in?

<a id="theory-10.1.1-p7"></a>
The pump moves air through the tube at a mean speed $U=1.70$ m s⁻¹. The wind arrives faster, at $U_0=4$ m s⁻¹, so some of the air heading for the opening must turn aside. Small particles turn with it. A large one keeps going and enters without its air, which raises the concentration at the opening. If the inlet instead draws faster than the wind, air bends inward, large particles overshoot and the sample is depleted [[2]](#fuks58 "Fuks (1958 translation) · §32, p. 178 · Direction of the error when the suction and wind speeds differ."). At equal speeds, called *isokinetic* sampling, a thin-walled inlet aligned with the wind has no such bias at any size.

<a id="theory-10.1.1-p5"></a>
How large is large? For this inlet, a few micrometers. The wind raises the concentration at the opening by 0.4% at 1 µm and by 30% at 10 µm. What matters is the [relaxation time](../properties/drag-inertia-settling.md#theory-3.3.2-p2) $\tau$, in s, which says how long a particle keeps its own velocity when the air changes direction.

<a id="theory-10.1.1-eq2"></a>
[Equation 10.1.1.2](#theory-10.1.1-eq2) · Relaxation time

$$
\tau=\frac{\rho_0D^2C}{18\mu}.
$$

<a id="theory-10.1.1-p33"></a>
Here $\rho_0=1000$ kg m⁻³ is the reference density in the aerodynamic diameter, which our particles share, and $\mu=1.837\times10^{-5}$ Pa s is the air viscosity. The dimensionless [slip correction](../properties/drag-inertia-settling.md#theory-3.3.1-eq1) $C$ allows for the weaker drag on particles not much larger than the mean free path of air, 66.5 nm here. At 10 µm the slip correction is 1.02. These values are for 298.15 K. Section 3.3 used the density and viscosity of slightly cooler air, near the 293.15 K of Section 3.5, so it found a settling speed of 3.06 mm s⁻¹ for a 10 µm sphere where we find 3.01.

<a id="theory-10.1.1-p8"></a>
The Stokes number, Stk, compares the distance a particle coasts, $\tau U_0$, with the inner diameter of the inlet. *Aspiration* compares the plane of the opening with the ambient air. Divide the particles that cross the opening each second by the air flow into the inlet, then divide by the ambient concentration [[3]](#baron "Baron (2016) · p. AE-8 · Aspiration efficiency as the concentration at the inlet plane over the ambient concentration."). It stays at 1 when particles follow the air. Particles that fly straight instead cross the opening at the wind speed. Per unit area, their number each second is $U_0$ times the ambient concentration, while the air flow is only $U$. Aspiration is then $U_0/U$. Belyaev and Levin fitted the path between those limits [[1]](#vdw "von der Weiden et al. (2009) · p. 482, Eq. 5 · Belyaev–Levin aspiration fit, with the wind speed and the inner diameter in the Stokes number. We use the density that matches the aerodynamic diameter."). In their fit, $K$ grows with the Stokes number and sets how far aspiration has moved from 1 toward $U_0/U$.

<a id="theory-10.1.1-eq3"></a>
[Equation 10.1.1.3](#theory-10.1.1-eq3) · Aspiration into a thin-walled inlet facing the wind

$$
\begin{aligned}
\mathrm{Stk}&=\frac{\tau U_0}{D_{\text{tube}}},\qquad
K=\left(2+0.617\,\frac{U}{U_0}\right)\mathrm{Stk},\\
\eta_{\text{asp}}&=1+\left(\frac{U_0}{U}-1\right)\frac{K}{1+K}.
\end{aligned}
$$

<a id="theory-10.1.1-p9"></a>
Our speed ratio $U_0/U$ is 2.36. At 10 µm, $\tau=3.07\times10^{-4}$ s, so $\mathrm{Stk}=3.07\times10^{-4}\times4/0.010=0.123$ and aspiration is 1.295. Two reviews quote different tested ranges for the fit. One gives Stokes numbers of 0.05–2.03 and speed ratios of 0.17–5.6 [[1]](#vdw "von der Weiden et al. (2009) · p. 482 · Range of the fit, Stokes numbers 0.05–2.03 and speed ratios 0.17–5.6, and p. 483 · Thin-walled means an outer-to-inner diameter ratio below 1.1."). The other gives 0.005–10 and 0.2–5 [[4]](#astec "Yamano & Brockmann (1989) · p. 7 · Range of the same fit, Stokes numbers 0.005–10 and speed ratios 0.2–5, with errors below 10%."). We adopt the narrower of each, 0.05–2.03 and 0.2–5. Our particles are inside those limits above 6.3 µm. For smaller ones the fit is less certain, but the surplus is at most 14% and shrinks to zero with size.

<a id="theory-10.1.1-p30"></a>
Not all of that surplus is delivered. Air slows as it enters, and heavy particles that cannot slow with it may strike the wall just inside. A second fit gives the fraction that survives this entry loss. Use it only when $U_0\ge U$ [[1]](#vdw "von der Weiden et al. (2009) · p. 483, Eq. 12 · Inertial transmission just inside the inlet, credited to Liu et al. (1989), for speed ratios of 1–10 and Stokes numbers of 0.01–100.").

<a id="theory-10.1.1-eq4"></a>
[Equation 10.1.1.4](#theory-10.1.1-eq4) · Loss just inside the opening

$$
\begin{aligned}
\eta_{\text{entry}}&=\frac{1+(U_0/U-1)\big/\left(1+2.66\,\mathrm{Stk}^{-2/3}\right)}
{1+(U_0/U-1)\big/\left(1+0.418\,\mathrm{Stk}^{-1}\right)},\\
\eta_{\text{inlet}}&=\eta_{\text{asp}}\,\eta_{\text{entry}}.
\end{aligned}
$$

<a id="theory-10.1.1-p31"></a>
For the smallest particles the fit strays above 1 by up to 0.5% in our cases, so we cap it at 1. At 10 µm the entry fraction is 0.853, so the inlet factor is $1.295\times0.853=1.104$. A surplus of 30% at the opening has become 10% inside the tube.

### What does the tube keep?

<a id="theory-10.1.1-p13"></a>
Large particles fall to its floor. A particle falls through the air at its [settling speed](../properties/drag-inertia-settling.md#theory-3.3.3-eq1) $w$, in m s⁻¹, written $w_s$ in Section 3.3. Gravity pulls with acceleration $g$. While the air covers the tube length $L$, the particle falls a distance $wL/U$. The dimensionless *fall number* $\varepsilon$ compares that distance with the tube diameter.

<a id="theory-10.1.1-p34"></a>
The air moves in smooth layers, fastest along the axis. Flow in a tube is laminar like this below a Reynolds number of about 2000 [[1]](#vdw "von der Weiden et al. (2009) · p. 483 · Laminar below a Reynolds number of 2000 and turbulent above 4000."). Ours, $\rho_{\text{air}}UD_{\text{tube}}/\mu$ with air density $\rho_{\text{air}}=1.18$ kg m⁻³, is 1094. The profile takes about 0.55 m to develop, which we ignore.

<a id="theory-10.1.1-p37"></a>
The equation below uses the fall number and the circle constant $\pi$. If particles enter evenly mixed and the layers do not mix, a known fraction stays airborne [[2]](#fuks58 "Fuks (1958 translation) · §26, p. 139, Eq. 26.14 · Fraction settled from laminar flow in a horizontal round tube. We subtract it from one.").

<a id="theory-10.1.1-eq5"></a>
[Equation 10.1.1.5](#theory-10.1.1-eq5) · Settling from laminar flow in a horizontal tube

$$
\begin{aligned}
w&=\tau g\left(1-\frac{\rho_{\text{air}}}{\rho_0}\right),\qquad
\varepsilon=\frac{3wL}{4D_{\text{tube}}U},\\
\eta_{\text{grav}}&=1-\frac{2}{\pi}\left[2\varepsilon\sqrt{1-\varepsilon^{2/3}}
-\varepsilon^{1/3}\sqrt{1-\varepsilon^{2/3}}+\arcsin\varepsilon^{1/3}\right]
\qquad(\varepsilon\le1).
\end{aligned}
$$

<a id="theory-10.1.1-p14"></a>
At 10 µm, $w=3.01\times10^{-3}$ m s⁻¹ gives $\varepsilon=0.665$, and 18.2% stay airborne. Beyond $\varepsilon=1$ nothing gets through in this model. Our tube reaches that point at 12.3 µm, and no correction can recover those particles because none are left to count. In a gently sloping tube only the part of $w$ perpendicular to the axis counts [[1]](#vdw "von der Weiden et al. (2009) · p. 484, Eq. 25 · Settling in an inclined tube, for settling along the axis much slower than the flow."), and a vertical tube has no settling loss to its wall.

<details class="theory-proof">
<summary>Show full derivation · Settling out of a laminar flow</summary>

<a id="theory-10.1.1-p15"></a>
Particles enter evenly mixed over the cross-section, so equal air flows carry equal numbers of them. Slice the tube into thin vertical strips along its length. Let $s$ be the sideways distance of a strip from the axis, divided by the tube radius $D_{\text{tube}}/2$. In developed laminar flow the air speed is $2U$ on the axis and falls to zero at the wall as a parabola. Add up that speed over the height of the strip. Per unit width, the strip carries a flow of $\tfrac43UD_{\text{tube}}(1-s^2)^{3/2}$, in m² s⁻¹. In a short time $dt$, a particle in air of speed $u$ moves $dz=u\,dt$ along the tube and falls $w\,dt$. The flow between it and the floor shrinks by $u\cdot w\,dt=w\,dz$. The speed $u$ has canceled, so fast and slow layers lose the same flow per meter. Over the length $L$ that is exactly $wL$, wherever the particle started. So each strip loses $wL$, or everything it has if that is less. Divide by the total flow to get the settled fraction.

<a id="theory-10.1.1-eq6" tabindex="-1"></a>
[Equation 10.1.1.6](#theory-10.1.1-eq6) · Adding the strips

$$
\begin{aligned}
1-\eta_{\text{grav}}
&=\frac{16}{3\pi}\int_0^1\min\left[\varepsilon,(1-s^2)^{3/2}\right]ds\\
&=\frac{16}{3\pi}\left[\varepsilon\cos\varphi+\int_0^{\varphi}\sin^4\theta\,d\theta\right],
\qquad \sin\varphi=\varepsilon^{1/3}.
\end{aligned}
$$

<a id="theory-10.1.1-p16"></a>
Strips near the sides empty first. They are the ones beyond $s=\cos\varphi$, where $(1-s^2)^{3/2}<\varepsilon$. In the second line we set $s=\cos\theta$ for those strips. The remaining integral is $\tfrac38\varphi-\tfrac38\sin\varphi\cos\varphi-\tfrac14\sin^3\varphi\cos\varphi$. Substitute $\cos\varphi=\sqrt{1-\varepsilon^{2/3}}$ and collect terms to reach [Equation 10.1.1.5](#theory-10.1.1-eq5). As a check, we followed particle paths numerically for five values of $\varepsilon$ from 0.01 to 0.9. The surviving fractions agreed within 10⁻⁵.

</details>

<a id="theory-10.1.1-p17"></a>
Small particles barely fall. They reach the wall by diffusion, in a vertical tube as much as in a horizontal one. Their [diffusivity](../properties/brownian-motion.md#theory-3.5.1-eq1) $\kappa$, in m² s⁻¹, says how fast they wander, with $k_{\text{B}}$ the Boltzmann constant and $T$ the temperature. With volumetric flow $Q$, in m³ s⁻¹, everything collapses into one dimensionless *diffusion number* $\xi$. Gormley and Kennedy solved the problem, and Fuks gives their result in two parts, one for short tubes and one for long [[5]](#fuks68 "Fuks (1968 translation) · p. 81, Eqs. 5.2–5.3 · Penetration by diffusion in laminar tube flow. We confirmed the last exponent, 57, against Table 3 on p. 82 and our own solution.").

<a id="theory-10.1.1-eq7"></a>
[Equation 10.1.1.7](#theory-10.1.1-eq7) · Diffusion to the wall in laminar flow

$$
\begin{aligned}
\kappa&=\frac{k_{\text{B}}TC}{3\pi\mu D},\qquad \xi=\frac{\pi\kappa L}{Q},\\
\eta_{\text{diff}}&=1-2.56\,\xi^{2/3}+1.2\,\xi+0.177\,\xi^{4/3}&&(\xi<0.02),\\
\eta_{\text{diff}}&=0.819\,e^{-3.657\xi}+0.097\,e^{-22.3\xi}+0.032\,e^{-57\xi}&&(\xi\ge0.02).
\end{aligned}
$$

<a id="theory-10.1.1-p18"></a>
At 3 nm, $\kappa=5.86\times10^{-7}$ m² s⁻¹ gives $\xi=0.069$, so the second, long-tube formula applies and 65.8% survive. At 10 nm, $\xi=0.0063$, so the first, short-tube formula applies and 92.0% survive. Tests in straight tubes of this diameter covered about 20–350 nm [[1]](#vdw "von der Weiden et al. (2009) · §4, pp. 489–491, Fig. 5 · Measured and calculated penetration of straight tubes, read from the plot."), so these two values are extrapolations. The two formulas agree closely between 0.02 and 0.05, and we switch at 0.02.

<a id="theory-10.1.1-p35"></a>
The tube diameter is missing. In a wider tube particles must wander farther, but at a fixed flow the air also moves more slowly. The two effects cancel exactly as long as the flow stays laminar. They cancel only for diffusion. At the same flow, a tube 20 mm across doubles the fall number, and the settling factor at 5 µm drops from 0.741 to 0.519. In a given tube, both line losses depend only on length divided by flow. To protect both ends, shorten the tube or raise the flow, but keep it below 14.6 L min⁻¹. Beyond that the Reynolds number passes 2000 and laminar flow, which these formulas need, is no longer assured.

<details class="theory-proof">
<summary>Show full derivation · Why the tube diameter cancels</summary>

<a id="theory-10.1.1-p19"></a>
Let $r$ be the distance from the axis divided by the tube radius, so here it is dimensionless and not a particle radius. Let $z$ be the distance along the tube in m, and $N_{\text{tube}}$ the local number concentration inside the tube of particles of one size, in m⁻³. Balance the particles carried along by the parabolic flow against those diffusing outward. We neglect diffusion along the axis. The wall absorbs every particle, so $N_{\text{tube}}=0$ at $r=1$, and $N_{\text{tube}}$ is uniform at the entrance. Measure distance along the tube by $\zeta=4\kappa z/(D_{\text{tube}}^2U)$.

<a id="theory-10.1.1-eq8" tabindex="-1"></a>
[Equation 10.1.1.8](#theory-10.1.1-eq8) · One equation for every tube

$$
\begin{aligned}
2(1-r^2)\,\frac{\partial N_{\text{tube}}}{\partial\zeta}
&=\frac1r\frac{\partial}{\partial r}\left(r\,\frac{\partial N_{\text{tube}}}{\partial r}\right),\\
\zeta(z=L)&=\frac{4\kappa L}{D_{\text{tube}}^2U}=\frac{\pi\kappa L}{Q}=\xi .
\end{aligned}
$$

<a id="theory-10.1.1-p20"></a>
No property of the tube or the particle remains in the first line. The surviving fraction can depend only on where we stop, which is $\xi$. The second line uses $Q=\pi D_{\text{tube}}^2U/4$. We solved the first line numerically and compared it with [Equation 10.1.1.7](#theory-10.1.1-eq7) at eight values of $\xi$ from 0.002 to 1. The largest difference was 0.003. At a fixed speed $U$, instead of a fixed flow, a narrower tube does lose more.

</details>

<a id="theory-10.1.1-p32"></a>
Each formula has its own limits. Check them before trusting the product. The sizes in the third column belong to this wind, flow and length, so recalculate them for any other setup.

| Formula | Holds for | At 4 m s⁻¹, 8 L min⁻¹ and 5 m | Outside that range |
| --- | --- | --- | --- |
| [Aspiration](#theory-10.1.1-eq3) | Stokes number 0.05–2.03, speed ratio 0.2–5, inlet facing the wind, outer diameter under 1.1 times the inner | 6.3–41 µm. Wind could reach 8.5 m s⁻¹ | Smaller sizes: surplus uncertain but small. Otherwise measure the inlet |
| [Entry loss](#theory-10.1.1-eq4) | Stokes number 0.01–100, speed ratio 1–10 | Above 2.8 µm. Wind could span 1.70–17 m s⁻¹ | Smaller sizes: cap at 1. Slower wind: a different formula is needed |
| [Settling](#theory-10.1.1-eq5) | Fall number up to 1, Reynolds number below 2000, no remixing | Up to 12.3 µm. Flow could reach 14.6 L min⁻¹ | Fall number above 1: every particle is removed. Faster flow: measure the line |
| [Diffusion](#theory-10.1.1-eq7) | Reynolds number below 2000, no remixing. Short-tube formula for ξ below 0.02, long-tube formula from there up | Short-tube formula above 5.6 nm, long-tube formula below. Flow could reach 14.6 L min⁻¹ | Faster flow: measure the line |

<a id="theory-10.1.1-p21"></a>
Now combine the factors. Multiply settling by diffusion to get $\eta_{\text{line}}$. Both act in the same tube, but at every size here one of the two losses is small, so we approximate their joint effect by the product. Then multiply by the inlet factor. The [measurement guide](../../guide/data-model/measurements.md#predict-what-reaches-the-counter) uses Particula’s sampling functions inside their fitted ranges. Here we write the equations out to show what happens at smaller sizes. We explicitly allow extrapolation below each Stokes range and cap the entry fraction at 1. As in [Section 3.3](../properties/drag-inertia-settling.md#theory-3.3.2-eq1), the relaxation time is mass times mobility. Enter the actual flow through the tube, and [convert a standard-flow reading first](#theory-10.1.3-p5). This example treats speeds as equal within four machine epsilons of a ratio of 1 to allow for unit conversion. Otherwise it stops if the ratio lies outside either range above. It also stops if the Reynolds number reaches 2000. For example, halving the flow and doubling the wind together gives a speed ratio of 9.425. Entry still applies at 7 µm, but the speed ratio exceeds our aspiration limit of 5.

```python
import numpy as np
from particula import gas, particles

temperature = 298.15  # K
air_density = 1.184  # kg/m³ at 101,325 Pa
particle_density = 1000.0  # kg/m³
tube_diameter = 0.010  # m


def particle_properties(diameter):
    """Return relaxation time (s), settling speed (m/s), diffusivity (m²/s)."""
    radius = diameter / 2
    viscosity = gas.get_dynamic_viscosity(temperature)
    mean_free_path = gas.get_molecule_mean_free_path(temperature=temperature)
    knudsen_number = particles.get_knudsen_number(mean_free_path, radius)
    slip = particles.get_cunningham_slip_correction(knudsen_number)
    mobility = particles.get_aerodynamic_mobility(radius, slip, viscosity)
    settling_speed = particles.get_particle_settling_velocity(
        radius, particle_density, slip, viscosity, fluid_density=air_density
    )
    diffusivity = particles.get_diffusion_coefficient(temperature, mobility)
    particle_mass = particle_density * np.pi * diameter**3 / 6
    return particle_mass * mobility, settling_speed, diffusivity


def sampling_factors(
    diameter, tube_length=5.0, flow=8.0, wind_speed=4.0, *, extrapolate_small=False
):
    """Return aspiration, entry, settling, diffusion factors.

    Units: m, m, actual (volumetric) L/min, m/s.
    """
    if not np.isfinite(tube_length) or tube_length < 0:
        raise ValueError("Use a finite, nonnegative tube length.")
    relaxation_time, settling_speed, diffusivity = particle_properties(diameter)
    volumetric_flow = flow / 60000  # m³/s
    tube_speed = volumetric_flow / (np.pi * tube_diameter**2 / 4)
    if not tube_speed > 0:
        raise ValueError("Use a positive actual flow.")
    ratio = wind_speed / tube_speed
    # Allow only unit-conversion roundoff at equal speeds.
    if abs(ratio - 1) <= 4 * np.finfo(float).eps:
        ratio = 1.0
    if not 0.2 <= ratio <= 5:
        raise ValueError("Aspiration needs a wind/tube speed ratio of 0.2 to 5.")
    if not 1 <= ratio <= 10:
        raise ValueError("Entry needs a wind/tube speed ratio of 1 to 10.")
    viscosity = gas.get_dynamic_viscosity(temperature)
    if air_density * tube_speed * tube_diameter / viscosity >= 2000:
        raise ValueError("The tube formulas need a Reynolds number below 2000.")
    stokes = relaxation_time * wind_speed / tube_diameter
    if not np.all((stokes > 0) & (stokes <= 2.03)):
        raise ValueError("Use positive Stokes numbers up to 2.03 for aspiration.")
    if not extrapolate_small:
        if np.any(stokes < 0.01):
            raise ValueError("Below both entry and aspiration Stokes ranges.")
        if np.any(stokes < 0.05):
            raise ValueError("Below the aspiration Stokes range.")
    excess = ratio - 1
    inertia = (2 + 0.617 * tube_speed / wind_speed) * stokes
    aspiration = 1 + excess * inertia / (1 + inertia)
    entry = (1 + excess / (1 + 2.66 * stokes ** (-2 / 3))) / (
        1 + excess / (1 + 0.418 / stokes)
    )
    entry = np.minimum(entry, 1)  # a surviving fraction cannot exceed 1
    fall = 0.75 * settling_speed * tube_length / (tube_diameter * tube_speed)
    root = np.cbrt(np.minimum(fall, 1))  # at 1, nothing gets through
    settled = (2 * root**3 - root) * np.sqrt(1 - root**2) + np.arcsin(root)
    settling = 1 - 2 / np.pi * settled
    spread = np.pi * diffusivity * tube_length / volumetric_flow
    short = 1 - 2.56 * spread ** (2 / 3) + 1.2 * spread
    short += 0.177 * spread ** (4 / 3)
    long = 0.819 * np.exp(-3.657 * spread) + 0.097 * np.exp(-22.3 * spread)
    long += 0.032 * np.exp(-57 * spread)
    return aspiration, entry, settling, np.where(spread < 0.02, short, long)


diameters = np.array([0.003, 0.01, 0.1, 1, 3, 5, 10])  # µm
factors = np.array(sampling_factors(diameters * 1e-6, extrapolate_small=True))
print("D (µm)  aspiration  entry  settling  diffusion  product")
for size, row in zip(diameters, np.vstack([factors, factors.prod(axis=0)]).T):
    print("{:6g}{:12.3f}{:7.3f}{:10.3f}{:11.3f}{:9.3f}".format(size, *row))
```

```text
D (µm)  aspiration  entry  settling  diffusion  product
 0.003       1.000  1.000     1.000      0.658    0.658
  0.01       1.000  1.000     1.000      0.920    0.920
   0.1       1.000  1.000     1.000      0.995    0.995
     1       1.004  1.000     0.987      0.999    0.991
     3       1.034  0.990     0.900      1.000    0.921
     5       1.090  0.958     0.741      1.000    0.774
    10       1.295  0.853     0.182      1.000    0.201
```

<a id="theory-10.1.1-p22"></a>
Diffusion matters below about 0.1 µm and settling above about 1 µm. At 10 µm the inlet adds 10% and the tube removes 82%. The two effects partly offset each other, and 20% arrives. At least half of the ambient concentration gets through from 2.1 nm to 7.6 µm. These are estimates, because each formula was fitted or solved on its own.

<a id="theory-10.1.1-fig1"></a>
![Fraction of the ambient concentration against aerodynamic diameter from 0.0015 to 20 µm on a logarithmic axis. Diffusion cuts the small end and settling cuts the large end. The inlet factor climbs above 1 beyond a few micrometers. The product of inlet and line for 5 m crosses one half at 0.0021 and 7.6 µm. For a 15 m line it crosses at 0.0037 and 4.2 µm.](../../images/inlet-sampling/transmission.svg)

[**Figure 10.1.1.1.**](#theory-10.1.1-fig1) A longer line trims both ends of the spectrum. The thick curve is the inlet factor times settling and diffusion for the 5 m line, and the dashed dark curve is the same product for 15 m. The detector is not included. Open circles mark one half. The inlet curve has thin dashes where the Stokes number is below 0.05 and the aspiration fit is less certain. The calculated curves have no measured points behind them.

### Change the wind, the flow or the length

<a id="theory-10.1.1-p23"></a>
Which change hurts 10 nm particles, and which leaves them alone? Decide before reading the table. Each row changes one thing. The last two columns give the diameters where half the ambient concentration arrives.

| Case | 10 nm | 3 µm | 10 µm | Lower half size (nm) | Upper half size (µm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.920 | 0.921 | 0.201 | 2.1 | 7.6 |
| Line 15 m | 0.841 | 0.733 | 0 | 3.7 | 4.2 |
| Flow 4 L min⁻¹ | 0.877 | 0.853 | 0 | 3.0 | 5.4 |
| Wind 8 m s⁻¹ | 0.920 | 0.981 | 0.258 | 2.1 | 8.3 |
| Wind equal to tube speed | 0.920 | 0.899 | 0.182 | 2.1 | 7.3 |

<a id="theory-10.1.1-p24"></a>
Wind leaves the small particles alone. Halving the flow costs both ends, exactly as much in the line as doubling its length would. Doubling the wind lifts the 10 µm value by 28%, although the particles outside have not changed. A coarse-particle record from a fixed inlet can therefore rise and fall with the weather.

### When does the product fail?

<a id="theory-10.1.1-p25"></a>
For 3 nm particles, calculate diffusion through 2.5 m of tube and square it to get 0.595. The formula for the full 5 m gives 0.658. Squaring starts the second half with a uniform mixture, although the first half has already emptied the layer near the wall. [Equation 10.1.1.1](#theory-10.1.1-eq1) needs steps that ignore each other’s history, and two halves of one tube do not. So put the whole length of an undisturbed tube into one formula. Multiply only across parts where the flow remixes, or where one loss is small.

<a id="theory-10.1.1-p36"></a>
Our apparatus also avoids some losses. Bends throw heavy particles against the outer wall. A fit exists for turbulent flow [[4]](#astec "Yamano & Brockmann (1989) · p. 35, Eq. 2.3-52 · Turbulent 90° bend, credited to Pui and colleagues."), but we could not verify one for laminar flow, so we leave bends out. We also neglect charge, heat flow, collisions and particles blown off the wall. That is usual for grounded metal tubes, walls within 40 K of the air and a few seconds at fewer than 10⁵ particles per cm³ [[1]](#vdw "von der Weiden et al. (2009) · §2.3.7, p. 485 · Conditions for neglecting electrostatic, thermophoretic and coagulation losses.").

### What did a real inlet do?

<a id="theory-10.1.1-p27"></a>
Kuang and Singh measured a complete system, the first mobile aerosol inlet of the U.S. Atmospheric Radiation Measurement (ARM) facility. They ran matching instruments outside and behind the inlet at Brookhaven before it was deployed. Between about 0.02 and 4 µm the ratio stayed near 1. It fell to one half at 0.016 and 6.2 µm. The daily averages scattered by 10–15%, which shows variation between days and is not a full uncertainty [[6]](#kuang "Kuang & Singh (2024) · §3.2, p. 8, Fig. 7, and §4 · Measured transmission from the stack entrance to the instrument inlet. The conclusions extend the near-unity range to 4.2 µm."). The shape resembles ours, but this is not a test of our curve. That system draws 1000 L min⁻¹ through a stack about 10 m long and 20 cm wide, at a Reynolds number near 7000 [[6]](#kuang "Kuang & Singh (2024) · p. 1 · Stack dimensions, flows and Reynolds numbers."), where our laminar formulas do not apply. Its size axis joins mobility to optical diameters, so 6.2 µm is not an aerodynamic diameter. Back in our own tube, 92% of the 10 nm particles reach the end. How many of those does a counter see?

<a id="theory-10.1.2"></a>
## 10.1.2 Detection efficiency and blank counts

<a id="theory-10.1.2-p1"></a>
A counter misses particles that give too weak a signal. Its *detection efficiency* $\eta_{\text{det}}$ is the fraction of arriving particles that it counts. For a counter of small particles, the efficiency climbs from 0 to 1 over a narrow range of size. Each counter has its own curve and needs its own calibration [[7]](#wied "Wiedensohler et al. (2012) · §3.3.4, p. 664 · Counting efficiency differs between individual condensation particle counters."). To see the effect we invent one, our *small-particle counter*, with $\eta_{\text{det}}=1/[1+(10\ \text{nm}/D)^{4.34}]$. It counts 0.5% of the particles at 3 nm, half at 10 nm and 95% at 20 nm. Multiply all three factors and the lower half size of the whole system moves from 2.1 to 10.4 nm. Here this counter sets the smallest size we see, and shortening the tube would do little to change it. Two particles that pass the detector together count as one. This *coincidence* loss grows with concentration, so no fixed $\eta_{\text{det}}(D)$ can describe it. We keep our concentrations low enough to ignore it.

### How sure is a count?

<a id="theory-10.1.2-p4"></a>
At the large end the difficulty is small numbers. Let $N$ be the number concentration in one size bin, which is $n(D)$ integrated across the bin. Suppose a narrow bin at 10 µm holds $N=5\times10^{-3}$ particles per cm³ of ambient air, or five per liter. A second instrument, our *coarse counter*, detects every 10 µm particle it receives. It takes $Q_{\text{c}}=1$ L min⁻¹ of the 8 L min⁻¹, and we assume the split itself loses nothing. In a time $t$ of 600 s it examines 10,000 cm³. Write $\eta_{\text{total}}$ for the product of the three efficiencies, here 0.201.

<a id="theory-10.1.2-p7"></a>
Let $y$ be the *gross* count, everything the counter records in one run. Some of it may appear even without ambient particles. The *net* count $y_{\text{net}}$ is what remains after we subtract that part. Its average over many runs is $\bar y_{\text{net}}$, the expected count $y_j$ of Section 3.4.

<a id="theory-10.1.2-eq1"></a>
[Equation 10.1.2.1](#theory-10.1.2-eq1) · Expected net count

$$
\bar y_{\text{net}}=\eta_{\text{total}}\,N\,Q_{\text{c}}\,t .
$$

<a id="theory-10.1.2-p5"></a>
Multiply 0.201 by five particles per liter and by the 10 L examined. That gives 10.1 counts. A sample without losses would have delivered 50. If particles arrive independently at a steady average rate, counts follow a Poisson distribution. Its variance equals its mean, so a count $y$ has a relative standard uncertainty, one standard deviation, of about $1/\sqrt y$ [[8]](#ucpc "Singh & Kuang (2024) · §7.6, p. 7, Eqs. 1–2 · Relative counting error and concentration from a count."). A hundred counts give 10% and ten thousand give 1%. Gusts and plumes make real arrivals burstier than this, so $1/\sqrt y$ is the least scatter to expect. Dividing by $\eta_{\text{total}}$ later restores the average. It cannot restore the 40 missing counts or the certainty they would have given. Compare [counting only part of a slide](../biosphere/pollen-classes.md#theory-16.1.2-p4), where the area read also limits the number of events.

### What does the counter report in clean air?

<a id="theory-10.1.2-p6"></a>
Put a high-efficiency filter over the inlet and count again. Whatever appears did not come from the ambient particles. It may be electronic noise, a leak or particles shed by the tube. This is the *blank*. ARM’s weekly check of its aerodynamic particle sizer does the same and expects 0.0 cm⁻³ [[9]](#aps "Singh et al. (2026) · Table 5, p. 13 · Weekly zero check with a high-efficiency filter at the inlet."). A concentration that rounds to zero can still hide a few counts. Suppose our coarse counter averages 4 blank counts in 600 s. The sample should then show a gross count of about 14.1. From here on take one plausible outcome, 15 counts in the sample and 4 in a blank of equal length. Is that enough to claim that 10 µm particles were present? First make sure that both counts describe the size, volume and time we think they do.

<a id="theory-10.1.3"></a>
## 10.1.3 Drying, flow checks, time alignment and quality flags

<a id="theory-10.1.3-p1"></a>
So far the particles kept one size. Outdoors, particles that contain salts take up water in humid air, a process called hygroscopic growth. Diameters 1.3–1.6 times the dry one are common at 90% relative humidity for particles larger than 100 nm. Drying the sample below 40% usually leaves the diameter within 5% of dry [[7]](#wied "Wiedensohler et al. (2012) · p. 661 · Growth factors at 90% relative humidity and the change that remains below 40%."). The particle’s size can therefore differ in each part of the system. Evaluate each efficiency at the size the particle has *there*, then record the result at the dry size. The equation below follows particles, so it applies to the number in a bin whose edges grow with them. For a spectrum per unit diameter, also multiply by $dD_{\text{ambient}}/dD_{\text{dry}}$, which is 1.4 in our example.

<a id="theory-10.1.3-eq1"></a>
[Equation 10.1.3.1](#theory-10.1.3-eq1) · Follow the particle, not the label

$$
\eta_{\text{total}}(D_{\text{dry}})=\eta_{\text{inlet}}(D_{\text{ambient}})\,
\eta_{\text{line}}(D_{\text{line}})\,\eta_{\text{det}}(D_{\text{dry}}).
$$

<a id="theory-10.1.3-p2"></a>
Add a dryer to the apparatus, for this subsection only. It is a chamber of 500 cm³ that carries the full 8 L min⁻¹, upstream of the split to the counter. Compare two places for it, just behind the inlet or at the end of the tube. At 10 µm growth would carry particles past 12.3 µm, where nothing survives, so follow a smaller one. It is 5 µm across when dry and swells to 7 µm outdoors, a growth factor of 1.4. For simplicity keep its density at 1000 kg m⁻³, let the dryer bring every particle to its dry size without losing any, and use the coarse counter. Either way the particle enters at 7 µm, where the inlet factor is 1.067.

| Dryer position | Size in the tube | Settling factor | Inlet × line | Error if corrected with the dry 5 µm value, 0.774 |
| --- | ---: | ---: | ---: | ---: |
| Just behind the inlet | 5 µm | 0.741 | 0.79 | +2% |
| End of the tube, before the split | 7 µm | 0.531 | 0.57 | −27% |

<a id="theory-10.1.3-p14"></a>
Both records say 5 µm, yet the first arrangement delivers about 40% more particles. With the dryer at the end of the tube, the usual correction would be right on a dry day and 27% low on this one. A change in humidity would look like a change in coarse particles.

### Which liter did we sample?

<a id="theory-10.1.3-p4"></a>
Transport depends on the actual volume of air moving through the tube. A mass flow controller instead reports the volume that air would fill at a *standard* temperature $T_{\text{s}}$ and pressure $p_{\text{s}}$. One convention for aerosol data is 273.15 K and 1013.25 hPa [[7]](#wied "Wiedensohler et al. (2012) · §3.1.4, p. 663 · Standard conditions for reported number size distributions."). Others exist, so write the choice down. The subscript s marks a value per standard volume. $N_{\text{s}}$ below is the exception to our rule that concentrations refer to ambient air. For an ideal gas at actual temperature $T$ and pressure $p$, conserve the amount of air and the number of particles.

<a id="theory-10.1.3-eq2"></a>
[Equation 10.1.3.2](#theory-10.1.3-eq2) · Actual and standard volume, derived here

$$
\begin{aligned}
Q&=Q_{\text{s}}\,\frac{T}{T_{\text{s}}}\,\frac{p_{\text{s}}}{p},\\
N_{\text{s}}&=N\,\frac{T}{T_{\text{s}}}\,\frac{p_{\text{s}}}{p}.
\end{aligned}
$$

<a id="theory-10.1.3-p5"></a>
At 298.15 K and standard pressure the factor is 1.092. A controller that reads 8 *standard* liters per minute really moves 8.73 L min⁻¹, and the sampled fraction at 10 µm rises from 0.201 to 0.251. The concentration per standard volume is also 9.2% higher than per actual volume. Use the actual flow in every efficiency, then convert the final concentration once.

### When was the particle outside?

<a id="theory-10.1.3-p6"></a>
The tube delays the record. Its volume is 393 cm³, and dividing by the flow gives a *mean transit time* of 2.95 s. The air does not arrive all at once, though. In the laminar profile of [Section 10.1.1](#theory-10.1.1-p34), air on the axis moves at twice the mean speed. A change outside first shows after about 1.5 s, and air near the wall trails behind.

<a id="theory-10.1.3-p13"></a>
The dryer blurs the record further, in either position. Treat it as a well-mixed chamber. Its smoothing time is 500 cm³ divided by the full 8 L min⁻¹, or 3.75 s. Shifting the clock by the mean delay, $2.95+3.75=6.7$ s, corrects the lag but does not undo the smoothing. After a sudden change outside, with the laminar profile and no mixing between layers, the coarse counter has shown 95% of it after 15.4 s.

### What should a flag say?

<a id="theory-10.1.3-p10"></a>
A quality flag is most useful when it names the assumption that failed. Then a reader can tell which sizes are affected and whether a correction still makes sense.

| Check | Assumption it protects | Flag our example when |
| --- | --- | --- |
| Wind speed and direction | Aspiration and entry fits | The wind passes 8.5 m s⁻¹, drops below 1.70 m s⁻¹ or no longer meets the inlet head-on |
| Actual flow | Laminar losses, sampled volume | The flow drifts, or nears 14.6 L min⁻¹ |
| Humidity after the dryer | Size recorded is the dry size | Relative humidity exceeds 40% |
| Filter on the inlet | Blank is small and steady | Blank counts change between checks |
| Clock against a known pulse | First response at 1.5 s, mean delay of 6.7 s with the dryer | Either time moves |

<a id="theory-10.1.3-p11"></a>
A wind above 8.5 m s⁻¹ takes the speed ratio past 5, and one below 1.70 m s⁻¹ takes it under 1. Either leaves 0.1 µm particles untouched, so flag the coarse sizes and keep the rest. ARM stores automated flags with each measured quantity and issues separate reports for problems that people find later. Its handbook tells users to consult both [[9]](#aps "Singh et al. (2026) · p. 5 · Automated quality flags and separate Data Quality Reports, neither sufficient alone."). Suppose every check passes, so the size, volume and time behind our 15 counts are right. What do they say?

<a id="theory-10.1.4"></a>
## 10.1.4 Detection limits, blank corrections and missing intervals

<a id="theory-10.1.4-p1"></a>
Return to the apparatus of [Section 10.1.1](#theory-10.1.1-p1), with dry particles and no dryer. The 15 counts were taken there, so $\eta_{\text{total}}$ is 0.201. The filtered-air run records whatever the inlet, tube and counter add, in counts as the counter sees them. Subtract the blank as counts, then divide the net count by the efficiency. Never subtract an uncorrected blank concentration from a sample concentration already divided by $\eta_{\text{total}}$. Let $y$ and $y_{\text{b}}$ be the gross sample count and the blank count, with counting times $t$ and $t_{\text{b}}$. Both are Poisson counts and independent, so their variances add. The hat on $\widehat N$ marks an estimate of the true concentration $N$. Its standard uncertainty $\sigma_N$ covers counting alone.

<a id="theory-10.1.4-eq1"></a>
[Equation 10.1.4.1](#theory-10.1.4-eq1) · Blank-corrected concentration, derived here

$$
\begin{aligned}
y_{\text{net}}&=y-y_{\text{b}}\,\frac{t}{t_{\text{b}}},\qquad
\widehat N=\frac{y_{\text{net}}}{\eta_{\text{total}}\,Q_{\text{c}}\,t},\\
\sigma_N&=\frac{\sqrt{y+y_{\text{b}}\,(t/t_{\text{b}})^2}}{\eta_{\text{total}}\,Q_{\text{c}}\,t}.
\end{aligned}
$$

<a id="theory-10.1.4-p2"></a>
The net count is $y_{\text{net}}=15-4=11$, with an uncertainty of $\sqrt{15+4}=4.4$. Divide by $0.201\times10{,}000$ cm³ to get **(5.5 ± 2.2) × 10⁻³ cm⁻³**. This is per cubic centimeter of actual ambient air. Multiply by 1.092 for the standard volume at 273.15 K, which gives (6.0 ± 2.4) × 10⁻³ cm⁻³. The true value we assumed, 5.0 × 10⁻³ in ambient air, lies well inside the uncertainty. Leave out the blank and the answer rises to 7.5 × 10⁻³. Leave out the efficiency and it falls to 1.1 × 10⁻³, a fifth of the corrected value. The quoted uncertainty is 40%, against 26% for 15 counts alone.

<a id="theory-10.1.4-p17"></a>
Errors in the efficiency come on top. The curve is steep here. At 10 µm, a 5% error in the flow changes $\eta_{\text{total}}$ by 14–15%, and a 5% error in the diameter changes it by about 30%. One efficiency can stand for a bin only if the bin is narrow, because the value falls from 0.32 at 9 µm to 0.09 at 11 µm. Across a wide bin, average it with the ambient spectrum as weight. At 12 µm only 1% arrives and the curve is steeper still, so do not correct that bin. Report its counts.

### Did we detect anything?

<a id="theory-10.1.4-p3"></a>
Two questions need two numbers. The first judges the result in hand. Could blanks alone easily give this net count? Compare $y_{\text{net}}$ with the *critical net count* $y_{\text{crit}}$, calculated from the blank just observed. For a small blank, equal counting times and a 5% chance of a false alarm, we use one rule [[10]](#marlap "MARLAP (2004) · Vol. III, ch. 20, p. 20-47, Eq. 20.55 · Stapleton approximation for equal counting times at a 5% error rate.").

<a id="theory-10.1.4-eq2"></a>
[Equation 10.1.4.2](#theory-10.1.4-eq2) · Critical net count for a small blank

$$
y_{\text{crit}}=1.35+2.33\sqrt{y_{\text{b}}+0.4}.
$$

<a id="theory-10.1.4-p4"></a>
With 4 blank counts the critical net count is **6.2**. Our 11 exceeds it, so we report a detection. Judge a finished measurement only against $y_{\text{crit}}$ [[10]](#marlap "MARLAP (2004) · Vol. III, ch. 20, p. 20-11 · Decide detection with the critical value and report every result with its uncertainty, even if negative.").

<a id="theory-10.1.4-p6"></a>
The *detection limit* $y_{\text{lim}}$ is a number for planning the next measurement. How strong must a signal be to be found reliably? The limit is the average net count that would pass the critical count 95% of the time. It depends on the long-run average blank. For an average of 4 it is **14.8 net counts** [[10]](#marlap "MARLAP (2004) · Vol. III, ch. 20, p. 20-62, Table 20.3 · True minimum detectable net count of 14.826 for a mean blank of 4 with the Stapleton rule."). Through [Equation 10.1.4.1](#theory-10.1.4-eq1) that is 7.4 × 10⁻³ cm⁻³, above the 5.0 × 10⁻³ in the air. Repeat our run many times and it would miss the particles about one time in five. A lossless inlet and line would lower the limit to 1.5 × 10⁻³ cm⁻³.

<a id="theory-10.1.4-p20"></a>
Our 11 counts fall below 14.8 and are still a detection. The derivation below adds an exact test, which 11 also passes, and the simpler formulas for large blanks, which are too lenient here. The limit describes the method, and the critical count judges the result.

<details class="theory-proof">
<summary>Show full derivation · False alarms, misses and large blanks</summary>

<a id="theory-10.1.4-p7"></a>
Sum the Poisson probabilities for an average blank of 4. [Equation 10.1.4.2](#theory-10.1.4-eq2) then raises a false alarm 5.1% of the time, and a signal averaging 14.8 net counts passes it 95% of the time. An exact test is stricter and needs a net count of at least 8 [[10]](#marlap "MARLAP (2004) · Vol. III, ch. 20, pp. 20-50 to 20-51, Example 20.10 · The exact test for 4 blank counts and equal times gives a critical value of 7, which the net count must exceed."). For large blanks a normal approximation replaces the sums. Take equal counting times and let $\bar y_{\text{b}}$ be the average blank. With no particles in the air, sample and blank are two draws from the same distribution. Their difference averages zero with variance $2\bar y_{\text{b}}$. A normal variable exceeds 1.645 standard deviations 5% of the time, which sets the critical count. With an average net signal of $y_{\text{lim}}$, the variance grows to $y_{\text{lim}}+2\bar y_{\text{b}}$. Ask that only 5% of results fall below the critical count.

<a id="theory-10.1.4-eq3" tabindex="-1"></a>
[Equation 10.1.4.3](#theory-10.1.4-eq3) · Setting each error to 5%

$$
\begin{aligned}
y_{\text{crit}}&=1.645\sqrt{2\bar y_{\text{b}}},\\
y_{\text{lim}}&=y_{\text{crit}}+1.645\sqrt{y_{\text{lim}}+2\bar y_{\text{b}}}\\
&=1.645^2+2y_{\text{crit}}.
\end{aligned}
$$

<a id="theory-10.1.4-p8"></a>
To solve the second line, move $y_{\text{crit}}$ to the left, square both sides and use $1.645^2\cdot2\bar y_{\text{b}}=y_{\text{crit}}^2$. Put the observed blank in place of the average and you have the formulas credited to Currie, $y_{\text{crit}}=2.33\sqrt{y_{\text{b}}}$ and $y_{\text{lim}}=2.71+4.65\sqrt{y_{\text{b}}}$. They work well for blanks of about 100 counts or more [[10]](#marlap "MARLAP (2004) · Vol. III, ch. 20, p. 20-15, Eq. 20.11, and p. 20-24, Eq. 20.27 · Critical and minimum detectable net counts for paired Poisson counts, with validity at high blank counts and excess false positives at low ones on pp. 20-15 to 20-16."). For 4 blank counts they give 4.7 and 12.0, both too low. That critical count raises a false alarm 11% of the time instead of 5%, mostly because one observed blank stands in for the average.

</details>

### What should we do with a gap or a low value?

<a id="theory-10.1.4-p9"></a>
A net count below $y_{\text{crit}}$ does not mean that the air was empty. Report the value, its uncertainty and the limit. Replacing every such value with zero pulls a long average low. Resetting only the negative ones to zero also biases the data [[11]](#belis "Belis et al. (2019) · p. 46 · Setting negative values near zero to zero introduces bias.").

<a id="theory-10.1.4-p10"></a>
Missing intervals can do more damage. Suppose our 10 µm bin holds 5 × 10⁻³ cm⁻³ for 80% of the time and 50 × 10⁻³ cm⁻³ in dusty gusts for the other 20%. The true mean is **14 × 10⁻³ cm⁻³**. Some gusts pass 8.5 m s⁻¹ and trip the wind flag, so 95% of the calm data survive but only 40% of the dusty data do. The valid data cover $0.8\times0.95+0.2\times0.40=0.84$ of the time. Their mean is $(0.76\times5+0.08\times50)\times10^{-3}/0.84$, or **9.3 × 10⁻³ cm⁻³**, which is 34% too low. Gaps bias a mean when they come more often at high or low concentrations, and coverage of 84% gives no warning. Report coverage separately for clean and dirty conditions.

### Did the coarse particles leave the air or the tube?

<a id="theory-10.1.4-p11"></a>
Gaps distort an average. A changed line can invent a trend. Suppose someone moves the instrument and triples the length of the line to 15 m. No 10 µm particle would survive that, so follow 5 µm. The record there has dropped to 44% of last month’s value. Did the air change or the tube? One size cannot tell, but a ratio at several sizes can say more. Divide the new spectrum by the old one. The comparison works only if nothing else about the sampling changed. The flow, tube diameter and layout, wind, humidity along the line, dryer position if there is one, and counter efficiency must match in both months, and both tube lengths must be on record. If the air also stayed the same, everything except the two line efficiencies cancels. Predict the ratio at 1 µm and at 3 nm before running this block, which reuses the first one.

```python
diameters = np.array([0.003, 1, 3, 5, 7])  # µm
short = sampling_factors(diameters * 1e-6, extrapolate_small=True)
long = sampling_factors(diameters * 1e-6, tube_length=15, extrapolate_small=True)
short_line = np.prod(short, axis=0)
long_line = np.prod(long, axis=0)
print("after/before:", np.round(long_line / short_line, 3))
```

```text
after/before: [0.585 0.974 0.796 0.444 0.003]
```

<a id="theory-10.1.4-p14"></a>
The longer line barely touches 1 µm, takes more than half at 5 µm and nearly everything at 7 µm. It also removes 41% of the 3 nm particles. If the air had become cleaner by the same factor at all sizes, the ratio would be flat at 0.444. A curved ratio is still not proof, because the atmosphere can also remove large particles first. Imagine a well-mixed layer of air, of depth $H$ in m, that loses particles only by settling to the ground. After a time $t_{\text{out}}$ outdoors the fraction left is $\exp(-wt_{\text{out}}/H)$, with $w$ the settling speed at each size. Choose $t_{\text{out}}/H$ to match the drop at 5 µm. A layer 100 m deep needs 1.2 days.

| Diameter (µm) | Longer line | Uniform decline | Settling outdoors | More humid month |
| ---: | ---: | ---: | ---: | ---: |
| 0.003 | 0.585 | 0.444 | 1.000 | not calculated |
| 1 | 0.974 | 0.444 | 0.964 | 0.99 |
| 3 | 0.796 | 0.444 | 0.742 | 0.91 |
| 5 | 0.444 | 0.444 | 0.444 | 0.73 |
| 7 | 0.003 | 0.444 | 0.207 | 0.40 |

<a id="theory-10.1.4-p15"></a>
Between 1 and 5 µm the longer line and settling outdoors never differ by more than 0.057, too little to separate with tens of counts per bin. They split at 7 µm and at 3 nm, where counts are scarce or a counter like our small-particle one is nearly blind, and other processes also remove small particles outdoors.

<a id="theory-10.1.4-p19"></a>
Humidity can bend the ratio too, as the last column shows. There the 5 m line has [a dryer at its end](#theory-10.1.3-p2), and a dry month is followed by a humid one in which particles grow by 1.4. The sizes listed are dry, and nothing changes in the particles outside. So a curved ratio cannot prove line loss. It rules out a uniform decline only if the [conditions above](#theory-10.1.4-p11) held and the counts are large enough.

<a id="theory-10.1.4-p21"></a>
To separate the tube from the air, run a short second line beside the long one, and correct each record for its own efficiency. If the two then agree, the tube explains the difference between them. If both still fall from last month, the cause is something they share. That may be the air, but it may also be the wind, the humidity or a shared counter. A wind that drops from 8 to 4 m s⁻¹ without being recorded multiplies the reading by 0.89 at 5 µm and 0.78 at 10 µm in a 5 m line, with no change in the air. The second line adds to the documentation of those conditions and does not replace it.

> Middle sizes reach the detector almost untouched. Diffusion thins the smallest and settling the largest, while a wind faster than the inlet flow adds some large ones back. In a given tube, both wall losses depend on length divided by flow. The tube or the counter, whichever cuts off first, sets the smallest size recorded. Subtract the blank, then divide by the efficiency at each size, and only where enough particles arrive. The correction holds for one inlet, wind, flow, humidity and tube. A drop that is largest at coarse sizes may come from the line, the wind, the humidity or the air, so check the record of the line before calling it a trend. Where the efficiency reaches zero, the record says nothing about the air.

<a id="theory-10.1.4-p16"></a>
In our example the tube passed 92% of the 10 nm particles and the small-particle counter saw half of those. We invented that counter. Real ones reach a few nanometers by first growing each particle into a droplet large enough to scatter light. The next section, on [condensation particle counters](condensation-counters.md#theory-10.6-p1), asks how the vapor decides which particles grow and how the smallest detectable size depends on what they are made of.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="vdw"></a>
[1] S.-L. von der Weiden, F. Drewnick and S. Borrmann (2009). “Particle Loss Calculator – a new software tool for the assessment of the performance of aerosol inlet systems.” *Atmospheric Measurement Techniques* 2, 479–494. [doi:10.5194/amt-2-479-2009](https://doi.org/10.5194/amt-2-479-2009). Pp. 481–485, Eqs. 2–3, 5, 12, 20 and 25, and §4, pp. 489–491, Fig. 5. The aspiration fit originates with Belyaev and Levin (1972, 1974) and the entry fit with Liu and colleagues (1989). We cite both as given here. Return to [the product of efficiencies](#theory-10.1.1-p3), [the aspiration fit](#theory-10.1.1-p8), [its tested range](#theory-10.1.1-p9), [the loss just inside](#theory-10.1.1-p30), [the laminar limit](#theory-10.1.1-p34), [sloping tubes](#theory-10.1.1-p14), [tests in straight tubes](#theory-10.1.1-p18) or [bends and neglected losses](#theory-10.1.1-p36).

<a id="fuks58"></a>
[2] N. A. Fuks (1958). *The Mechanics of Aerosols*. Translated by E. Lachowicz from the 1955 original, CWL Special Publication 4-U. [DTIC AD0227876](https://archive.org/details/DTIC_AD0227876). §26, p. 139, Eq. 26.14, and §32, p. 178. Return to [the direction of the error](#theory-10.1.1-p7) or [settling in laminar flow](#theory-10.1.1-p37).

<a id="baron"></a>
[3] Paul A. Baron (2016). “Factors Affecting Aerosol Sampling.” *NIOSH Manual of Analytical Methods*, 5th ed., ch. AE. [CDC Stacks 202931](https://stacks.cdc.gov/view/cdc/202931). P. AE-8. Return to [the aspiration fit](#theory-10.1.1-p8).

<a id="astec"></a>
[4] N. Yamano and J. E. Brockmann (1989). *Aerosol Sampling and Transport Efficiency Calculation (ASTEC)*, version 1.0. NUREG/CR-5252, Sandia National Laboratories. [doi:10.2172/6065981](https://doi.org/10.2172/6065981). P. 7, and p. 35, Eq. 2.3-52. Return to [its tested range](#theory-10.1.1-p9) or [bends and neglected losses](#theory-10.1.1-p36).

<a id="fuks68"></a>
[5] N. A. Fuks (1968). *Advances in the Mechanics of Aerosols*. Edited machine translation of the 1961 original, Foreign Technology Division, FTD-MT-24-4-68. [DTIC AD0682062](https://archive.org/details/DTIC_AD0682062). Pp. 81–82, Eqs. 5.2–5.3 and Table 3. The result originates with Gormley and Kennedy (1949), whom we cite as given here. Return to [diffusion to the wall](#theory-10.1.1-p17).

<a id="kuang"></a>
[6] C. Kuang and A. Singh (2024). *Characterization of Transmission Losses of Particles with Dp > 1 µm in the Aerosol Observing System Inlet Stack*. DOE/SC-ARM-TR-305. [doi:10.2172/2375529](https://doi.org/10.2172/2375529). P. 1, and §§3.2 and 4, p. 8, Fig. 7. Return to [the measured inlet](#theory-10.1.1-p27).

<a id="wied"></a>
[7] Alfred Wiedensohler et al. (2012). “Mobility particle size spectrometers: harmonization of technical standards and data structure to facilitate high quality long-term observations of atmospheric particle number size distributions.” *Atmospheric Measurement Techniques* 5, 657–685. [doi:10.5194/amt-5-657-2012](https://doi.org/10.5194/amt-5-657-2012). P. 661, §3.1.4, p. 663, and §3.3.4, p. 664. Return to [counting efficiency](#theory-10.1.2-p1), [growth and drying](#theory-10.1.3-p1) or [standard conditions](#theory-10.1.3-p4).

<a id="ucpc"></a>
[8] A. Singh and C. Kuang (2024). *Ultrafine Condensation Particle Counter Instrument Handbook*. DOE/SC-ARM-TR-146. [OSTI record](https://www.osti.gov/biblio/1245986). §7.6, p. 7, Eqs. 1–2. Return to [counting noise](#theory-10.1.2-p5).

<a id="aps"></a>
[9] A. Singh, D. Campos and T. Subba (2026). *Aerodynamic Particle Sizer (APS) Instrument Handbook*. DOE/SC-ARM-TR-343. [doi:10.2172/3628757](https://doi.org/10.2172/3628757). P. 5, and p. 13, Table 5. Return to [the zero check](#theory-10.1.2-p6) or [quality flags](#theory-10.1.3-p11).

<a id="marlap"></a>
[10] MARLAP (2004). *Multi-Agency Radiological Laboratory Analytical Protocols Manual*, Vol. III, ch. 20, “Detection and Quantification Capabilities.” EPA 402-B-04-001C. [EPA PDF](https://www.epa.gov/sites/default/files/2015-05/documents/402-b-04-001c-20_final.pdf). Pp. 20-11, 20-15 to 20-16, 20-24, 20-47, 20-50 to 20-51 and 20-62, Eqs. 20.11, 20.27 and 20.55, Example 20.10 and Table 20.3. The paired formulas are credited to Currie (1968), whom we cite as given here. Return to [the low-count rule](#theory-10.1.4-p3), [judging the result](#theory-10.1.4-p4), [the detection limit](#theory-10.1.4-p6), [the exact test](#theory-10.1.4-p7) or [the large-blank formulas](#theory-10.1.4-p8).

<a id="belis"></a>
[11] C. A. Belis et al. (2019). *European Guide on Air Pollution Source Apportionment with Receptor Models*, revised version. European Commission Joint Research Centre. [doi:10.2760/439106](https://doi.org/10.2760/439106). P. 46. Return to [values near zero](#theory-10.1.4-p9).
