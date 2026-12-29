---
theorySection: true
theorySymbols:
  c: local-smoke-concentration@theory-9.3.1-p1
  x: local-distance-downwind@theory-9.3.1-p1
  t: local-time-since-start@theory-9.3.1-p1
  u: local-wind-speed@theory-9.3.1-p1
  L: local-pattern-length@theory-9.3.1-p1
  k: local-removal-rate@theory-9.3.1-p2
  π: local-circle-constant@theory-9.3.1-p2
  S: local-source-rate@theory-9.3.1-p3
  T: local-travel-time@theory-9.3.1-p10
  K: local-exposure-to-loss@theory-9.3.1-p10
  s: local-time-before-arrival@theory-9.3.1-p10
  i: local-cell-index@theory-9.3.2-p2
  n: local-number-of-steps@theory-9.3.2-p10
  j: local-step-index@theory-9.3.2-p10
  D: local-diffusion-coefficient@theory-9.3.2-p3
description: Follow smoke past a fixed monitor and along the wind, split its motion from its removal, and learn which errors a smaller time step can fix and which it cannot.
---

# 9.3 Chemical transport models and numerical methods

<a id="theory-9.3"></a>
<a id="theory-9.3-fig1"></a>
![The same band of smoke drawn three times, blowing to the right under rain that is heaviest near the middle. A fixed box stays put while air enters one side and leaves the other, and it holds a single average shade. A moving parcel rides the wind from a dashed starting circle to a solid one and turns paler as rain removes smoke. A grid divides the whole band into cells that pass air through shared faces, each with its own shade.](../../images/transport-models/toc.svg)

<a id="theory-9.3-p1"></a>
[Section 9.2](forcing-sensitivity-feedback.md#theory-9.2) took the forcing as given. For aerosols it depends on where the particles are, and a model finds that by keeping a *budget*, a count of what enters, leaves and is removed inside a chosen boundary. What changes between a box, trajectory and gridded transport model? Put a monitor in a smoky wind while rain falls. In two hours its reading drops from 2.31 to 1.80 µg m⁻³, a fall of 22%. Did the rain remove 22% of the smoke? Follow the air instead. What reaches the monitor at the end set out 20 km upwind with 3.00 µg m⁻³, so it has lost **40%**. The wind was bringing in thicker smoke while the rain thinned it, and the monitor saw only the difference. Each kind of model draws its boundary around different air. Solving the budget then adds errors of its own, which finer time steps and grid cells can shrink. Refinement cannot supply rain that the budget leaves out. Split the arriving air into two equal lanes that start alike and never mix, one dry and one with double the removal rate. The mean rate is unchanged, yet the lanes deliver **2.04 µg m⁻³** on average instead of **1.80**.

## Knowledge graph

<a id="theory-9.3-fig2"></a>
![A map of what decides how much smoke survives. A removal field k has strong rain on one side and weak rain on the other. Two smoke puffs ride the same wind for the same 2 hours along paths of equal length. Removal adds up along each path to give its exposure K. Path A meets stronger rain, so K is 0.51 and 60% is left. Path B has K of 0.29 and keeps 75%. An arrow from the field splits path A into two hidden lanes with equal starts, no mixing and the same mean k. The dry lane has K of 0 and the wet lane 1.02. The central comparison shows that one mean rate leaves 60%, while the two lanes leave 100% and 36%, a mean of 68%. Below, a solid plum line marks two lanes at 68% and a dashed dark line marks one rate at 60%. With exact motion, moving then removing in 1, 2, 4, 8 and 16 steps gives points that rise from 55.4% toward 60% and stay below 68%. A second panel samples each lane. The original mean rate predicts equal amounts in both, and the two-lane case predicts unequal amounts. If k is unknown, the 68% mean alone also fits one weaker rate. Check step error before comparing with samples. The case is constructed, and survival is relative to the start.](../../images/transport-models/graph.svg)

<a id="theory-9.3-p2"></a>
Start at the top with the two paths. The puffs ride the same wind for the same two hours, yet path A keeps 60% of the smoke it started with and path B keeps 75%. Path A runs from 0 to 20 km, through the stronger rain, and path B from 50 to 70 km. What counts is the *exposure* $K$ of a path, the removal rate added up over the travel time. The rest of the section follows path A. Now look right. Two hidden lanes start with equal smoke, one dry and one twice as wet. Their mean rate is that of path A, yet together they keep 68%, because the dry lane loses nothing while the wet lane still keeps 36%. Path A starts with 3.00 µg m⁻³, so 68% is the 2.04 of the opening, and the 8 points between 60% and 68% are 0.24 µg m⁻³.

<a id="theory-9.3-p3"></a>
The two boxes at the bottom do different jobs. In the left plot we move the air exactly, then remove smoke at the rate found where it arrives. The first triangle shows one two-hour step. It leaves 1.663 µg m⁻³, or 55.4% of the initial 3.00. With 2, 4, 8 and 16 steps the triangles approach 60%, but no number of steps can add the missing lanes. The right box asks what a measurement could add. The final mean of 68% would also fit a weaker rate. Separate samples can distinguish the lanes if they started equal and stayed unmixed. We take these jobs in order. Which budget are we solving? Is it solved accurately? Is it the right budget? The first question needs a boundary, and some smoke to put inside it.

<a id="theory-9.3.1"></a>
## 9.3.1 Box and trajectory budgets

<a id="theory-9.3.1-p1"></a>
Let $c(x,t)$ be the mass of smoke particles per volume of air, in µg m⁻³, at distance $x$ downwind, in km, and time $t$, in hours. The wind blows at a constant $u=10$ km h⁻¹, and the air keeps its density. The smoke starts in a smooth wave, $c_0(x)=2+\cos(2\pi x/L)$ µg m⁻³, which repeats every $L=100$ km. All of these values are invented.

<a id="theory-9.3.1-p2"></a>
Rain removes smoke at the rate $k$, the fraction lost per hour at each instant. At a steady 0.2 h⁻¹, one hour takes 18% and not 20%, because the loss acts on what is left. The rain is heavier in some places than in others and stays where it is, with $k(x)=0.2+0.1\sin(2\pi x/L)$ h⁻¹, where $\pi$ is the circle constant. So $k$ is highest at 25 km and lowest at 75 km. We prescribe this pattern to have something uneven to cross. It is not a law for how rain collects particles.

<a id="theory-9.3.1-p3"></a>
Draw a boundary around a section of air with width $\Delta x$ along the wind. Through each unit area, smoke enters the upwind face at the rate $uc_{\text{in}}$ and leaves the downwind face at $uc_{\text{out}}$. The amount inside changes by inflow minus outflow [[1]](#ketcheson "Ketcheson et al. (2020) · Notebook “Advection”, sections “Conservation of mass” and “Advection” · Mass in a section of tube changes by the flux in minus the flux out, and the flux is density times speed."). Divide the net flux per unit area by the width to get the rate of change per unit volume, $u(c_{\text{in}}-c_{\text{out}})/\Delta x$. Add the source per unit volume $S$, in µg m⁻³ h⁻¹, and subtract what the rain takes [[2]](#sp "Seinfeld & Pandis (2016) · §25.3, p. 1020, Eq. 25.26 · Mass balance with transport, chemical production, emission and removal."). Shrink the section, and the transport term becomes *minus* $u$ times the slope of $c$. Where the smoke thins downwind the slope is negative, so the wind raises the concentration.

<a id="theory-9.3.1-eq1"></a>
[Equation 9.3.1.1](#theory-9.3.1-eq1) · The budget at a point

$$
\frac{\partial c}{\partial t}=-u\frac{\partial c}{\partial x}-kc+S .
$$

<a id="theory-9.3.1-p4"></a>
The source stays in the equation for a test in §9.3.3. Until then $S=0$. We also leave out mixing between neighboring air, vertical motion and any growth of the particles.

### What does the monitor see?

<a id="theory-9.3.1-p5"></a>
Put the monitor at $x=20$ km. At the start the wind raises its reading by 0.60 µg m⁻³ per hour and the rain lowers it by 0.68, so it falls by just 0.08 µg m⁻³ per hour. As the wind brings in less extra smoke, the decline steepens. Suppose we took the whole two-hour decline for removal. From the two readings, 2.309 and 1.802 µg m⁻³ shown to three decimal places, we would infer a rate of $\ln(2.309/1.802)/2=0.124$ h⁻¹. That is less than half the 0.255 h⁻¹ that the arriving air met on average, found from the path in [Equation 9.3.1.3](#theory-9.3.1-eq3). A single record cannot tell weak removal from strong removal hidden by thicker smoke blowing in. A second monitor upwind would help, and so would a [gas that rain leaves alone](../dynamics/air-mass-histories.md#theory-7.4.3-p3).

### What does a box average away?

<a id="theory-9.3.1-p6"></a>
In this section a *box model* keeps one concentration for all the air inside a fixed boundary, as if it were always stirred. The box is open to the wind. Air passes through in the time given by the box length divided by the wind speed [[2]](#sp "Seinfeld & Pandis (2016) · §25.1.2, p. 1014, and §25.2.1, p. 1015, Eqs. 25.1–25.5 · Mass balance of a fixed, well-mixed box, and the residence time of air over it."). Section 1.2 worked out such a [reservoir budget](../thermodynamics/residence-times.md#theory-1.2.2). The box in the opening picture is a short one, with thicker smoke entering than leaving. Make ours one whole wave, 100 km long. What leaves at one end then equals what enters at the other, and transport drops out of the mean. First take the mean of the real, uneven smoke, before anything is stirred. Write $\langle c\rangle$ for that mean along the box and a prime for the departure from it.

<a id="theory-9.3.1-eq2"></a>
[Equation 9.3.1.2](#theory-9.3.1-eq2) · The budget of the actual mean

$$
\begin{aligned}
\frac{d\langle c\rangle}{dt}&=-\langle kc\rangle\\
&=-\langle k\rangle\langle c\rangle-\langle k'c'\rangle .
\end{aligned}
$$

<a id="theory-9.3.1-p7"></a>
A stirred box has no departures, so a box model keeps only the first term. The second, the *covariance*, asks whether the thick smoke sits in the heavy rain. At the start it does not, on balance, and the covariance is zero. Then the wind carries thick smoke toward the heaviest rain, and the covariance grows to 0.022 µg m⁻³ h⁻¹ after two hours. The stirred box ends at 1.341 µg m⁻³. The actual mean is 1.315, about 2% lower. Wind cannot remove smoke, yet it changes how much is removed.

<a id="theory-9.3.1-p8"></a>
Check which box an author means. In one aerosol textbook a “box model” is closed. It describes one parcel, moving or still, that exchanges nothing with the air around it, and it can also run inside each cell of a grid [[3]](#topping "Topping & Bane (2022) · Chapter 7 opening, p. 259 · A zero-dimensional air parcel without mass exchange, moving or stationary, used alone or in each grid box of a three-dimensional model."). Ours is open and stays put.

### What does a parcel remember?

<a id="theory-9.3.1-p9"></a>
A *trajectory model* moves its boundary with the wind. No smoke crosses the sides, so only sources and losses act on the parcel [[2]](#sp "Seinfeld & Pandis (2016) · §25.1.2, p. 1013, and §25.2.2, p. 1017, Eqs. 25.15–25.17 · A parcel that moves with the wind exchanges no mass with its surroundings except emissions through its base, so the advection terms are absent."). This is the rider’s view from [§7.3.1](../dynamics/plume-dispersion.md#theory-7.3.1), where the monitor is the mast. The price is that a parcel does not mix with its neighbors.

<a id="theory-9.3.1-p10"></a>
To predict a reading at $x$ after a time $T$, trace the wind back to where that air began, at $x-uT$. Then add up the removal rate along the way. Let $s$ be the time before arrival. The sum is the exposure $K$, which has no units.

<a id="theory-9.3.1-eq3"></a>
[Equation 9.3.1.3](#theory-9.3.1-eq3) · Concentration of the arriving air

$$
\begin{aligned}
c(x,T)&=c_0(x-uT)\,e^{-K},\\
K&=\int_0^T k(x-us)\,ds .
\end{aligned}
$$

<a id="theory-9.3.1-p11"></a>
For the monitor, $T=2$ h and the air began at $x=0$ with 3.00 µg m⁻³. Its exposure is 0.51, a mean rate of 0.255 h⁻¹ over the two hours, so it arrives with $3.00\,e^{-0.51}=1.80$. The three budgets now give three declines for the same smoke, and all three are correct. The last row is the actual mean, and the stirred box would have said 1.34.

| Budget | Start, µg m⁻³ | After 2 h, µg m⁻³ | Change |
| --- | ---: | ---: | ---: |
| Fixed monitor at 20 km | 2.31 | 1.80 | −22% |
| Parcel that arrives there | 3.00 | 1.80 | −40% |
| Actual mean over the 100 km box | 2.00 | 1.32 | −34% |

<details class="theory-proof">
<summary>Show full derivation · From the budget to the exposure (Equations 9.3.1.4–9.3.1.5)</summary>

<a id="theory-9.3.1-p12"></a>
Let the position move with the wind, so that $dx/dt=u$. The chain rule turns the left side and the transport term of [Equation 9.3.1.1](#theory-9.3.1-eq1) into one derivative along the path. With $S=0$ it integrates directly.

<a id="theory-9.3.1-eq4" tabindex="-1"></a>
[Equation 9.3.1.4](#theory-9.3.1-eq4) · Follow the air

$$
\begin{aligned}
\frac{dc}{dt}&=\frac{\partial c}{\partial t}+u\frac{\partial c}{\partial x}=-kc,\\
\ln\frac{c(x,T)}{c_0(x-uT)}&=-\int_0^T k(x-us)\,ds\\
&=-K .
\end{aligned}
$$

<a id="theory-9.3.1-p13"></a>
Write the rate as $k=k_0+k_1\sin(2\pi x/L)$, with $k_0=0.2$ and $k_1=0.1$ h⁻¹, and integrate the sine.

<a id="theory-9.3.1-eq5" tabindex="-1"></a>
[Equation 9.3.1.5](#theory-9.3.1-eq5) · Exposure in this rain

$$
\begin{aligned}
K&=k_0T+\frac{k_1L}{2\pi u}\\
&\quad\times\left[\cos\frac{2\pi(x-uT)}{L}-\cos\frac{2\pi x}{L}\right].
\end{aligned}
$$

<a id="theory-9.3.1-p14"></a>
At $x=20$ km this is $0.4+0.159\,(1-0.309)=0.510$. Two limits check it. Without the uneven part, $k_1=0$ and $K=k_0T$. After a whole wave, $uT=L$, the cosines cancel and every parcel has met the same rain.

<a id="theory-9.3.1-p15"></a>
For the mean, average [Equation 9.3.1.1](#theory-9.3.1-eq1) over one wave. The transport term integrates to $u[c(0,t)-c(L,t)]/L=0$. Substitute $k=\langle k\rangle+k'$ and $c=\langle c\rangle+c'$, and the two cross terms average to zero. That leaves [Equation 9.3.1.2](#theory-9.3.1-eq2). With the covariance dropped, the box decays as $2e^{-0.4}=1.341$.

</details>

<a id="theory-9.3.1-p16"></a>
Back at the monitor, one parcel gives one reading. For a map of the smoke we need many parcels, or a grid that covers all the air at once. How does a grid pass smoke along without losing any?

<a id="theory-9.3.2"></a>
## 9.3.2 Spatial transport and process splitting

<a id="theory-9.3.2-p1"></a>
A *gridded transport model* is a row of boxes that share their faces. What leaves one cell enters the next. If both cells use the same number for the shared face, the transfers cancel in the total, whatever that number is [[1]](#ketcheson "Ketcheson et al. (2020) · Notebook “Approximate_solvers”, section “Finite volume methods” · Interior flux differences cancel in the sum over cells, so only the outer boundaries change it.").

<a id="theory-9.3.2-p2"></a>
The simplest choice is the *upwind* rule, met for growing particles in [§5.3.4](../dynamics/general-dynamic-equation.md#theory-5.3.4). Give the face the concentration of the cell that the air is leaving. Let $i$ number the cells along the wind, $\Delta x$ be their width and $\Delta t$ the time step. In cell $i$ the mean concentration is $c_i$, the removal rate $k_i$ and the source $S_i$, which stays zero until §9.3.3. Everything on the right is taken at the start of the step.

<a id="theory-9.3.2-eq1"></a>
[Equation 9.3.2.1](#theory-9.3.2-eq1) · One upwind step

$$
\begin{aligned}
c_i^{\text{new}}&=c_i-\mathrm{Co}\,(c_i-c_{i-1})\\
&\quad+\Delta t\,(S_i-k_ic_i),\\
\mathrm{Co}&=\frac{u\,\Delta t}{\Delta x} .
\end{aligned}
$$

<a id="theory-9.3.2-p3"></a>
The *Courant number* $\mathrm{Co}$ is the share of a cell that the wind crosses in one step. For transport alone, the rule is stable up to $\mathrm{Co}=1$ [[2]](#sp "Seinfeld & Pandis (2016) · §25.6.4, p. 1045, Eq. 25.131 · The Courant limit for the upwind scheme."). With removal and no source, keep $\mathrm{Co}+k_i\Delta t\le1$ in every cell, or a smoky cell with clean air upwind can go negative. Stable does not mean sharp. Smoke that has just entered a cell is spread through all of it, so some moves on too early. This *numerical diffusion* smears the pattern [[2]](#sp "Seinfeld & Pandis (2016) · §25.6.4, p. 1043, Eq. 25.128 · Upwind advection spreads material artificially into the next cell, and the error accumulates."). The total stays right while the peaks sink. It acts like a diffusion coefficient $D_{\text{num}}=u\,\Delta x\,(1-\mathrm{Co})/2$ (derived below as [Equation 9.3.2.2](#theory-9.3.2-eq2)). At fixed Courant number, narrower cells reduce the smearing. On the same grid, a smaller time step increases it.

<details class="theory-proof">
<summary>Show full derivation · Where the smearing comes from (Equation 9.3.2.2)</summary>

<a id="theory-9.3.2-p4"></a>
In one upwind step without loss or source, a share $\mathrm{Co}$ of the smoke moves one cell and the rest stays. The mean move is $\mathrm{Co}\,\Delta x=u\,\Delta t$, which is right. The moves also have a variance. Diffusion with coefficient $D$ adds a variance of $2D\,\Delta t$ in the same time, so we can match the two.

<a id="theory-9.3.2-eq2" tabindex="-1"></a>
[Equation 9.3.2.2](#theory-9.3.2-eq2) · Diffusion added by the upwind rule

$$
\begin{aligned}
2D_{\text{num}}\,\Delta t&=\mathrm{Co}\,\Delta x^2-\mathrm{Co}^2\Delta x^2,\\
D_{\text{num}}&=\frac{u\,\Delta x}{2}\,(1-\mathrm{Co}) .
\end{aligned}
$$

<a id="theory-9.3.2-p5"></a>
At $\mathrm{Co}=1$ the smoke moves exactly one cell and nothing smears. The same spread appears in Particula’s [transport in prescribed winds](../dynamics/prescribed-transport.md#numerical-spread-on-a-fixed-grid), in a form that includes real diffusion.

<a id="theory-9.3.2-p6"></a>
With removal, each new value is a sum of old ones with weights $\mathrm{Co}$ and $1-\mathrm{Co}-k_i\Delta t$, plus the source. Without a source, weights of zero or more cannot make negative smoke, which gives the condition above. The signed test source in §9.3.3 has no such guarantee.

</details>

### Does it matter whether we move or remove first?

<a id="theory-9.3.2-p7"></a>
The upwind step moved the smoke and removed some of it in one formula. Many models give these jobs to separate routines that take turns. This is *operator splitting* [[2]](#sp "Seinfeld & Pandis (2016) · §25.6.1.3, pp. 1035–1036, Eqs. 25.100–25.101 · Processes solved separately and applied in series, and a symmetric order with half steps of transport."). It brings an error of its own, so set the grid aside until we test a model in §9.3.3, and give each routine a perfect answer for its own task. Moving shifts the smoke by exactly $u\,\Delta t$. Removal multiplies it by exactly $e^{-k\Delta t}$. Any error now comes from taking turns.

<a id="theory-9.3.2-p8"></a>
Follow the air that reaches the monitor in one two-hour step. Move first, and the smoke meets two hours of the rain at 20 km, the heavier end of its path. That leaves 1.66 µg m⁻³. Remove first, and it meets two hours of the lighter rain at $x=0$, which leaves 2.01. The exact answer, 1.80, lies between. We call either order *one-sided*. Now split the removal instead. Apply removal for one hour before the move and one hour after it. The result is 1.83. This is a *symmetric* order, also called Strang splitting [[4]](#langtangen "Langtangen & Linge (2017) · §5.6.2, p. 388 · Half a step of one process, a full step of the other, then half a step of the first."). Seinfeld and Pandis show the version with the half steps given to transport [[2]](#sp "Seinfeld & Pandis (2016) · §25.6.1.3, pp. 1035–1036, Eq. 25.101 · Half a step of transport, a full step of chemistry, then half a step of transport.").

<a id="theory-9.3.2-p9"></a>
If it rained equally everywhere, all three would be exact. The order matters because the rate changes along the path.

<a id="theory-9.3.2-p10"></a>
With $n$ steps, $\Delta t=T/n$, the parcel stops at the places $x_j=x-uT+ju\,\Delta t$, where $j$ counts forward from 0 at the start to $n$ at the monitor. With exact motion, every order starts from the same air. Its only error is in the exposure, which it replaces with a sum over the stops.

<a id="theory-9.3.2-eq3"></a>
[Equation 9.3.2.3](#theory-9.3.2-eq3) · Exposure as a split model counts it

$$
\begin{aligned}
&K_{\text{move, then remove}}\\
&\quad=\Delta t\sum_{j=1}^{n}k(x_j),\\
&K_{\text{symmetric}}\\
&\quad=\Delta t\sum_{j=1}^{n-1}k(x_j)\\
&\qquad+\tfrac12\Delta t\,[k(x_0)+k(x_n)] .
\end{aligned}
$$

<a id="theory-9.3.2-p11"></a>
These are familiar estimates of the area under a curve. The first uses rectangles, as high as the curve where each step ends. Removing first uses the start of each step instead, so $j$ runs from 0 to $n-1$. The symmetric order uses trapezoids. For small steps, halving the step about halves the rectangle error and cuts the trapezoid error to about a quarter, unless the leading error happens to cancel. Langtangen and Linge give the same first and second order for splitting ordinary differential equations [[4]](#langtangen "Langtangen & Linge (2017) · §§5.6.1–5.6.2, pp. 387–388 · Ordinary splitting has an error proportional to the step, and Strang splitting to its square."). Here both follow from the sums, because $k$ varies smoothly along the path.

<a id="theory-9.3.2-p12"></a>
Check it over the whole pattern and not only at the monitor. The code compares both orders with [Equation 9.3.1.3](#theory-9.3.1-eq3) at 128 evenly spaced places. It reports the root-mean-square (RMS) error, the square root of the mean squared difference. It then repeats the one-step case at the monitor and tries a second monitor at 35 km, for use at the end. It needs only NumPy. Predict first. If four steps of move, then remove give 0.029 µg m⁻³, what will eight give?

```python
import numpy as np

length = 100.0  # km, one repeat of the pattern
wind = 10.0  # km/h
duration = 2.0  # h
wavenumber = 2 * np.pi / length  # 1/km


def initial(position):
    return 2 + np.cos(wavenumber * position)  # µg/m³


def removal_rate(position):
    return 0.2 + 0.1 * np.sin(wavenumber * position)  # 1/h


def exact(arrival):
    start = arrival - wind * duration
    uneven = np.cos(wavenumber * start) - np.cos(wavenumber * arrival)
    exposure = 0.2 * duration + 0.1 * uneven / (wavenumber * wind)
    return initial(start) * np.exp(-exposure)


def move_then_remove(arrival, steps):
    time_step = duration / steps
    position = arrival - wind * duration
    smoke = initial(position)
    for _ in range(steps):
        position = position + wind * time_step
        smoke = smoke * np.exp(-time_step * removal_rate(position))
    return smoke


def symmetric(arrival, steps):
    time_step = duration / steps
    position = arrival - wind * duration
    smoke = initial(position)
    for _ in range(steps):
        smoke = smoke * np.exp(-0.5 * time_step * removal_rate(position))
        position = position + wind * time_step
        smoke = smoke * np.exp(-0.5 * time_step * removal_rate(position))
    return smoke


def rms(error):
    return np.sqrt(np.mean(error**2))


places = np.arange(128) * length / 128  # km, without the repeated end point
truth = exact(places)
print(f"monitor at 20 km  {exact(20.0):.3f} µg/m³")
print(f"mean over 100 km  {truth.mean():.3f} µg/m³")
print(f"stirred box       {2 * np.exp(-0.2 * duration):.3f} µg/m³")
print("\nsteps  move, then remove  symmetric   (RMS error, µg/m³)")
for steps in (4, 8, 16, 32, 64, 128):
    one_sided = rms(move_then_remove(places, steps) - truth)
    balanced = rms(symmetric(places, steps) - truth)
    print(f"{steps:5d}  {one_sided:17.6f}  {balanced:9.6f}")

print("\nplace  steps    exact  move, then remove  symmetric   (µg/m³)")
for place, steps in ((20.0, 1), (35.0, 4)):
    results = [f(place, steps) for f in (move_then_remove, symmetric)]
    print(
        f"{place:5.0f}  {steps:5d}  {exact(place):7.4f}"
        f"  {results[0]:17.4f}  {results[1]:9.4f}"
    )
```

```text
monitor at 20 km  1.802 µg/m³
mean over 100 km  1.315 µg/m³
stirred box       1.341 µg/m³

steps  move, then remove  symmetric   (RMS error, µg/m³)
    4           0.029163   0.001458
    8           0.014618   0.000364
   16           0.007321   0.000091
   32           0.003663   0.000023
   64           0.001832   0.000006
  128           0.000916   0.000001

place  steps    exact  move, then remove  symmetric   (µg/m³)
   20      1   1.8015             1.6626     1.8285
   35      4   1.4386             1.4409     1.4409
```

<a id="theory-9.3.2-p13"></a>
Here each doubling of the steps about halves the first column and quarters the second. Four symmetric steps beat 64 one-sided ones. How small must a step be? No single number serves every model, because it depends on the processes and the case [[2]](#sp "Seinfeld & Pandis (2016) · §25.6.1.3, p. 1036 · Splitting error vanishes with the step, but the largest allowable step is hard to know beforehand and depends on the processes and scenario."). Here the error depends on how the removal rate varies along the path and where each step samples it. For small steps of move, then remove, the error in exposure is about half a step times the difference between the rate at the finish and the rate at the start (derived below in [Equation 9.3.2.4](#theory-9.3.2-eq4)). If the rate is the same at both ends of the path, that leading error is zero and the two orders agree. The smaller trapezoid error can remain. All of this assumes that the rate varies smoothly. With a sharp edge to the rain the error can jump up and down as the steps double, so try several doublings.

<details class="theory-proof">
<summary>Show full derivation · Where the splitting error comes from (Equation 9.3.2.4)</summary>

<a id="theory-9.3.2-p14"></a>
Follow one parcel through $n$ steps of moving, then removing. Each step multiplies the smoke by $e^{-k(x_j)\Delta t}$ at the place just reached. The exponents add, which gives the first line of [Equation 9.3.2.3](#theory-9.3.2-eq3). In the symmetric order, the half step that ends at a stop and the half step that begins there use the same rate. They join into one full step, except at the two ends. Subtract the two lines.

<a id="theory-9.3.2-eq4" tabindex="-1"></a>
[Equation 9.3.2.4](#theory-9.3.2-eq4) · What the one-sided order adds

$$
\begin{aligned}
&K_{\text{move, then remove}}-K_{\text{symmetric}}\\
&\quad=\frac{\Delta t}{2}\left[k(x)-k(x-uT)\right].
\end{aligned}
$$

<a id="theory-9.3.2-p15"></a>
The difference is proportional to the step and to the change in rate from start to finish. For small steps the trapezoid sum itself is off by an amount proportional to $\Delta t^2$. At the monitor $k$ rises from 0.200 to 0.295 h⁻¹, so with four steps the one-sided exposure exceeds the symmetric estimate by 0.024. Applying removal first reverses that difference. Compared with the exact path integral, moving first overestimates exposure by 0.023 and underestimates the arriving concentration by 2.3%.

</details>

<a id="theory-9.3.2-p16"></a>
We could measure the splitting errors because the exact answer was known. In a full transport model we seldom know the exact solution. Particula’s [split simulation](../../guide/processes/numerical-integration.md#compose-deterministic-processes) offers both kinds of order for its own processes, and the guide shows [how to check the step](../../guide/processes/numerical-integration.md#check-the-split-interval-against-the-accuracy-you-need). To carry a tracer on a grid, start from the [prescribed flow guide](../../guide/processes/parcels.md#use-one-flow-for-parcels-and-stationary-grids). How much accuracy is worth paying for, and how can we test a model without an exact answer?

<a id="theory-9.3.3"></a>
## 9.3.3 Convergence and computational cost

<a id="theory-9.3.3-p1"></a>
Set a target before starting the clock. Keep the exact motion, and say we want an RMS error of at most 0.001 µg m⁻³. Double the number of steps until each scheme gets there. The one-sided order needs 128 steps and the symmetric order needs 8. Our symmetric step evaluates removal twice. Is it still cheaper?

| Scheme | Steps | RMS error, µg m⁻³ | Median time, µs |
| --- | ---: | ---: | ---: |
| Move, then remove | 64 | 0.00183 | 327 |
| Move, then remove | 128 | 0.00092 | 650 |
| Symmetric | 4 | 0.00146 | 42 |
| Symmetric | 8 | 0.00036 | 80 |

<a id="theory-9.3.3-p2"></a>
Yes. The symmetric scheme reaches the target in about one eighth of the time. Each of its steps takes nearly twice as long, but it needs only one sixteenth as many. The ratio belongs to steps that double. If any number is allowed, the one-sided order first passes at 118 steps, in 598 µs, and the symmetric at 5, in 51 µs, and the ratio is about twelve.

<a id="theory-9.3.3-p3"></a>
*How we timed it.* Each time is one call of `move_then_remove` or `symmetric` at the 128 places, setup included and error calculation excluded. The timed script does the same arithmetic in the same order, in double precision with Python 3.12.12 and NumPy 2.3.4, on one logical processor of an AMD Ryzen AI 9 HX 370 in a shared workstation. The core type was not recorded. Each time is the middle of three run medians, which agreed within 1%. Each run took 41 samples of about 4 ms, in shuffled order.

<a id="theory-9.3.3-p4"></a>
These times belong to one small test and one target, and yours will differ. A full model adds chemistry and transport on a grid. Their costs and errors are missing here, so the saving need not carry over. They need a test of their own.

### How do we test a model without an exact answer?

<a id="theory-9.3.3-p5"></a>
Choose the answer and work out which problem it solves. This is a *manufactured solution* [[4]](#langtangen "Langtangen & Linge (2017) · §2.2.3, pp. 100–101 · Choose a solution, fit the source, boundary and initial data to it, then measure the error on finer and finer meshes."). We pick smoke that rides the wind and fades everywhere at the mean rate, $k_0=0.2$ h⁻¹, and mark it with a star, $c^*(x,t)=e^{-k_0t}c_0(x-ut)$. That is not how our uneven rain behaves. So we ask which source $S$ would make it true, by putting $c^*$ into [Equation 9.3.1.1](#theory-9.3.1-eq1).

<a id="theory-9.3.3-eq1"></a>
[Equation 9.3.3.1](#theory-9.3.3-eq1) · The source that makes the chosen answer true

$$
\begin{aligned}
S&=\frac{\partial c^*}{\partial t}+u\frac{\partial c^*}{\partial x}+kc^*\\
&=(k-k_0)\,c^* .
\end{aligned}
$$

<a id="theory-9.3.3-p6"></a>
Where it rains harder than average the source adds smoke, and where it rains less it takes smoke away. Half the pattern has a negative source, so it cannot be read as an emission. It exists only to test the code. Derive it by hand (worked below as [Equation 9.3.3.2](#theory-9.3.3-eq2)) and type it in separately. If the source borrowed the solver’s own `removal_rate`, a mistake there would enter both sides and cancel.

<a id="theory-9.3.3-p7"></a>
Now leave the exact motion and go back to the upwind grid of [Equation 9.3.2.1](#theory-9.3.2-eq1), with this source switched on. It moves and removes in one formula, so nothing is split. The pattern repeats, so the ends join, and air leaving the last cell enters the first. The code stores the value at the center of each cell in place of the cell mean. The update is the same, and for a smooth pattern the two differ only in proportion to $\Delta x^2$, less than the first-order error we are testing. First refine the grid with a time step so small that it hardly counts. Then hold 128 cells and refine only the step. What should happen to the error as the step shrinks?

<details class="theory-proof">
<summary>Show a worked check · Derive the source and run the grid test (Equation 9.3.3.2)</summary>

<a id="theory-9.3.3-p8"></a>
The chosen answer changes in time for two reasons. It fades at the rate $k_0$, and the wind carries its pattern past. The second part cancels the transport term. Write the uneven part of the rain as $k-k_0=k_1\sin(2\pi x/L)$, with $k_1=0.1$ h⁻¹.

<a id="theory-9.3.3-eq2" tabindex="-1"></a>
[Equation 9.3.3.2](#theory-9.3.3-eq2) · What is left after the transport cancels

$$
\begin{aligned}
\frac{\partial c^*}{\partial t}&=-k_0c^*-u\frac{\partial c^*}{\partial x},\\
S&=-k_0c^*+kc^*\\
&=k_1\sin\!\left(\frac{2\pi x}{L}\right)c^* .
\end{aligned}
$$

<a id="theory-9.3.3-p9"></a>
The function `chosen_source` evaluates the last expression directly. The optional `source_factor` multiplies it, so 0 leaves the source out and −1 reverses it. Run the [first block](#theory-9.3.2-p12), with its original wind, before this one.

```python
def chosen_answer(position, time):
    start = position - wind * time
    return np.exp(-0.2 * time) * (2 + np.cos(wavenumber * start))


def chosen_source(position, time):
    # Derived by hand. Does not call removal_rate.
    return 0.1 * np.sin(wavenumber * position) * chosen_answer(position, time)


def upwind(cells, steps, source_factor=1.0):
    position = np.arange(cells) * length / cells  # km, cell centers
    time_step = duration / steps
    courant = wind * time_step * cells / length
    smoke = chosen_answer(position, 0.0)
    for step in range(steps):
        # np.roll joins the ends: the first cell receives from the last.
        transport = -courant * (smoke - np.roll(smoke, 1))
        source = source_factor * chosen_source(position, step * time_step)
        loss = removal_rate(position) * smoke
        smoke = smoke + transport + time_step * (source - loss)
    return smoke, rms(smoke - chosen_answer(position, duration))


print("cells  error with 4096 steps, µg/m³")
for cells in (32, 64, 128, 256):
    print(f"{cells:5d}  {upwind(cells, 4096)[1]:.4f}")

print("\n128 cells\nsteps  Courant  change from previous  error, µg/m³")
previous = None
for steps in (32, 64, 128, 256, 512):
    smoke, error = upwind(128, steps)
    change = "     -" if previous is None else f"{rms(smoke - previous):.4f}"
    courant = wind * duration / steps * 128 / length
    print(f"{steps:5d}  {courant:7.2f}  {change:>20}  {error:.4f}")
    previous = smoke

print("\nCourant number 0.4\ncells  steps  error, µg/m³")
for cells in (64, 128, 256):
    steps = cells // 2
    print(f"{cells:5d}  {steps:5d}  {upwind(cells, steps)[1]:.4f}")

print("\n4096 steps, error in µg/m³\nsource    64 cells  512 cells")
for name, factor in (("correct", 1), ("missing", 0), ("reversed", -1)):
    coarse, fine = (upwind(cells, 4096, factor)[1] for cells in (64, 512))
    print(f"{name:8s}  {coarse:8.4f}  {fine:9.4f}")
```

</details>

<a id="theory-9.3.3-p10"></a>
The program folded into the worked check above prints these four tables. In each, the error is the RMS difference from the chosen answer after two hours.

```text
cells  error with 4096 steps, µg/m³
   32  0.0552
   64  0.0284
  128  0.0144
  256  0.0072

128 cells
steps  Courant  change from previous  error, µg/m³
   32     0.80                     -  0.0093
   64     0.40                0.0070  0.0101
  128     0.20                0.0035  0.0120
  256     0.10                0.0017  0.0132
  512     0.05                0.0009  0.0138

Courant number 0.4
cells  steps  error, µg/m³
   64     32  0.0200
  128     64  0.0101
  256    128  0.0051

4096 steps, error in µg/m³
source    64 cells  512 cells
correct     0.0284     0.0036
missing     0.1927     0.1820
reversed    0.3670     0.3621
```

<a id="theory-9.3.3-p11"></a>
Refining the grid works as it should. From 32 to 256 cells the error falls from 0.0552 to 0.0072 µg m⁻³, about half for each doubling, which is first order. In the second table, each halving of the step changes the solution less, by 0.0070, then 0.0035, then 0.0017. It looks like success. Yet the error against the chosen answer *grows*, from 0.0093 to 0.0138 µg m⁻³.

<a id="theory-9.3.3-p12"></a>
Two errors partly canceled. A large time step hid some of the grid’s smearing. As the Courant number fell from 0.8 to 0.05, the factor $1-\mathrm{Co}$ in the [numerical diffusion](#theory-9.3.2-p3) grew 4.75 times. The full error grew only 1.49 times, because the time step also approximates the loss and the source. The steps were converging, but on the answer of the 128-cell grid, whose error is about 0.0145 µg m⁻³. To approach the chosen answer, refine space and time together along a stable path. The third table does so at $\mathrm{Co}=0.4$, and the error halves with each doubling. An unstable path can fool us at first. At $\mathrm{Co}=1.28$, or 20 steps for 128 cells, the error falls from 0.014 to 0.007 µg m⁻³ at 256 cells, then jumps to 0.26 at 512.

<a id="theory-9.3.3-p13"></a>
Does the test notice mistakes? The last table leaves the source out, then reverses its sign. With 512 cells the errors are 0.18 and 0.36 µg m⁻³, against 0.0036 with the correct source, and a finer grid hardly changes them. With the correct source, the measured convergence supports the expected first-order accuracy for this smooth, periodic test. Whether real rain removes smoke at the assumed rate is a separate question.

### What if the model has the wrong rain?

<a id="theory-9.3.3-p14"></a>
We have met one error that a smaller step cannot fix, the smearing by the grid. Finer cells reduce that one. The next survives both if the model is given only the average rain. Go back to the monitor and the exact motion, with $S=0$ again. Suppose the rain falls in streaks. Two equal lanes run side by side and never mix. They start with the same smoke in the same wind. One is dry. The other has twice the rate $k(x)$ everywhere, so the average rate of the two is the one we have used all along. The monitor samples both equally. The dry lane arrives with all of its smoke, 3.00 µg m⁻³. The wet lane has twice the exposure and arrives with $3.00\,e^{-1.02}=1.08$. Their mean is 2.04, or 68% of the start.

<a id="theory-9.3.3-eq3"></a>
[Equation 9.3.3.3](#theory-9.3.3-eq3) · Share left by two lanes and by one mean rate

$$
\begin{aligned}
\tfrac12\left(1+e^{-2K}\right)&=e^{-K}\cosh K\\
&\ge e^{-K} .
\end{aligned}
$$

<a id="theory-9.3.3-p15"></a>
Both sides are shares of the common start, $c_0(x-uT)$. The hyperbolic cosine exceeds 1 whenever there is any loss, so with equal starts the mean rate always removes too much. It is a covariance again, as in [Equation 9.3.1.2](#theory-9.3.1-eq2), but the mean now runs across the lanes. Along the wind its sign depended on where the smoke met the rain. Across lanes with equal starts it is negative, because the rate is higher where less smoke remains. Unequal starts can reverse the result. Put 1 µg m⁻³ in the dry lane and 5 in the wet one, still 3 on average, and the lanes deliver 1.40, less than the 1.80 of the mean rate. With equal starts, the smoke that is left sits mostly in the dry lane, where the rain cannot reach it.

<a id="theory-9.3.3-fig1"></a>
![Concentration at 20 km after 2 h, plotted against 1 to 64 time steps. With one mean removal rate, three splitting orders converge on 1.80 µg m⁻³. Remove then move falls from 2.01, move then remove rises from 1.66, and the symmetric order starts at 1.83. A level line at 2.04 marks the exact mean of two unmixed lanes with equal starts. The gap of 0.24 remains.](../../images/transport-models/receptor.svg)

**Figure 9.3.3.1.** More time steps do not close the gap. The curves split one mean removal rate from the motion in three orders, for the air that reaches the monitor. The symmetric order applies removal for half a step, moves the air for a full step, then applies removal for another half step. All approach 1.80 µg m⁻³. The two lanes start equal, never mix and have the same mean rate, with an exact mean of 2.04. The vertical axis starts at 1.63. The one-step result of 2.01 falls near 2.04 by coincidence and moves away as steps are added. Both cases are synthetic.

<a id="theory-9.3.3-p16"></a>
Follow any curve to the right. It approaches the exact answer for one rate even as it misses the two-lane mean. The remaining 0.24 µg m⁻³, the 8 points on the map, is a *closure* error. A closure is the rule that stands in for what a model does not resolve. Ours was “use the mean rate.” Large models need such rules too. Many represent the mixing by unresolved eddies as a diffusion [[2]](#sp "Seinfeld & Pandis (2016) · §25.3, p. 1020, Eqs. 25.27–25.28 · Turbulent transport approximated by an eddy diffusivity, called the simplest solution to the closure problem."), and refining the time step does not test that choice either.

<a id="theory-9.3.3-p17"></a>
Now look at the left edge. One big step of remove, then move gives 2.01, close to the 2.04 of the lanes. That is an accident. The coarse step was wrong by about as much as the missing lanes, and refining it takes the agreement away. If we had tuned the step to match the monitor, we would have hidden one error behind another. Estimate the step and grid errors before attributing a discrepancy to the rain field.

<a id="theory-9.3.3-p18"></a>
Which measurement could tell? Not the first and last readings at the monitor. If the removal rate is unknown, multiplying it everywhere by 0.7554 (about 24% weaker) also gives 2.04 at two hours, from the same 2.31 at the start. The histories in between do differ. After one hour the lanes give 2.21 µg m⁻³ and the weaker rate 2.27, but using that gap requires knowing the incoming smoke and the rain pattern. A stronger test samples across the lanes, fast enough to catch each one. With equal starts and no exchange, a single rate predicts the same reading in both, while the lanes predict 3.00 and 1.08. Unequal readings alone are not proof, since the lanes might have started with different smoke. So pair each downstream sample with one of the same air upstream, and compare the share left in each lane.

### Apply this to another case

<a id="theory-9.3.3-p19"></a>
Speed the wind up to 50 km h⁻¹ and return to one removal rate, the exact motion and the RMS error over all 128 places, still after two hours. Before you run the [first block](#theory-9.3.2-p12) with `wind = 50.0`, predict what happens to the splitting error with four steps. The air now crosses more rain per step, so it is tempting to expect a larger error.

<a id="theory-9.3.3-p20"></a>
The error vanishes, apart from rounding, for both orders. In two hours the air crosses 100 km, one full repeat of the pattern. The rate at the finish equals the rate at the start, so the two orders agree. That alone does not make them right. In the original wind, a monitor at 35 km also has equal rates at both ends of its path. The last row of the original output at `wind = 10.0` shows the two orders agreeing there, yet both miss the exact reading at that monitor by 0.002 µg m⁻³. What makes the fast wind special is the full repeat. Its four evenly spaced stops find the heavy and the light rain in equal measure, so even the crude sum gives the exact exposure of 0.4. A model tested only in this wind would look perfect with either order. Include `1` as the first entry in `(4, 8, 16, 32, 64, 128)` at the faster wind speed. The single step fails badly, with an RMS error of 0.20 µg m⁻³ for both orders. One step spans the whole pattern, far too long for a small-step estimate. A test can only find an error that its case brings out. When you finish, set `wind = 10.0`, restore the list of steps and rerun the first block, because the grid program uses the same `wind`.

### What changes between the three?

> What changes between a box, trajectory and gridded transport model? The boundary, and with it what is averaged away. A box forgets where the smoke is. A trajectory remembers its path and ignores its neighbors. A grid keeps every place, down to the width of a cell. Refining steps and cells together, along a stable path such as a Courant number held at 0.4 here, brings a model toward the exact answer of its own budget. Whether that budget describes the air is a separate question, and only measurements can answer it.

<a id="theory-9.3.3-p21"></a>
Our air moved in one direction at one speed, and its smoke only faded. Real transport adds shear, mixing, deposition and chemistry, and each brings its own steps and its own closure. The order of work stays the same. Choose the budget, check the numerical error, then test the budget against measurements.

<a id="theory-9.3.3-p22"></a>
Which measurements can test a budget? One record is seldom enough, because different losses can leave the same first and last readings, as a weaker rain and two lanes did here. [Section 9.6](chamber-budgets.md#theory-9.6-p1) takes that test into a chamber, with a tracer and with measurements kept apart from the fit. [Section 9.4](receptor-models.md#theory-9.4-p1) asks the reverse question, what a monitor’s record can say about where its smoke came from.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="ketcheson"></a>
[1] David I. Ketcheson, Randall J. LeVeque and Mauricio J. del Razo (2020). *Riemann Problems and Jupyter Solutions*. SIAM. [doi:10.1137/1.9781611976212](https://doi.org/10.1137/1.9781611976212). Read in the authors’ [notebooks](https://github.com/clawpack/riemann_book/tree/FA16), branch FA16. “Advection”, sections “Conservation of mass” and “Advection”, and “Approximate_solvers”, section “Finite volume methods”. Return to [flow through a boundary](#theory-9.3.1-p3) or [shared faces](#theory-9.3.2-p1).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §25.1.2, pp. 1013–1014, §25.2, pp. 1015–1017, Eqs. 25.1–25.17, §25.3, p. 1020, Eqs. 25.26–25.28, §25.6.1.3, pp. 1035–1036, Eqs. 25.100–25.101, and §25.6.4, pp. 1043 and 1045, Eqs. 25.128 and 25.131. Return to [the budget at a point](#theory-9.3.1-p3), [the fixed box](#theory-9.3.1-p6), [the moving parcel](#theory-9.3.1-p9), [the Courant limit and smearing](#theory-9.3.2-p3), [operator splitting](#theory-9.3.2-p7), [the symmetric order](#theory-9.3.2-p8), [the choice of step](#theory-9.3.2-p13) or [closure](#theory-9.3.3-p16).

<a id="topping"></a>
[3] David Topping and Michael Bane, eds. (2022). *Introduction to Aerosol Modelling*. Wiley. [ISBN 9781119625650](https://books.google.com/books?vid=ISBN9781119625650). Chapter 7, by Harri Kokkola, p. 259. Return to [the closed box](#theory-9.3.1-p8).

<a id="langtangen"></a>
[4] Hans Petter Langtangen and Svein Linge (2017). *Finite Difference Computing with PDEs*. Springer. [doi:10.1007/978-3-319-55456-3](https://doi.org/10.1007/978-3-319-55456-3). §2.2.3, pp. 100–101, and §§5.6.1–5.6.2, pp. 387–388. Their remark that splitting is exact for linear equations fits their constant-coefficient example. It does not hold when the rate varies along the path, as here. Return to [the symmetric order](#theory-9.3.2-p8), [first and second order](#theory-9.3.2-p11) or [manufactured solutions](#theory-9.3.3-p5).
