---
theorySection: true
theorySymbols:
  Q: local-clean-airflow@theory-9.6.1-p2
  V: local-chamber-volume@theory-9.6.1-p2
  λ: local-dilution-rate@theory-9.6.1-p2
  N: number-concentration@theory-9.6.1-p3
  i: local-size-class@theory-9.6.1-p3
  β: local-wall-loss-rate@theory-9.6.1-p3
  k: local-total-loss-rate@theory-9.6.1-p3
  t: local-time-since-start@theory-9.6.1-p3
  p: local-fast-survival@theory-9.6.2-p5
  q: local-slow-survival@theory-9.6.2-p5
  m: local-total-share-left@theory-9.6.2-p5
  G: local-airborne-vapor@theory-9.6.2-p10
  W: local-wall-vapor@theory-9.6.2-p10
  K: local-collision-rate-constant@theory-9.6.2-p15
  f: local-flow-factor@theory-9.6.3-p9
  s: local-wall-uptake-rate@theory-9.6.2-p10
  y: local-measured-loss-rate@theory-9.6.3-p17
  r: local-run-index@theory-9.6.3-p17
  a: local-shared-run-error@theory-9.6.3-p17
  ε: local-class-error@theory-9.6.3-p17
  δ: local-rate-contrast@theory-9.6.3-p18
  σ: local-standard-deviation@theory-9.6.3-p18
  n: local-number-of-runs@theory-9.6.3-p18
  Φ: local-normal-distribution@theory-9.6.3-p18
description: Fit two opposite accounts of wall loss to the same chamber record, then design the run that tells them apart and learn what that run still cannot test.
---

# 9.6 Chamber budgets and independent model tests

<a id="theory-9.6"></a>
<a id="theory-9.6-fig1"></a>
![Clean air flows through two chambers that hold small and large particles and a tracer gas. In the upper chamber mostly small particles stick to the walls. In the lower chamber mostly large ones do. The same number stays airborne in both. The tracer touches no wall and leaves only with the air, equally in both chambers.](../../images/chamber-budgets/toc.svg)

<a id="theory-9.6-p1"></a>
[Section 9.3](transport-models.md#theory-9.3.3-p22) showed how two losses could give the same first and last readings yet disagree in between. Could two different accounts of the losses explain the same concentration history? Fill a stirred chamber with 500 small and 500 large particles per cm³ and flush it with clean air. After two hours a counter that ignores size reads 425 per cm³. In account A the walls take small particles faster. In account B they take large ones faster, with the same two rates swapped. Both give 425 and agree at every other moment. Now start with 800 small and 200 large, and keep the airflow and the walls as they were. A predicts **351** per cm³ and B predicts **499**. The new mixture changes how many particles meet each rate. It cannot show how much of the loss is due to the walls and how much to the clean air. For that we need separate evidence on the air loss. Here it comes from an inert tracer, a gas that leaves only with the air, checked against the metered flow. A run at a different flow can also help. All the numbers here are synthetic, so they show what an experiment could distinguish and not how a real chamber behaves.

## Knowledge graph

<a id="theory-9.6-fig2"></a>
![A map of why a tracer cannot say which particle size is lost faster, and which measurement could. An inert tracer fixes the air loss at 0.20 per hour. Taking that from two particle loss rates leaves wall losses of 0.40 and 0.10 per hour. A crossed-out link shows that the tracer does not say which size has which rate. Two assignments fit. In A, small particles are lost fast and large ones slowly. In B, the sizes are swapped. Both feed two comparisons of what is left after 2 hours. From an equal start of 500 small and 500 large per cubic centimeter, both predict 425 per cubic centimeter at two hours. A predicts about 151 small and 274 large per cubic centimeter. B reverses those amounts. Their totals agree at every time. From a changed start of 800 small and 200 large per cubic centimeter, A predicts 351 and B predicts 499 per cubic centimeter at two hours. The counter measures only totals. The case is constructed.](../../images/chamber-budgets/graph.svg)

<a id="theory-9.6-p2"></a>
Start at the upper left. Total counts at 0, 1 and 2 h give two particle loss rates, 0.60 and 0.30 per hour, as §9.6.2 will show. The tracer leaves only with the air, at 0.20 per hour, and each particle size loses that much too. If nothing else removes particles or moves them between classes, subtracting it leaves wall losses of 0.40 and 0.10 per hour. The arrow carries this pair to the panel on the right. The crossed link shows what the tracer cannot supply, which size has which rate. Two assignments stay open, A with small particles lost faster and B with large ones lost faster.

<a id="theory-9.6-p3"></a>
Now compare the bars. From an equal start, most survivors in A are large and most in B are small, yet the totals match at every time. One way to tell A from B is to change the starting mixture, as at lower right. The other is to count the sizes separately, which this total-only counter cannot do. Before either test, we need to know what the tracer has settled.

<a id="theory-9.6.1"></a>
## 9.6.1 Mixing volume and tracer dilution

<a id="theory-9.6.1-p1"></a>
Treat the chamber as the open, stirred box of [§9.3.1](transport-models.md#theory-9.3.1-p6). We assume that its air is *well mixed*, so one concentration describes the whole volume and the outflow carries that same concentration. That assumption can fail just after an injection or a change in flow, when a reading at one point does not yet represent the whole volume.

<a id="theory-9.6.1-p2"></a>
Clean air enters at $Q=2$ m³ h⁻¹, chamber air leaves at the same rate, and the volume stays at $V=10$ m³. The *dilution rate* is $\lambda=Q/V=0.20$ h⁻¹, the exhaust coefficient of [§1.2](../thermodynamics/residence-times.md#theory-1.2.1-eq1). We can find it in two ways, by dividing the metered flow by the volume or by adding an inert gas and timing its decay [[1]](#alfarra "Alfarra et al. (2023) · Chapter 2, §2.2, p. 79 · Dilution from replenishment flow over volume, or from the decay of an inert tracer. The two can be combined.").

<a id="theory-9.6.1-p3"></a>
Particles leave with the outflow and also stick to the walls. Let $N_i$ be the number of airborne particles per cm³ of air in size class $i$, either S for small or L for large. Each class is narrow enough to have one wall-loss rate $\beta_i$, in h⁻¹. What would it take to distinguish the two classes with a counter? Compare the [two-channel example](../properties/equivalent-diameters.md#theory-3.4.4). With no source, growth or collisions, only the loss term of the [general dynamic equation](../dynamics/general-dynamic-equation.md#theory-5.3.2-eq1) remains. Its $\lambda$ covers all losses. Here we write $k_i$ for total loss and reserve $\lambda$ for dilution. Time $t$ runs in hours from the start. For SI inputs, multiply cm⁻³ by 10⁶ to get m⁻³ and divide h⁻¹ by 3600 to get s⁻¹.

<a id="theory-9.6.1-eq1"></a>
[Equation 9.6.1.1](#theory-9.6.1-eq1) · One size class in a flushed chamber

$$
\begin{aligned}
\frac{dN_i}{dt}&=-(\lambda+\beta_i)N_i=-k_iN_i,\\
N_i(t)&=N_i(0)\,e^{-k_it} .
\end{aligned}
$$

<a id="theory-9.6.1-p4"></a>
The decay depends only on the *sum* $k_i=\lambda+\beta_i$. Set the flow meter aside and suppose we have fitted two rates, 0.60 and 0.30 h⁻¹. Dilution of 0.20 h⁻¹ with wall rates of 0.40 and 0.10 gives them. So does dilution of 0.10 with wall rates of 0.50 and 0.20. At this flow the two splits agree for every starting mixture and at every time. More samples of the same decay would sharpen the sums but say nothing about the split, which needs a separate measurement.

### What does the tracer add?

<a id="theory-9.6.1-p5"></a>
An inert tracer that stays in the air decays at $\lambda$ alone. After two hours 67% should remain if $\lambda$ is 0.20 h⁻¹ and 82% if it is 0.10. In our *training run*, the one we use for fitting, the tracer gives 0.20 h⁻¹, which removes the second split and leaves wall rates of 0.40 and 0.10 h⁻¹.

<a id="theory-9.6.1-p6"></a>
That step trusts the tracer to stay off the walls. Suppose we had used another gas, one that the walls absorb at 0.05 h⁻¹. It would decay at 0.25 h⁻¹, and subtracting 0.25 would give wall rates of 0.35 and 0.05, both too small. The particle fit would be just as good. The metered flow can expose the error, because $Q/V$ is still 0.20 h⁻¹. Our own tracer and the flow agree, so we keep 0.20. Had they differed, the gap alone would not say why. A mixed volume of 8 m³ in place of 10, or an unmetered 0.5 m³ h⁻¹ of clean air passing through, would also give 0.25 h⁻¹. In those two cases the tracer would be right about dilution and our value of $Q/V$ would be wrong.

<a id="theory-9.6.1-p7"></a>
Two measurements now agree on the air loss. What remains is wall loss, which differs between the sizes.

<a id="theory-9.6.2"></a>
## 9.6.2 Particle deposition and vapor exchange with walls

<a id="theory-9.6.2-p1"></a>
Within one narrow size class we treat wall deposition as a first-order loss, as Alfarra and colleagues do. The rate varies strongly with size and also depends on the chamber’s shape, its mixing and any electric charge on its walls [[1]](#alfarra "Alfarra et al. (2023) · Chapter 2, §2.5, pp. 93–96, Eqs. 2.5.1–2.5.2 and Fig. 2.9 · First-order particle wall loss by size class, and its dependence on size, mixing and wall charge."). We therefore cannot assume which of our two sizes is lost faster, and our counter reports only their total.

<a id="theory-9.6.2-eq1"></a>
[Equation 9.6.2.1](#theory-9.6.2-eq1) · What the counter sees

$$
\begin{aligned}
N_\text{tot}(t)&=N_\text{S}(0)\,e^{-k_\text{S}t}\\
&\quad+N_\text{L}(0)\,e^{-k_\text{L}t} .
\end{aligned}
$$

<a id="theory-9.6.2-p2"></a>
The training run starts from 500 of each size and gives totals of 1000, 644.8 and 425.0 per cm³ at 0, 1 and 2 h. For each size, divide the count at one hour by its own starting count to get its survival fraction. With equal starts, the one-hour share of the total is the midpoint of the two classes’ one-hour survivals. Subtract its square from the two-hour share and the square root of what remains is half the distance between them. The unrounded totals therefore give the two rates as a pair, 0.60 and 0.30 h⁻¹. They do not say which belongs to which size. Swap $k_\text{S}$ and $k_\text{L}$ in [Equation 9.6.2.1](#theory-9.6.2-eq1) and, with equal starts, the sum is unchanged.

| Assignment | Wall rate, small, h⁻¹ | Wall rate, large, h⁻¹ | Total at 2 h, cm⁻³ |
| --- | ---: | ---: | ---: |
| A, small lost faster | 0.40 | 0.10 | 425 |
| B, large lost faster | 0.10 | 0.40 | 425 |

<a id="theory-9.6.2-p17"></a>
Here the equal start is given. A real run needs its own evidence for it. If we count 500 small particles and then take ten minutes to add and mix the large ones, 452 small ones remain under A and 476 under B, so correcting the total for the delay needs the answer we are looking for. Check the sizes with a separate instrument at time zero, or fill so fast that either correction is negligible.

<a id="theory-9.6.2-p3"></a>
The fitted pair of rates is sensitive to small errors. Raise only the one-hour reading by 2%, from 644.8 to 657.7 per cm³, and no two rates fit all three totals with equal starts. A pair can also exist and be physically impossible. Totals of 1000, 690 and 500 imply that 84% of the slow class survives the first hour. Yet the clean air alone leaves only $e^{-\lambda\times1\,\text{h}}$, or 82%, so the wall rate would be negative. Each one-hour survival must be above zero and no higher than that limit. If either fails, check the readings and the assumptions before predicting anything. More precise readings can sharpen the pair, but no amount of total counting from this start can label it.

<details class="theory-proof">
<summary>Show full derivation · Two rates from three totals (Equations 9.6.2.2–9.6.2.3)</summary>

<a id="theory-9.6.2-p5"></a>
Let $p$ and $q$ be the shares of the fast and slow class that survive one hour. After two hours $p^2$ and $q^2$ survive. Write $m_1$ and $m_2$ for the share of the *total* left at 1 and 2 h. Half the particles start in each class.

<a id="theory-9.6.2-eq2" tabindex="-1"></a>
[Equation 9.6.2.2](#theory-9.6.2-eq2) · Shares of the total

$$
\begin{aligned}
m_1&=\tfrac12(p+q),\\
m_2&=\tfrac12(p^2+q^2),\\
m_2-m_1^2&=\tfrac14(q-p)^2 .
\end{aligned}
$$

<a id="theory-9.6.2-p6"></a>
The last line gives the distance between the shares and the first gives their midpoint.

<a id="theory-9.6.2-eq3" tabindex="-1"></a>
[Equation 9.6.2.3](#theory-9.6.2-eq3) · The pair of survivals

$$
\begin{aligned}
p&=m_1-\sqrt{m_2-m_1^2},\\
q&=m_1+\sqrt{m_2-m_1^2} .
\end{aligned}
$$

<a id="theory-9.6.2-p7"></a>
With $m_1=0.644815$ and $m_2=0.425003$ the root is 0.0960, so $p=0.5488$ and $q=0.7408$. The rates are $-\ln p=0.60$ and $-\ln q=0.30$ h⁻¹. Use unrounded totals, because the root comes from a small difference, 0.0092. Equal rates make the root zero. A negative difference, as with the raised one-hour reading, means that no real pair exists. The formula also needs the known half-and-half start. If 60% of the particles were in the fast class, rates of 0.568 and 0.271 h⁻¹ would give the same three totals.

</details>

### Can the walls give vapor back?

<a id="theory-9.6.2-p9"></a>
Our tracer agreed with the flow, so we keep treating it as inert. A different vapor might stick to the walls. It can be lost there for good, or it can return to the air, unlike the particles in our model. In a sealed chamber with no other sinks or sources, uptake and return can balance [[1]](#alfarra "Alfarra et al. (2023) · Chapter 2, §2.4, pp. 89–92, Eqs. 2.4.1–2.4.3 · Irreversible and reversible vapor exchange with chamber walls."). The wall then acts as the sofa did in [§1.2](../thermodynamics/residence-times.md#theory-1.2.2-eq1).

<a id="theory-9.6.2-p10"></a>
Let $G$ be the vapor in the air and $W$ the vapor on the walls, both as shares of the starting amount. Each transfer is proportional to the amount in the place it leaves, with rate constant $s$ for uptake by the wall and $s_\text{re}$ for return to the air, both in h⁻¹. We add the loss of airborne vapor through the outlet to the exchange model.

<a id="theory-9.6.2-eq4"></a>
[Equation 9.6.2.4](#theory-9.6.2-eq4) · Vapor in the air and on the walls

$$
\begin{aligned}
dG/dt&=-(\lambda+s)G+s_\text{re}W,\\
dW/dt&=sG-s_\text{re}W .
\end{aligned}
$$

<a id="theory-9.6.2-p11"></a>
Add the lines and the exchange cancels, so only the outflow empties the chamber. Keep the dilution at 0.20 h⁻¹ and take illustrative rates of 0.50 h⁻¹ for uptake and 0.25 h⁻¹ for return, with clean walls at the start. After two hours 34% of the vapor is in the air, 43% is on the walls and 23% has left. Read as a single loss rate, the airborne decay gives 0.63 h⁻¹ over the first hour but 0.24 h⁻¹ over eight. To check for return, replace the chamber air with clean air after the walls have taken up vapor, then watch whether vapor reappears. This budget needs its own measurements, because a particle wall rate says nothing about return.

### What else can change the count?

<a id="theory-9.6.2-p12"></a>
We have assumed that particles leave at constant rates and never change size. Three processes would break that assumption.

| Process | What it does here | How to look for it |
| --- | --- | --- |
| Charge | Can change a wall rate between runs | Repeat with neutralized particles and discharged walls |
| [Coagulation](../dynamics/coagulation-statistics.md) | Two particles become one, faster in a crowd | Repeat with more particles at the same mixture |
| Vapor uptake by particles | Moves particles between size classes | Follow particle size and volume with the vapor budget |

<a id="theory-9.6.2-p13"></a>
We model a change in charge only by varying a wall rate [[1]](#alfarra "Alfarra et al. (2023) · §2.5, p. 95 · Charge on the walls can affect deposition."). Coagulation gives itself away through its dependence on number. First-order loss removes the same *share* from any starting number, while collisions remove a larger share from a crowd. Vapor uptake alone makes particles larger without changing how many there are [[2]](#sp "Seinfeld & Pandis (2016) · §13.2, p. 543, Eq. 13.28 · Pure growth without sources or sinks preserves the total number."). It can still move them out of one class and into the other, which looks like loss from the first.

<a id="theory-9.6.2-p15"></a>
How far could collisions bend the fit? Repeat the training run with A as the truth and equal starts. Give every pair of particles the same illustrative collision rate constant, $K=10^{-9}$ cm³ s⁻¹ or $3.6\times10^{-6}$ cm³ h⁻¹, and count every collision product as large. Collisions then add these terms to $dN_\text{S}/dt$ and $dN_\text{L}/dt$.

<a id="theory-9.6.2-eq5"></a>
[Equation 9.6.2.5](#theory-9.6.2-eq5) · What collisions add to each class

$$
\begin{aligned}
\text{small}\quad&-KN_\text{S}(N_\text{S}+N_\text{L}),\\
\text{large}\quad&+\tfrac12K\left(N_\text{S}^2-N_\text{L}^2\right) .
\end{aligned}
$$

<a id="theory-9.6.2-p16"></a>
Two small particles make one large. Two large ones also make one, so that class loses one. A small particle that meets a large one vanishes and leaves the large count unchanged. The sum is $-\tfrac12KN_\text{tot}^2$, the loss in [§5.2.1](../dynamics/coagulation-statistics.md#theory-5.2.1-eq1). Now fit the totals at 0, 1 and 2 h as before, ignoring collisions. From 1000 particles per cm³ the fit returns 0.604 and 0.299 h⁻¹, close to the true rates. From 100,000 it returns 0.93 and 0.30. With B as the truth, the crowded run would give 0.88 and 0.36 instead, because the products join a class that the walls now clear faster.

<a id="theory-9.6.2-p14"></a>
Set wall return and these three complications aside again. The training run leaves A and B as two complete accounts of the same record. Which new run would make them disagree?

<a id="theory-9.6.3"></a>
## 9.6.3 Independent observations, shared calibration and statistical power

<a id="theory-9.6.3-p1"></a>
A repeat of the training run cannot help, because both assignments predict it equally well. The *reserved run*, kept out of the fit, must change something that makes them disagree. Change only the starting mixture. Keep the flow, the stirring and the walls as they were, so that each size keeps its loss rate. Subtract the total under A from the total under B, writing $k_\text{fast}=0.60$ and $k_\text{slow}=0.30$ h⁻¹.

<a id="theory-9.6.3-eq1"></a>
[Equation 9.6.3.1](#theory-9.6.3-eq1) · How far apart the two predictions are

$$
\begin{aligned}
&N_\text{tot}^\text{B}-N_\text{tot}^\text{A}\\
&\quad=\left[N_\text{S}(0)-N_\text{L}(0)\right]\\
&\qquad\times\left(e^{-k_\text{slow}t}-e^{-k_\text{fast}t}\right) .
\end{aligned}
$$

<a id="theory-9.6.3-p2"></a>
The first bracket is zero for equal starts, which is why they cannot separate A from B. The second shows why timing matters. At the start nothing has been lost, and after many hours almost nothing is left. With 800 small and 200 large the gap peaks at 150 per cm³ after 2.31 h. At 2 h, the last sampling time in the training run, we already have 99% of that gap. The widest gap need not give the clearest test if the measurement error also changes with time.

<a id="theory-9.6.3-p3"></a>
Write down both predictions, the starting numbers, the sampling time and the rule for judging them *before* opening the result. Our rule accepts an account if the reading lies within 12 per cm³ of its prediction, 12 included. Apply it before rounding the predictions. The tolerance must cover the total discrepancy, whether it comes from the counter, the starting numbers or the fitted rates. We chose 12 only to illustrate the rule. It is not an error estimate for a real counter, and it says nothing about how often the rule errs.

<a id="theory-9.6.3-p33"></a>
The rule can accept A, B, both or neither. Here the predictions are about 149 per cm³ apart, so no reading can satisfy both. The rule also trusts the starting mixture, which needs the same independent check as before. If the 800 were really the large particles, A would give 499 and we would wrongly accept B.

<a id="theory-9.6.3-p28"></a>
The code recovers the rates from the midpoint and half-gap of the surviving shares, derived in the expandable proof in §9.6.2 ([Equation 9.6.2.3](#theory-9.6.2-eq3)). It then predicts both totals and applies the rule. The three samples must be equally spaced, with the first at the equal start. Equal rates and zero wall loss are allowed. For numerical stability this example stops at survival fractions of a billionth or less. Unusable readings, or a pair outside the limits of §9.6.2, stop the fit. The prediction functions are fixed at 2 h and 1000 particles per cm³, so change both there for another design. Compare the totals with the top two panels of Figure 9.6.3.1.

```python
import numpy as np


def fit_rates(times, totals, dilution_rate):
    """Return fast and slow loss rates (per h) for equal class starts."""
    times, totals = np.asarray(times, float), np.asarray(totals, float)
    if times.shape != (3,) or totals.shape != (3,):
        raise ValueError("Give three times and three totals")
    if not np.isfinite([*times, *totals, dilution_rate]).all():
        raise ValueError("Times, totals and dilution must be finite")
    step, next_step = np.diff(times)
    if step <= 0 or not np.isclose(step, next_step, rtol=1e-12, atol=0):
        raise ValueError("Sample at equal, increasing times")
    if totals.min() <= 0 or dilution_rate < 0:
        raise ValueError("Need positive totals and no negative dilution")

    # Equal starts give the midpoint and half-gap of the two survivals.
    share_1, share_2 = totals[1:] / totals[0]
    variance = share_2 - share_1**2
    if abs(variance) <= 1e-12 * share_2:
        variance = 0.0  # equal rates, apart from floating-point roundoff
    if variance < 0:
        raise ValueError("No real pair: check totals and equal starts")
    half_gap = np.sqrt(variance)
    survival = share_1 + np.array([-half_gap, half_gap])

    # Dilution alone sets the highest survival. Allow only for roundoff.
    highest = np.exp(-dilution_rate * step)
    if survival[0] <= 1e-9:
        raise ValueError("Survival too small to resolve in this example")
    if survival[1] > highest * (1 + 1e-9):
        raise ValueError("Impossible survival: check totals and dilution")
    return np.maximum(-np.log(survival) / step, dilution_rate)


# Training totals at 0, 1 and 2 h (cm^-3), from equal class starts.
training_time = np.array([0.0, 1.0, 2.0])
training_total = 500 * np.exp(-0.60 * training_time)
training_total += 500 * np.exp(-0.30 * training_time)
dilution_rate = 2.0 / 10.0  # clean flow (m^3/h) / chamber volume (m^3)
fast_rate, slow_rate = fit_rates(training_time, training_total, dilution_rate)
print(f"total rates: {fast_rate:.2f}, {slow_rate:.2f} per h")
print(
    f"wall rates: {fast_rate - dilution_rate:.2f}, "
    f"{slow_rate - dilution_rate:.2f} per h"
)


def predict_total(small_rate, large_rate, small_start=800):
    """Return the 2 h total (cm^-3) from 1000 particles per cm^3."""
    small_number = small_start * np.exp(-small_rate * 2)
    large_number = (1000 - small_start) * np.exp(-large_rate * 2)
    return small_number + large_number


def accepted(reading, small_start=800, tolerance=12):
    """Name each account within the tolerance (cm^-3) of the reading."""
    prediction = {
        "A": predict_total(fast_rate, slow_rate, small_start),
        "B": predict_total(slow_rate, fast_rate, small_start),
    }
    names = [
        name
        for name, total in prediction.items()
        if abs(reading - total) <= tolerance
    ]
    return " and ".join(names) or "neither"


# Write the predictions and the rule down before opening the result.
small_faster = predict_total(fast_rate, slow_rate)
large_faster = predict_total(slow_rate, fast_rate)
print(f"predicted at 2 h: {small_faster:.1f} or {large_faster:.1f} per cm^3")
```

```text
total rates: 0.60, 0.30 per h
wall rates: 0.40, 0.10 per h
predicted at 2 h: 350.7 or 499.3 per cm^3
```

<a id="theory-9.6.3-fig1"></a>
![Three panels against time from 0 to 6 hours. Training with 500 small and 500 large particles per cubic centimeter gives one falling total under either assignment of wall loss, 425 at 2 hours. For a reserved start of 800 small and 200 large, the total falls to 351 at 2 hours if small particles are lost faster and to 499 if large ones are. The difference between the predictions is zero at the start, 149 at 2 hours, greatest at 150 at 2.31 hours, and 83 by 6 hours.](../../images/chamber-budgets/predictions.svg)

**Figure 9.6.3.1.** One training curve, two predictions. In the top panel the curves for A and B lie on top of each other. In the middle panel the loss rates are the same and only the starting mixture has changed. A is solid and B is dashed. The bottom panel shows the gap from [Equation 9.6.3.1](#theory-9.6.3-eq1). The dotted line marks the chosen time, 2 h. All curves are calculated. At 2 h the gap is 148.57 per cm³ before the predictions are rounded separately.

<details class="theory-proof">
<summary>Show full derivation · The time of the widest gap (Equation 9.6.3.2)</summary>

<a id="theory-9.6.3-p4"></a>
Only the second bracket of [Equation 9.6.3.1](#theory-9.6.3-eq1) depends on time. Set its derivative to zero.

<a id="theory-9.6.3-eq2" tabindex="-1"></a>
[Equation 9.6.3.2](#theory-9.6.3-eq2) · When to sample for the largest gap

$$
\begin{aligned}
k_\text{fast}\,e^{-k_\text{fast}t}&=k_\text{slow}\,e^{-k_\text{slow}t},\\
t&=\frac{\ln(k_\text{fast}/k_\text{slow})}{k_\text{fast}-k_\text{slow}}\\
&=\frac{\ln 2}{0.30}=2.31\ \text{h} .
\end{aligned}
$$

<a id="theory-9.6.3-p5"></a>
The slow class then has half its particles left and the fast class a quarter. The gap is $(800-200)(0.50-0.25)=150$ per cm³.

</details>

### Which size is lost faster?

<a id="theory-9.6.3-p6"></a>
Now open the reserved result. It is 350.7 per cm³, because we made the synthetic run with assignment A. The rule accepts A and rejects B. We knew the answer, so this is a rehearsal and not a blind test. The endpoint took no part in the fit, so it can choose between A and B, but it cannot then also count as confirmation. For that, keep A and the rule fixed and predict one more run. From 200 small and 800 large, A predicts 499 per cm³ and B predicts 351.

<a id="theory-9.6.3-p29"></a>
Would a tolerance of 12 survive a real counter? Change only the one-hour training total by 0.5% and repeat the fit, the predictions and the decision on the same reading, 350.7.

| One-hour total | Fitted rates, h⁻¹ | A predicts, cm⁻³ | B predicts, cm⁻³ | Rule accepts |
| --- | ---: | ---: | ---: | --- |
| 0.5% low | 0.642, 0.278 | 336.0 | 514.0 | neither |
| exact | 0.600, 0.300 | 350.7 | 499.3 | A |
| 0.5% high | 0.550, 0.330 | 369.7 | 480.3 | neither |

<a id="theory-9.6.3-p30"></a>
A is true, yet the rule rejects it in both perturbed cases. How could we set a tolerance before a run? Suppose the three rows cover the only possible training errors. Either prediction moves by less than 20 per cm³. If the reserved reading can also err by up to 5 per cm³, the two errors could work in opposite directions. Allow 25 per cm³ for their combined effect. Even the closest predictions in the table are more than 50 apart, so their bands stay separate. These bounds are illustrative. In a real experiment check the plausible errors in all starting amounts and readings together, including any shared calibration, before choosing a rule.

<a id="theory-9.6.3-p7"></a>
Even a sound choice of A leaves one question open. The other split from §9.6.1, with dilution of 0.10 and wall rates of 0.50 and 0.20 h⁻¹, also predicts 350.7 per cm³. It has the same sums, and a new mixture leaves the sums alone. **Changing the mixture tests which size has which rate. It cannot test how each rate divides between air and wall.**

### Which run separates air loss from wall loss?

<a id="theory-9.6.3-p8"></a>
Double the flow while keeping the mixed volume and wall rates fixed. Only dilution doubles. The small-particle loss rate in A rises from 0.60 to 0.80 h⁻¹ if dilution began at 0.20 h⁻¹, but only to 0.70 h⁻¹ if it began at 0.10 h⁻¹. Both splits fit the original particle data. Now they disagree.

<a id="theory-9.6.3-p27"></a>
In our chamber the metered flow and known volume had already checked the tracer. Now consider a second chamber, where we know only that one flow is twice the other and cannot compute $Q/V$. Its particles are again lost at 0.60 and 0.30 h⁻¹, but its tracer decays at 0.25 h⁻¹. Suppose the true dilution is 0.20 h⁻¹ and the walls take up this tracer at 0.05 h⁻¹. An analyst who assumes an inert tracer infers a dilution of 0.25 h⁻¹ and wall rates of 0.35 and 0.05 h⁻¹.

<a id="theory-9.6.3-p9"></a>
Let $f$ be the factor by which the flow rises and $s$ the rate of tracer uptake, now with no return ($s_\text{re}=0$) in the vapor balance of §9.6.2. A tracer that returns from the walls does not follow this law. If the wall coefficients and the uptake do not change, each account predicts the following rates for the second chamber.

<a id="theory-9.6.3-eq3"></a>
[Equation 9.6.3.3](#theory-9.6.3-eq3) · Loss rates at a changed flow

$$
\begin{aligned}
k_\text{tracer}(f)&=f\lambda+s,\\
k_i(f)&=f\lambda+\beta_i .
\end{aligned}
$$

| Loss rate, h⁻¹ | Training flow, both accounts | Doubled flow, tracer sticks | Doubled flow, tracer assumed inert |
| --- | ---: | ---: | ---: |
| Tracer | 0.25 | 0.45 | 0.50 |
| Small particles | 0.60 | 0.80 | 0.85 |
| Large particles | 0.30 | 0.50 | 0.55 |

<a id="theory-9.6.3-p10"></a>
The accounts agree on all three training rates and then disagree on all three at the doubled flow. Doubling 0.25 h⁻¹ when only 0.20 came from the air makes every predicted rate 0.05 h⁻¹ too high, and after two hours every predicted concentration is 9.5% too low. The test depends on the walls behaving the same at both flows. If the faster flow also raised the tracer uptake and both wall rates by 0.05 h⁻¹, all three readings would match the wrong account.

<a id="theory-9.6.3-p11"></a>
The order of work decides whether the test works. Predict all three rates from the training run and the flow ratio before looking at any new reading, the tracer included. Suppose the analyst instead takes the new tracer rate, 0.45 h⁻¹, as the new dilution. Added to the inferred wall rates of 0.35 and 0.05, it gives 0.80 and 0.50 h⁻¹, exactly what the particles do. The predictions look perfect and the wall rates are still wrong.

<details class="theory-proof">
<summary>Show full derivation · Why the new tracer reading hides the error (Equation 9.6.3.4)</summary>

<a id="theory-9.6.3-p12"></a>
In the training run $f=1$. The analyst takes the whole tracer rate for dilution, $\lambda+s$, and so infers wall rates of $k_i(1)-(\lambda+s)=\beta_i-s$. Compare the two ways of predicting the run at flow factor $f$.

<a id="theory-9.6.3-eq4" tabindex="-1"></a>
[Equation 9.6.3.4](#theory-9.6.3-eq4) · A frozen prediction and one that borrows the new tracer rate

$$
\begin{aligned}
\text{frozen}\quad&f(\lambda+s)+(\beta_i-s)\\
&\quad=k_i(f)+(f-1)s,\\
\text{borrowed}\quad&(f\lambda+s)+(\beta_i-s)\\
&\quad=f\lambda+\beta_i=k_i(f) .
\end{aligned}
$$

<a id="theory-9.6.3-p13"></a>
Here $k_i(f)$ is the true rate at the changed flow. The frozen prediction is off by $(f-1)s$, which is 0.05 h⁻¹ when the flow doubles and zero when it stays the same. The borrowed one cancels $s$ for any flow. For the frozen account the surviving amount is multiplied by $e^{-(f-1)st}$, or $e^{-0.10}=0.905$ after two hours.

</details>

<a id="theory-9.6.3-p14"></a>
Borrowing a tracer measurement is one way to use the test data too soon. Tuning a model on the record we want to predict is another. In one ethene experiment at the EUPHORE chamber, dilution was measured separately with the tracer SF₆. The rates of extra reactions linked to the chamber were tuned using differences between model and data and a sensitivity analysis [[3]](#seakins "Seakins et al. (2023) · Chapter 7, §7.6.3, pp. 266–269 · Dilution measured with SF6, and auxiliary chemistry tuned using model-data differences."). The account does not say whether that run was among those used for tuning, so we cannot count its final agreement as an independent test.

### What do repeated runs share?

<a id="theory-9.6.3-p15"></a>
A run kept out of the fit can still share errors with it. If the same counter reads 10% high throughout both runs, that constant factor cancels when we divide the last reading by the first. A drift within the run does not. Suppose the counter’s response falls to 80% over two hours. A loss rate taken from the first and last counts of one size gains 0.11 h⁻¹, whatever happened in between.

<a id="theory-9.6.3-p31"></a>
Back in the first chamber, our fit to three totals also uses the one-hour reading, so there the path matters. If the response falls exponentially, both fitted rates gain the same 0.11 h⁻¹. If it falls in a straight line, to 90% at one hour, the fit returns 0.65 and 0.45 h⁻¹ and the difference between the rates shrinks from 0.30 to 0.20. Let each drift return in the reserved run. After the exponential one, prediction and reading agree and both are wrong. After the straight one, A misses by 20 per cm³. So agreement can hide an error that repeats. A fresh calibration or an independent second instrument can expose it. For a field test, see what happened when researchers [took a calibration from one site to another](../measurements/sensor-calibration.md#theory-10.35.2-p35).

<a id="theory-9.6.3-p16"></a>
That leaves the second way to tell A from B. Replace the total counter with one that resolves size. In one run, take each size’s loss rate from its first and last counts and subtract. Dilution cancels. A common multiplicative change in gain also cancels. If both channels end at 80% of their initial gain, each inferred rate rises by the same 0.11 h⁻¹ over two hours. An additive background can reverse the result. Suppose A is true and the run starts with 100 small and 900 large per cm³. If the background rises from zero to 35 per cm³ in each channel by 2 h, the rates come out as 0.21 and 0.27 h⁻¹ in place of 0.60 and 0.30. Both still exceed dilution, yet the large particles now seem to be lost faster. Measure the background with particle-free air at both times and subtract it first. Under the assumed loss model, the corrected difference tells us which size the walls take faster and by how much. It says nothing about the split between air and wall, which still needs separate evidence on dilution, from an inert tracer or from the metered flow and mixed volume.

### How many runs are enough?

<a id="theory-9.6.3-p17"></a>
We now ask how many runs can detect a difference between sizes. This calculation does not set the tolerance for the total counter. In run $r$ we measure a loss rate $y_{r,i}$ for each class, the natural logarithm of its starting count over its final count, divided by the duration. This rate misses the true rate by an error $a_r$ shared by both classes within that run and an error $\varepsilon_{r,i}$ of its own. Both are errors added to the *rate*. A common change in gain acts as $a_r$ does, but a common count background does not, because it shifts the two rates by different amounts. We assume that runs are independent, that the two class errors are independent of each other and of the shared error, and that all three errors are Gaussian with zero mean and known standard deviations, 0.20 h⁻¹ for the shared part and 0.15 h⁻¹ for each class.

<a id="theory-9.6.3-p18"></a>
The signal is the contrast $\delta=k_\text{S}-k_\text{L}=0.30$ h⁻¹, assuming A is true. Within a run the shared error drops out, which leaves a standard deviation of $\sigma=0.15\sqrt2=0.212$ h⁻¹. Average over $n$ runs and test for any difference at the 5% level, allowing either sign. The cutoff is 1.96 standard errors on either side of zero. The *power* is the chance that the test finds a contrast of this size. With $\Phi$ for the cumulative standard normal distribution, it is

<a id="theory-9.6.3-eq5"></a>
[Equation 9.6.3.5](#theory-9.6.3-eq5) · Chance of detecting the contrast

$$
\begin{aligned}
\text{power}&=\Phi\!\left(\frac{\delta\sqrt n}{\sigma}-1.96\right)\\
&\quad+\Phi\!\left(-\frac{\delta\sqrt n}{\sigma}-1.96\right) .
\end{aligned}
$$

| Design | Runs | Power |
| --- | ---: | ---: |
| Both sizes in each run | 3 | 0.69 |
| Both sizes in each run | 4 | **0.81** |
| Sizes in separate runs | 4 per size | 0.40 |
| Sizes in separate runs | 11 per size | above 0.80 |

<a id="theory-9.6.3-p19"></a>
For 80% power we need 22 runs if each holds one size, but only four paired runs. Two savings combine. If separate runs had no shared error, eight would do, four per size, but ours do have it. Measuring both sizes in every run removes that error and also halves eight to four. Four is enough only if the assumed standard deviations are right and known in advance. If we must estimate the spread from the same few runs, a paired $t$ test needs seven. Count runs, not readings. Ten scans of one run share its errors.

<a id="theory-9.6.3-p20"></a>
Finding a difference is not the same as showing agreement. A significant contrast does not say that 0.30 h⁻¹ is right to within a useful tolerance, and one that is not significant does not show that the rates are equal. Set the tolerance first and test against that. The [experimental design page](../methods/experimental-design.md#find-the-precision-limit-before-adding-runs) uses different error sizes to show what happens when an error differs between channels and repeats in every run. More runs then stop helping. If the experiment must choose between two process models, [follow the decision rule from calibration to a test on fresh simulated campaigns](../methods/experimental-design.md#calibrate-and-validate-the-decision).

<details class="theory-proof">
<summary>Show full derivation · What pairing cancels, with code (Equation 9.6.3.6)</summary>

<a id="theory-9.6.3-p21"></a>
Subtract the two measured rates within a run, then average over runs. The errors of the two classes are independent, so their variances add.

<a id="theory-9.6.3-eq6" tabindex="-1"></a>
[Equation 9.6.3.6](#theory-9.6.3-eq6) · The contrast and its variance

$$
\begin{aligned}
y_{r,i}&=k_i+a_r+\varepsilon_{r,i},\\
y_{r,\text{S}}-y_{r,\text{L}}&=\delta+\varepsilon_{r,\text{S}}-\varepsilon_{r,\text{L}},\\
\sigma^2&=2\,(0.15)^2,\\
\operatorname{Var}(\text{mean})&=\sigma^2/n .
\end{aligned}
$$

<a id="theory-9.6.3-p22"></a>
The mean divided by its standard deviation $\sigma/\sqrt n$ is normal with unit variance and mean $\delta\sqrt n/\sigma=\sqrt{2n}$. The test rejects when its size exceeds 1.96, which gives the two terms of [Equation 9.6.3.5](#theory-9.6.3-eq5). When the sizes are measured in separate runs, $a_r$ no longer cancels and the variance per pair is $2(0.20^2+0.15^2)$. This block stands alone and uses the unrounded critical value.

```python
from statistics import NormalDist

rate_contrast = 0.30  # small minus large (per h)
shared_error = 0.20  # common to both classes within a run (per h)
class_error = 0.15  # independent in each class (per h)
normal = NormalDist()
critical_value = normal.inv_cdf(0.975)  # two-sided 5% test


def power(run_count, contrast_error):
    """Return the exact two-sided power for a known contrast error."""
    shift = rate_contrast * run_count**0.5 / contrast_error
    return normal.cdf(shift - critical_value) + normal.cdf(
        -shift - critical_value
    )


paired_error = (2 * class_error**2) ** 0.5  # the shared error cancels
separate_error = (2 * (shared_error**2 + class_error**2)) ** 0.5
for run_count in (3, 4):
    print(f"{run_count} paired runs: power {power(run_count, paired_error):.3f}")
print(f"4 runs per class, unpaired: {power(4, separate_error):.3f}")
```

```text
3 paired runs: power 0.688
4 paired runs: power 0.807
4 runs per class, unpaired: 0.396
```

</details>

### Could the time step hide an error?

<a id="theory-9.6.3-p23"></a>
Return to the first chamber, its total counter and the 800/200 test. A calculation can repeat an error in both runs just as a drifting instrument can. [Section 9.3](transport-models.md#theory-9.3.3-p17) showed how one error can hide another. We used exact exponentials. Suppose a model instead removes $k_i\,\Delta t$ of the particles in each step of $\Delta t=1$ h. Fitted to the training run, it returns 0.45 and 0.26 h⁻¹ where the true rates are 0.60 and 0.30. Predict the reserved run with the same step and the two-hour totals are unchanged at 351 and 499 after rounding. The wrong rates and the coarse step cancel. Use the true rates with that step and A gives 226. Shorten the step until the fitted rates stop changing before subtracting dilution to infer wall loss. In §II.4.8, can a shorter time step [change the decision for the same measurements](numerical-error-uncertainty-design.md#theory-9.8)?

### Apply this to another case

<a id="theory-9.6.3-p24"></a>
Restore the exact exponentials and the exact training totals, so the fitted rates are again 0.60 and 0.30 h⁻¹. Keep the tolerance of 12 for practice only. Suppose the reserved result had been 271 per cm³, or 469. Which account does the rule accept? Now suppose we had started from 540 small and 460 large and read 425. Decide before reading on, then run this after the first block.

```python
print("271:", accepted(271))
print("469:", accepted(469))
print("425 from 540 small:", accepted(425, small_start=540))
```

```text
271: neither
469: neither
425 from 540 small: A and B
```

<a id="theory-9.6.3-p25"></a>
The nearer account for 271 is A, but it misses by about 80 per cm³. A faster wall loss for small particles, 0.60 in place of 0.40 h⁻¹, would give this result, and charge is one possible cause. The endpoint alone cannot say. The nearer account for 469 is B, which misses by 30. That miss need not mean that a wall changed. Repeat the fit with the exact one-hour input multiplied by 1.005, as in the last row of the sensitivity table. B now predicts 480.3, within 12 of 469. Check the training errors first. A wall change is possible too. A with its small-particle wall rate halved, from 0.40 to 0.20 h⁻¹, would give 469, so choosing the nearest prediction could pick the wrong account. From 540 and 460, A predicts 415 and B predicts 435, so 425 fits both and the question stays open. From 549 and 451, the predictions are just over 24 apart. Their bands no longer overlap, but 425 falls in the gap and fits neither. Rounding to 413 and 437 would seem to admit both. The remedy is a more uneven start, not a rule changed after the reading. If you change a coefficient to fit any of these results, the run has joined the training data and you need a new one to test it.

### What did each test separate?

> Could two different accounts of the losses explain the same concentration history? Yes, and collecting more of the same history will not separate them. First check an inert tracer against the metered flow and mixed volume, check the starting mixture with a separate instrument, and fit the loss rates. Write down the predictions and the tolerance, then make the reserved run. With flow and wall rates unchanged, a sufficiently uneven mixture can separate the two predictions. Here 800 small and 200 large per cm³ leave 351 at 2 h under A (small particles lost faster) and 499 under B (large particles lost faster). Counting each size separately after subtracting the background also tells us which size is lost faster. A change in flow separates dilution from wall loss, but only if the stirring and the wall rates stay fixed. If the rule accepts both accounts, the question is still open. If it accepts neither, check the errors behind the tolerance, then ask what the model missed. If it accepts one, confirm it with a new run, and ask which errors the runs share.

<a id="theory-9.6.3-p26"></a>
A test can rule out only rivals that predict a distinguishable result. In a real chamber, perfect mixing, constant rates and known starting numbers each need their own evidence. [Section 9.4](receptor-models.md#theory-9.4.1) meets the same limit outdoors, where several sources share one monitor. The sums $\lambda+\beta_i$ are also a small example of a general problem, in which measurements fix some combinations of the unknowns and leave others free. [Section 9.7](inverse-problems.md#theory-9.7-p1) asks how to find those combinations when there are many unknowns.

[Part II opening and symbols](../parts/weather-climate/index.md) · [Index for Part II](../parts/weather-climate/subject-index.md)

## Sources

<a id="alfarra"></a>
[1] Rami Alfarra et al. (2023). “Physical and Chemical Characterization of the Chamber.” In Jean-François Doussin, Hendrik Fuchs, Astrid Kiendler-Scharr, Paul Seakins and John Wenger, eds., *A Practical Guide to Atmospheric Simulation Chambers*, Springer. [doi:10.1007/978-3-031-22277-1_2](https://doi.org/10.1007/978-3-031-22277-1_2). §2.2, p. 79, §2.4, pp. 89–92, and §2.5, pp. 93–96. The exact overlap of the two loss accounts and the tests that separate them are our own derivation. Return to [dilution](#theory-9.6.1-p2), [particle wall loss](#theory-9.6.2-p1), [vapor exchange](#theory-9.6.2-p9) or [wall charge](#theory-9.6.2-p13).

<a id="sp"></a>
[2] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §13.2, p. 543, Eq. 13.28. Return to [growth and particle number](#theory-9.6.2-p13).

<a id="seakins"></a>
[3] Paul Seakins et al. (2023). “Analysis of Chamber Data.” In Jean-François Doussin et al., eds., *A Practical Guide to Atmospheric Simulation Chambers*, Springer. [doi:10.1007/978-3-031-22277-1_7](https://doi.org/10.1007/978-3-031-22277-1_7). §7.6.3, pp. 266–269. Return to [tuning and testing](#theory-9.6.3-p14).
