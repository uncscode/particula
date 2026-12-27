---
theorySection: true
theorySymbols:
  N: local-molecular-number-density@theory-2.1.1-p2
  L: local-avogadro-constant@theory-2.1.3-p17
  k: local-rate-coefficient@theory-2.1.1-p2
  a: local-activation-frequency@theory-2.1.1-p5
  b: local-return-frequency@theory-2.1.1-p5
  c: local-product-frequency@theory-2.1.1-p5
  y: local-pulse-fraction@theory-2.1.2-p1
  t: local-elapsed-time@theory-2.1.2-p1
  τ: local-family-lifetime@theory-2.1.2-p5
  γ: local-decay-rate@theory-2.1.3-p5
description: Follow one gas pulse through a short-lived intermediate, then decide when a steady-state shortcut gives the right rate and the right amount of product.
---

# 2.1 Reaction kinetics and chemical families

<a id="theory-2.1"></a>
<a id="theory-2.1-fig1"></a>
![Two columns show product five seconds after a gas pulse. The full model has turned 17.4 percent of the pulse into product and the steady-state estimate 22.1 percent. Arrows show both forming product at about 3.9 percent of the pulse per second.](../../images/reaction-kinetics/toc.svg)

<a id="theory-2.1-p1"></a>
[Section 1.5](../thermodynamics/atmospheric-structure.md#theory-1.5.3-p12) asked when a reactive fragment disappears almost as fast as it forms. If the two rates nearly balance, can we skip the fragment when calculating how much gas has reacted? Imagine releasing a pulse of gas A into well-mixed air. A must first become an excited molecule X before it can form product P. The *steady-state shortcut* assumes X adjusts instantly to the amount of A present. After five seconds the shortcut and a model that tracks X give nearly the same rate, about 3.9% of the pulse per second. Yet tracking X gives **17.44% converted**, while the shortcut gives **22.12%**. What happened in the first few seconds?

## Knowledge graph

<a id="theory-2.1-fig2"></a>
![Only the conversion of X to P removes gas from the family. At five seconds A holds 74.8% of the pulse, X holds 7.8% and the remaining 17.4% has become product. The steady-state estimate starts making product immediately and has reached 22.1% by then.](../../images/reaction-kinetics/graph.svg)

<a id="theory-2.1-p2"></a>
Follow the two arrows inside the dashed boundary. A can become X and return without changing the number of molecules in the family. Only X can leave as product. How much X we have now sets the rate now. To find the product so far, add what formed during each second. The full calculation starts with no X, so its first one-second layer of product is thinner. We chose synthetic frequencies of 0.1 s⁻¹ for activation, 0.5 s⁻¹ for return and 0.5 s⁻¹ for product formation. If the supply from A stayed fixed, X would adjust on a timescale of one second. What sets that time?

<a id="theory-2.1.1"></a>
## 2.1.1 Rate laws and reaction order

<a id="theory-2.1.1-p1"></a>
A collision with a gas molecule M can give A enough energy to become X. Another collision can remove that energy and return X to A. Or X can decompose before the next collision. We count the products of each decomposition as one unit P, even if it yields several fragments. This is the Lindemann mechanism [[1]](#sp "Seinfeld & Pandis (2016) · §3.3, pp. 76–77, mechanism and Eqs. 3.11–3.12 · Activation by a collider, collisional return and decomposition.").

<a id="theory-2.1.1-eq1"></a>
[Equation 2.1.1.1](#theory-2.1.1-eq1) · Activation, return and product formation

$$
\begin{aligned}
\text{A}+\text{M}&\rightleftharpoons\text{X}+\text{M},\\
\text{X}&\rightarrow\text{P}.
\end{aligned}
$$

<a id="theory-2.1.1-p2"></a>
Let $N$ be a molecular number density in m⁻³, as in [§1.1.3](../thermodynamics/air-composition.md#theory-1.1.3-eq1). Each step has a rate coefficient, $k_1$ for activation, $k_{-1}$ for return and $k_2$ for product formation. For these single-step reactions, multiply the coefficient by the number density of each reactant to get events per cubic metre per second.

<a id="theory-2.1.1-eq2"></a>
[Equation 2.1.1.2](#theory-2.1.1-eq2) · Rate of each step

$$
\begin{aligned}
\text{activation}&=k_1N_\text{M}N_\text{A},\\
\text{return}&=k_{-1}N_\text{M}N_\text{X},\\
\text{product}&=k_2N_\text{X}.
\end{aligned}
$$

<a id="theory-2.1.1-p3"></a>
For a rate law written as a product of concentration powers, the *overall order* is the sum of the exponents. Product formation is first order, so $k_2$ is in s⁻¹. The two collision steps are second order, and their coefficients are in m³ s⁻¹ [[1]](#sp "Seinfeld & Pandis (2016) · §3.1, pp. 69–70, Eqs. 3.1 and 3.3 · First- and second-order rate laws and their units, given there per cm³."). For the same molecular count basis, multiply a coefficient in cm³ s⁻¹ by $10^{-6}$ to express it in m³ s⁻¹.

<a id="theory-2.1.1-p4"></a>
M comes back from every collision, and in air it far outnumbers A. At fixed volume and temperature $N_\text{M}$ therefore stays constant, and we can fold it into the coefficients. Each step now has a frequency in s⁻¹.

<a id="theory-2.1.1-eq3"></a>
[Equation 2.1.1.3](#theory-2.1.1-eq3) · Three frequencies

$$
\begin{aligned}
a&=k_1N_\text{M},\\
b&=k_{-1}N_\text{M},\\
c&=k_2.
\end{aligned}
$$

<a id="theory-2.1.1-p5"></a>
In this section $a$, $b$ and $c$ are the frequencies of activation, return and product formation. They have no connection with the bin edges $a$ and $b$ of [§3.1](../properties/size-distributions.md). Take $N_\text{M}=2.5\times10^{25}$ m⁻³, close to air at the surface, with $k_1=4\times10^{-27}$ and $k_{-1}=2\times10^{-26}$ m³ s⁻¹. Then $a=0.1$ and $b=0.5$ s⁻¹, and we choose $c=0.5$ s⁻¹ to match. Small molecules collide with a coefficient near $1.5\times10^{-16}$ m³ s⁻¹ [[1]](#sp "Seinfeld & Pandis (2016) · §3.2.1, p. 73 · Order-of-magnitude collision estimate, 1.5 × 10⁻¹⁰ cm³ per molecule per s."), billions of times larger than ours. Only a small share of collisions changes the molecule’s state in our example. We chose these coefficients so that the adjustment takes seconds.

<a id="theory-2.1.1-p6"></a>
The two ways out of X give a combined frequency $b+c=1$ s⁻¹. The mean lifetime of X is $1/(b+c)=1$ s. With A held fixed, this is also the time for the gap between X and its steady value to shrink by a factor of $e$. We’ll call it the *response time* to a fixed supply. In our pulse A changes too, so the actual adjustment is slightly different. Does that quick turnover empty the pulse just as quickly?

<a id="theory-2.1.2"></a>
## 2.1.2 Chemical families and timescales

<a id="theory-2.1.2-p1"></a>
Divide the number densities of A, X and product units P by the initial number density of A. Write each resulting fraction of the pulse as $y$ with the species as a subscript. At time $t=0$ in seconds, $y_\text{A}=1$ and the other two are zero. The volume is fixed and nothing else enters or leaves. Write one balance for each member, then add them.

<a id="theory-2.1.2-eq1"></a>
[Equation 2.1.2.1](#theory-2.1.2-eq1) · Two members and their family

$$
\begin{aligned}
\frac{dy_\text{A}}{dt}&=-a\,y_\text{A}+b\,y_\text{X},\\
\frac{dy_\text{X}}{dt}&=a\,y_\text{A}-(b+c)\,y_\text{X},\\
\frac{d}{dt}(y_\text{A}+y_\text{X})&=-c\,y_\text{X}.
\end{aligned}
$$

<a id="theory-2.1.2-p2"></a>
Activation and return appear in both member balances with opposite signs, so they cancel in the sum. A and X together form a **chemical family**, a group we can follow as a whole. This is especially useful when members interconvert faster than the group is lost [[1]](#sp "Seinfeld & Pandis (2016) · §3.6, pp. 81–82, Eqs. 3.27–3.29 · Family of two members, with exchange cancelling in the sum."). The sofa and the room air in [§1.2](../thermodynamics/residence-times.md#theory-1.2.2-eq2) shared a boundary in the same way. The last line of the equation is exact at any speed of exchange. It also says that everything the family loses becomes product, at the rate $dy_\text{P}/dt=c\,y_\text{X}$.

<a id="theory-2.1.2-p3"></a>
At 5 s, solving these equations gives the “Full” column below. The “Shortcut” column is the steady-state estimate from the opening, derived in [§2.1.3](#theory-2.1.3).

| Share of the pulse at 5 s | Full (%) | Shortcut (%) |
| --- | ---: | ---: |
| A | 74.77 | 77.88 |
| X | 7.80 | Outside the budget |
| P | 17.44 | 22.12 |
| Total, from unrounded values | 100.00 | 100.00 |

<a id="theory-2.1.2-p4"></a>
The shortcut moves gas straight from A to P. The full calculation has 7.8% of the pulse in X. Compared with the shortcut, it has 4.7 percentage points less product and 3.1 points less A, which together make up the gas in X. A detector that sees only A and P would miss X entirely.

### How long does the family last?

<a id="theory-2.1.2-p5"></a>
For a positive loss rate, divide the family amount by that rate to get its instantaneous lifetime $\tau$ in seconds [[1]](#sp "Seinfeld & Pandis (2016) · §3.6, p. 82, Eqs. 3.30–3.35 · Family lifetime from the member ratio, then with fast exchange.").

<a id="theory-2.1.2-eq2"></a>
[Equation 2.1.2.2](#theory-2.1.2-eq2) · Family lifetime, exact and with fast exchange

$$
\begin{aligned}
\tau&=\frac{y_\text{A}+y_\text{X}}{c\,y_\text{X}}
=\frac1c\left(1+\frac{y_\text{A}}{y_\text{X}}\right),\\
\tau&\approx\frac1c\left(1+\frac ba\right)
\qquad(b\gg c).
\end{aligned}
$$

<a id="theory-2.1.2-p6"></a>
At release there is no X, so the loss rate is zero and the ratio is undefined. Once X has built up, return nearly balances activation if $b\gg c$. Then $a y_\text{A}\approx b y_\text{X}$, which gives the second line. Our pulse instead has $b=c$. The first line gives 21.2 s at 5 s. As the ratio of A to X settles, the family approaches exponential decay with a rate coefficient of 0.0475 s⁻¹. Its reciprocal gives the limiting lifetime of 21.05 s. The proof in §2.1.3 derives the rate in [Equation 2.1.3.3](#theory-2.1.3-eq3). The second line gives only 12 s, a little over half, because product formation competes with return and keeps X scarcer than fast exchange would. If A were also lost directly, add its loss to the denominator.

<a id="theory-2.1.2-p7"></a>
So X lives 1 s and its family about 21 s, because most of the family sits in A, where it cannot form product. X turns over many times while the family drains. Can we use that difference to stop tracking X?

<a id="theory-2.1.3"></a>
## 2.1.3 Steady-state approximations

<a id="theory-2.1.3-p1"></a>
Set the supply of X equal to its removal, $a\,y_\text{A}=(b+c)\,y_\text{X}$. X then follows directly from A, and one equation remains. This is the **steady-state approximation** [[1]](#sp "Seinfeld & Pandis (2016) · §3.3, p. 77, Eqs. 3.13–3.15 · Balance on the intermediate and the resulting overall rate.") [[2]](#fs "Flagan & Seinfeld (1988) · Ch. 1, Appendix A, p. 25, Eqs. A.18–A.20 · The same balance and overall rate."). Replacing X in the loss to P gives an effective loss frequency $k_\text{ss}$ per molecule of A. Tildes mark the estimates.

<a id="theory-2.1.3-eq1"></a>
[Equation 2.1.3.1](#theory-2.1.3-eq1) · The shortcut

$$
\begin{aligned}
\tilde y_\text{X}&=\frac{a}{b+c}\,\tilde y_\text{A},\\
k_\text{ss}&=\frac{ac}{b+c},\\
\tilde y_\text{A}&=e^{-k_\text{ss}t},\\
\tilde y_\text{P}&=1-e^{-k_\text{ss}t}.
\end{aligned}
$$

<a id="theory-2.1.3-p2"></a>
Our pulse has $k_\text{ss}=0.05$ s⁻¹. At $t=0$ the first line sets the rate as if X already amounted to 10% of the pulse. The amounts tell a different story, because the shortcut still counts the entire pulse as A. The shortcut’s own budget is $\tilde y_\text{A}+\tilde y_\text{P}=1$, so adding $\tilde y_\text{X}$ to it would count that gas twice.

<details class="theory-proof">
<summary>Show full derivation · The shortcut and the exact pulse</summary>

<a id="theory-2.1.3-p3"></a>
Substitute the balance on X into the first line of [Equation 2.1.2.1](#theory-2.1.2-eq1).

<a id="theory-2.1.3-eq2" tabindex="-1"></a>
[Equation 2.1.3.2](#theory-2.1.3-eq2) · One equation for A

$$
\begin{aligned}
\frac{d\tilde y_\text{A}}{dt}
&=-a\,\tilde y_\text{A}+\frac{ab}{b+c}\,\tilde y_\text{A}\\
&=-\frac{ac}{b+c}\,\tilde y_\text{A}.
\end{aligned}
$$

<a id="theory-2.1.3-p4"></a>
With $\tilde y_\text{A}(0)=1$ this integrates to the exponential. Product forms at $c\,\tilde y_\text{X}=k_\text{ss}\tilde y_\text{A}$, which integrates to $1-e^{-k_\text{ss}t}$.

<a id="theory-2.1.3-p5"></a>
For the full pair, look for solutions in which A and X both vary as $e^{-\gamma t}$, with a decay rate $\gamma$ in s⁻¹. The balance on A then gives $(a-\gamma)\,y_\text{A}=b\,y_\text{X}$, and the balance on X gives $(b+c-\gamma)\,y_\text{X}=a\,y_\text{A}$. Multiply the two and cancel $y_\text{A}y_\text{X}$ to get $(a-\gamma)(b+c-\gamma)=ab$, the first line below. The [room and sofa](../thermodynamics/residence-times.md#theory-1.2.3-eq4) gave a quadratic of the same form. The full solution adds the two exponentials, with weights set by $y_\text{X}=0$ and $dy_\text{X}/dt=a$ at $t=0$. Integrating $c\,y_\text{X}$ from zero gives $y_\text{P}$.

<a id="theory-2.1.3-eq3" tabindex="-1"></a>
[Equation 2.1.3.3](#theory-2.1.3-eq3) · Two decay rates and the exact pulse

$$
\begin{aligned}
\gamma^2&=(a+b+c)\,\gamma-ac,\\[4pt]
y_\text{X}&=\frac{a}{\gamma_+-\gamma_-}
\left(e^{-\gamma_-t}-e^{-\gamma_+t}\right),\\[4pt]
y_\text{P}&=1-\frac{\gamma_+e^{-\gamma_-t}-\gamma_-e^{-\gamma_+t}}
{\gamma_+-\gamma_-}.
\end{aligned}
$$

<a id="theory-2.1.3-p6"></a>
Here $\gamma_+$ is the larger root, and the two differ whenever $b>0$. At $t=0$ both X and P vanish, and the slope of X is $a$, as the balances require. Differentiating $y_\text{P}$ and using $\gamma_+\gamma_-=ac$ recovers $c\,y_\text{X}$. Setting the derivative of X to zero gives its peak at $t=\ln(\gamma_+/\gamma_-)/(\gamma_+-\gamma_-)$. For our pulse the roots are 1.0525 and 0.0475 s⁻¹. The fast one governs the build-up of X, and the slow one is about 5% below $k_\text{ss}$.

</details>

<a id="theory-2.1.3-fig1"></a>
![Two panels from 0 to 10 seconds. In the top panel the steady-state formation rate starts at 5 percent of the pulse per second and falls. The full rate starts at zero, peaks near 4.1 percent per second at 3 seconds and nearly matches the steady-state rate at 5 seconds. In the bottom panel the full product stays below the steady-state product throughout, at 17.44 against 22.12 percent at 5 seconds.](../../images/reaction-kinetics/response.svg)

[**Figure 2.1.3.1.**](#theory-2.1.3-fig1) Rate of product formation (top) and cumulative product (bottom) after one pulse of A, with synthetic $a=0.1$ and $b=c=0.5$ s⁻¹. Solid curves solve [Equation 2.1.2.1](#theory-2.1.2-eq1). Dashed curves use [Equation 2.1.3.1](#theory-2.1.3-eq1). The dotted line marks 5 s, just after the rates cross. At that time the gap between the totals is still 4.68 percentage points.

<a id="theory-2.1.3-p7"></a>
Read the top panel first. X has to build up, so the full rate starts at zero. At 1 s it is 3.0% of the pulse per second against 4.8% for the shortcut. The full rate peaks 3.08 s after release, when the supply of X equals its loss. The two models’ rates cross later, about 4.9 s after release. After the crossing the full rate is slightly higher, because more of its gas is still waiting in A and X. That difference in rate grows to about 2% of the shortcut rate by 10 s. Now read the bottom panel, which adds up the area under each rate. The shortcut builds its lead while its rate is higher. The gap in product is therefore widest at the crossing, 4.68 points, and closes slowly as the last of the family becomes product.

### Does steady mean constant?

<a id="theory-2.1.3-p8"></a>
The steady-state value of X tracks A as A changes. In the full calculation, X falls from 7.80% of the pulse at 5 s to 6.19% at 10 s. What stays small is the difference between two large flows. At 5 s, activation supplies X at 7.48% of the pulse per second and the two exits remove 7.80%. The net change is −0.32% of the pulse per second, about 4% of either flow. Both textbooks make this point, and both warn that the balance needs a short initial interval to form [[1]](#sp "Seinfeld & Pandis (2016) · §3.3, p. 77, Eqs. 3.16–3.17 and following text · The intermediate tracks A after an initial interval.") [[2]](#fs "Flagan & Seinfeld (1988) · Ch. 1, Appendix A, p. 25, Eqs. A.21–A.22 and following text · Slow drift of the intermediate and the initial interval."). Neither passage says how much extra product the shortcut makes in that interval.

### How wrong can the product be?

<a id="theory-2.1.3-p9"></a>
Suppose we release one pulse of pure A, with positive constant $a,b,c$ and the budget in [Equation 2.1.3.1](#theory-2.1.3-eq1). We can then bound the product error at every finite time after release, without solving the full balances.

<a id="theory-2.1.3-eq4"></a>
[Equation 2.1.3.4](#theory-2.1.3-eq4) · Bound on the product error

$$
0<\tilde y_\text{P}-y_\text{P}<\frac{a}{a+b+c}
\qquad(t>0).
$$

<a id="theory-2.1.3-p10"></a>
For this starting state, the shortcut always predicts too much product. The excess stays below $a/(a+b+c)$, which also caps the share of the pulse that X can hold. We’ll call this the *bound*. For our pulse it is 9.1 percentage points, and the largest actual error is 4.68. Change the start and the bound no longer applies. If 20% of the same pulse starts as X and the rest as A, the full model makes 25.23% product by 5 s. Treating the whole pulse as A still predicts 22.12%, now too little.

<details class="theory-proof">
<summary>Show full derivation · Why the gas in X limits the error</summary>

<a id="theory-2.1.3-p11"></a>
Start with the most X can hold. The family never exceeds the pulse, so $y_\text{A}\le1-y_\text{X}$. Put this into the balance on X. Multiplying by the positive factor $e^{(a+b+c)t}$ keeps the inequality, and integrating from $y_\text{X}=0$ gives the second line.

<a id="theory-2.1.3-eq5" tabindex="-1"></a>
[Equation 2.1.3.5](#theory-2.1.3-eq5) · Most that X can hold

$$
\begin{aligned}
\frac{dy_\text{X}}{dt}&\le a-(a+b+c)\,y_\text{X},\\
y_\text{X}&\le\frac{a}{a+b+c}\left[1-e^{-(a+b+c)t}\right].
\end{aligned}
$$

<a id="theory-2.1.3-p12"></a>
Next, solve the balance on X for $y_\text{X}$ and substitute it into the balance on A. Multiply by $e^{k_\text{ss}t}$. The left side and the $dy_\text{X}/dt$ term combine into the derivative of $e^{k_\text{ss}t}\left(y_\text{A}+\frac{b}{b+c}y_\text{X}\right)$, which leaves $\frac{b\,k_\text{ss}}{b+c}e^{k_\text{ss}t}y_\text{X}$ on the right. Integrate from zero, with $t'$ an earlier time, and divide by $e^{k_\text{ss}t}$.

<a id="theory-2.1.3-eq6" tabindex="-1"></a>
[Equation 2.1.3.6](#theory-2.1.3-eq6) · Exact A in terms of X

$$
\begin{aligned}
\frac{dy_\text{A}}{dt}&=-k_\text{ss}y_\text{A}
-\frac{b}{b+c}\frac{dy_\text{X}}{dt},\\
y_\text{A}&=e^{-k_\text{ss}t}-\frac{b}{b+c}\,y_\text{X}\\
&\quad+\frac{b\,k_\text{ss}}{b+c}
\int_0^t e^{-k_\text{ss}(t-t')}\,y_\text{X}(t')\,dt'.
\end{aligned}
$$

<a id="theory-2.1.3-p13"></a>
The product error is $\tilde y_\text{P}-y_\text{P}=y_\text{A}+y_\text{X}-e^{-k_\text{ss}t}$. Substitute the expression for $y_\text{A}$ from [Equation 2.1.3.6](#theory-2.1.3-eq6).

<a id="theory-2.1.3-eq7" tabindex="-1"></a>
[Equation 2.1.3.7](#theory-2.1.3-eq7) · The error as X now and X earlier

$$
\begin{aligned}
\tilde y_\text{P}-y_\text{P}&=\frac{c}{b+c}\,y_\text{X}(t)\\
&\quad+\frac{b\,k_\text{ss}}{b+c}
\int_0^t e^{-k_\text{ss}(t-t')}\,y_\text{X}(t')\,dt'.
\end{aligned}
$$

<a id="theory-2.1.3-p14"></a>
Every term is positive for $t>0$. The weights on X add up to $1-\frac{b}{b+c}e^{-k_\text{ss}t}$, which is at most one, so the error is no larger than the most X has held. [Equation 2.1.3.5](#theory-2.1.3-eq5) then gives the limit. At 5 s the first term is 3.90 points and the second 0.78, which add to 4.68.

</details>

<a id="theory-2.1.3-p15"></a>
For one pulse of pure A, start with an allowable error in percentage points of that pulse. If the bound falls below it, the shortcut’s product amount is accurate enough at any time. A larger bound leaves the answer open, and we need the full balances. Try a tolerance of one point with three activation frequencies. The bounds are 0.99, 9.09 and 50 points, so only the first passes without further work. The code prints the bound as a percentage of the pulse and checks each case at 5 s. In the rate matrix, each column tells us how one unit of A, X or P changes all three amounts per second. With constant frequencies, multiplying the initial pulse by the matrix exponential advances it to 5 s.

```python
import numpy as np
from scipy.linalg import expm

return_rate = 0.5  # b, 1/s
product_rate = 0.5  # c, 1/s
removal_rate = return_rate + product_rate
pulse = np.array([1.0, 0.0, 0.0])  # A, X, P as fractions


def rate_matrix(activation_rate):
    """Columns show where A, X and P go."""
    return np.array([
        [-activation_rate, return_rate, 0.0],
        [activation_rate, -removal_rate, 0.0],
        [0.0, product_rate, 0.0],
    ])


elapsed_time = 5.0  # s
print("full | steady estimate")
for activation_rate in (0.01, 0.1, 1.0):  # a, 1/s
    bound = activation_rate / (activation_rate + removal_rate)
    matrix = rate_matrix(activation_rate)
    parent, excited, product = expm(matrix * elapsed_time) @ pulse
    rate = product_rate * excited

    steady_rate = activation_rate * product_rate / removal_rate
    steady_parent = np.exp(-steady_rate * elapsed_time)
    estimated_rate = steady_rate * steady_parent
    estimated_product = 1 - steady_parent

    print(f"a = {activation_rate:.2f} per s")
    print(f"bound: {bound:.2%}")
    print(f"rate: {100 * rate:.3f} | {100 * estimated_rate:.3f} %/s")
    print(f"product: {product:.2%} | {estimated_product:.2%}")
    print(f"error: {100 * (estimated_product - product):.2f} points")
```

```text
full | steady estimate
a = 0.01 per s
bound: 0.99%
rate: 0.484 | 0.488 %/s
product: 1.97% | 2.47%
error: 0.49 points
a = 0.10 per s
bound: 9.09%
rate: 3.898 | 3.894 %/s
product: 17.44% | 22.12%
error: 4.68 points
a = 1.00 per s
bound: 50.00%
rate: 8.167 | 4.104 %/s
product: 72.10% | 91.79%
error: 19.70 points
```

<a id="theory-2.1.3-p16"></a>
Each pair lists the full result first. The code subtracts the amounts before rounding. At $a=0.01$ s⁻¹ the error is 0.49 percentage points. The shortcut passes the one-point test. Yet that error is 25% of the product actually formed. If you need relative accuracy, set a relative tolerance. At $a=0.1$ s⁻¹ the bound left the answer open, and the 4.68-point error fails. At $a=1$ s⁻¹ the shortcut predicts 91.79% instead of 72.10%, and its rate is only half the full rate. In all three cases X would respond to a fixed supply on the same 1 s timescale. In the pulse itself, A drains as X fills, which shortens the fast adjustment to about 0.59 s at $a=1$ s⁻¹. Even that quicker response doesn’t rescue the shortcut, because X holds up to 41% of the pulse. When X can hold that much, keep both balances.

<details class="theory-proof">
<summary>Show full derivation · Reproduce the middle case with Particula</summary>

<a id="theory-2.1.3-p17"></a>
Particula’s [gas chemistry solver](../../guide/processes/gas-chemistry.md#rates-units-and-temperature) uses mol m⁻³ of air. Divide the molecular number density of M by Avogadro’s constant $L$ in mol⁻¹ and multiply each bimolecular coefficient by the same constant. The products $a$ and $b$ stay unchanged. The bath gas appears on both sides of each collision, so its concentration affects the rate even though the reaction leaves its amount unchanged.

<a id="theory-2.1.3-eq8" tabindex="-1"></a>
[Equation 2.1.3.8](#theory-2.1.3-eq8) · Activation frequency on a molar basis

$$
a=(k_1 L)\frac{N_\text{M}}{L}=k_1N_\text{M}.
$$

<a id="theory-2.1.3-p18"></a>
Run this block independently with Particula and SciPy. Assign A, X and the combined product unit P the same illustrative molar mass. The mechanism sets the order of the concentrations. We give the solver a starting pulse of one micromole per cubic metre in the mechanism’s species order and integrate for five seconds at 298 K.

```python
import numpy as np
from scipy.constants import Avogadro
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.gas import GasData


def step(name, reactants, products, coefficient, units):
    return {
        "id": name,
        "reactants": {"gas:" + key: 1 for key in reactants},
        "products": {"gas:" + key: 1 for key in products},
        "rate": {"type": "constant", "k": coefficient, "units": units},
    }


species = ["A", "X", "M", "P"]
activation = 4e-27 * Avogadro  # m³/mol/s
deactivation = 2e-26 * Avogadro  # m³/mol/s
conversion = 0.5  # c, 1/s
mechanism = ReactionMechanism.from_dict({
    "version": 1,
    "basis": "mol/m^3-air",
    "species": {"gas:" + name: {} for name in species},
    "reactions": [
        step("activate", ["A", "M"], ["X", "M"], activation, "m^3/mol/s"),
        step("return", ["X", "M"], ["A", "M"], deactivation, "m^3/mol/s"),
        step("react", ["X"], ["P"], conversion, "1/s"),
    ],
})
gas = GasData(
    name=species,
    molar_mass=np.array([0.1, 0.1, 0.028, 0.1]),  # kg/mol
    concentration=np.zeros((1, 4)),
    partitioning=np.zeros(4, dtype=bool),
)
solver = ChemistrySolver(method="ros3", rtol=1e-9, atol=1e-20)
chemistry = GasChemistry(mechanism.bind(gas), solver)

molar_pulse = 1e-6  # mol/m³
initial = {
    "gas:A": molar_pulse,
    "gas:X": 0.0,
    "gas:M": 2.5e25 / Avogadro,
    "gas:P": 0.0,
}
order = [name for name, _ in mechanism.species]
start = np.array([initial[name] for name in order])
final, _ = chemistry.integrate(start, temperature=298.0, duration=5.0)

fraction = dict(zip(order, final / molar_pulse, strict=True))
print(f"product: {fraction['gas:P']:.2%} of pulse")
print(f"rate: {conversion * fraction['gas:X']:.3%} of pulse/s")
```

```text
product: 17.44% of pulse
rate: 3.898% of pulse/s
```

<a id="theory-2.1.3-p19"></a>
This checks the full calculation against an independent solver. Both use the same synthetic rates. In this mechanism, change the concentration of M to change the collision frequencies. Changing a pressure setting alone leaves these constant-coefficient reactions unchanged.

</details>

### What changes with pressure?

<a id="theory-2.1.3-p20"></a>
More air means more colliders. Put $N_\text{M}$ back into $k_\text{ss}$ and look at each extreme [[1]](#sp "Seinfeld & Pandis (2016) · §3.3, p. 77, Eq. 3.15 and following text · Limits with fast and slow collisional return.").

<a id="theory-2.1.3-eq9"></a>
[Equation 2.1.3.9](#theory-2.1.3-eq9) · Low and high pressure

$$
\begin{aligned}
k_\text{ss}&=\frac{k_1k_2N_\text{M}}{k_{-1}N_\text{M}+k_2},\\
k_\text{ss}&\to k_1N_\text{M}
&&(k_{-1}N_\text{M}\ll k_2),\\
k_\text{ss}&\to \frac{k_1k_2}{k_{-1}}
&&(k_{-1}N_\text{M}\gg k_2).
\end{aligned}
$$

<a id="theory-2.1.3-p21"></a>
Deep in the low-pressure limit nearly every X becomes product. At fixed A density, doubling the density of M then nearly doubles the rate predicted by the shortcut. The reaction is second order overall. At high pressure most X returns to A first. More air then speeds activation and return equally, and the reaction becomes first order. Our pulse sits at the midpoint, where return and product formation are equally fast. Now vary the density of M at fixed temperature, which scales $a$ and $b$ together. The product gap grows while the shortcut’s rate is higher, so it peaks when the two rates cross. For each row, solve $k_\text{ss}\tilde y_\text{A}=c\,y_\text{X}$ for the time after release, using [Equations 2.1.3.1](#theory-2.1.3-eq1) and [2.1.3.3](#theory-2.1.3-eq3). From top to bottom the crossings come at 7.8, 4.9, 10.9 and 10.9 s. Subtract the full product from the shortcut’s product at that time.

| Relative M density | Response time $1/(b+c)$ (s) | $k_\text{ss}$ (% s⁻¹) | Bound (points) | Peak gap (points) |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | 1.82 | 0.91 | 1.8 | 1.5 |
| 1 | 1.00 | 5.00 | 9.1 | 4.7 |
| 10 | 0.18 | 9.09 | 15.4 | 6.2 |
| 100 | 0.02 | 9.90 | 16.5 | 6.6 |

<a id="theory-2.1.3-p22"></a>
At 100 times the original density of M, X adjusts to a fixed supply about 50 times faster, yet the peak gap grows. Fast collisions fill X as quickly as they empty it, so its share of the surviving family after adjustment approaches $a/(a+b)$, or one sixth. The fast-exchange lifetime from [Equation 2.1.2.2](#theory-2.1.2-eq2) now works well. It still gives 12 s, since $b/a$ hasn’t changed, and the full balances approach 12.08 s. The limiting coefficient describes a loss per molecule of A. Applying it to the entire family works best when $k_1\ll k_{-1}$, so the share held in X is small. Measured rates for the related case of two molecules joining also change more gradually between the limits than this simple form does [[1]](#sp "Seinfeld & Pandis (2016) · §3.5, p. 80, with Eq. 3.25 · Observed transitions broader than the simple form for association reactions."). Use evaluated data for a real reaction.

### Release a second pulse

<a id="theory-2.1.3-p23"></a>
Ten seconds after the first pulse, release the same amount of A again. Before running the code, predict two things for our $a=0.1$ s⁻¹ case, with every percentage taken relative to one pulse. What happens to each rate at the moment of release? Five seconds after that second release, is the product error back to 4.68 points? The block reuses the variables from the first Python block.

```python
activation_rate = 0.1  # a, 1/s
steady_rate = activation_rate * product_rate / removal_rate
matrix = rate_matrix(activation_rate)

# Let the first pulse react for 10 s, then add the second.
state = expm(matrix * 10.0) @ pulse + pulse
steady_parent = np.exp(-steady_rate * 10.0) + 1.0

print("full | steady estimate")
for time in (0.0, 5.0):  # s after the second release
    parent, excited, product = expm(matrix * time) @ state
    rate = product_rate * excited
    steady_now = steady_parent * np.exp(-steady_rate * time)
    estimated_rate = steady_rate * steady_now
    error = (2.0 - steady_now) - product

    print(f"{time:.0f} s after release")
    print(f"rate: {100 * rate:.2f} | {100 * estimated_rate:.2f} %/s")
    print(f"product error: {100 * error:.2f} points")
```

```text
full | steady estimate
0 s after release
rate: 3.09 | 8.03 %/s
product error: 4.47 points
5 s after release
rate: 6.34 | 6.26 %/s
product error: 8.80 points
```

<a id="theory-2.1.3-p24"></a>
The full rate does not jump, because new A must first become X. The shortcut jumps at once by 5% of one pulse per second. Five seconds after the second release the rates nearly agree again, yet the product error has almost doubled to 8.80 points. The equations are linear, so each pulse brings its own error, 4.68 points from the new one and 4.12 left from the old. The bounds also add. For two equal pulses, double the bound if you keep one pulse as the denominator. Agreement between the rates reveals none of this. A steady supply gives the balance time to form, and frequent changes keep restarting the clock.

> Before dropping an intermediate, ask how much it can hold and how fast it responds. For the product from one pulse of pure A, express your tolerance as a fraction of the pulse. If the bound $a/(a+b+c)$ is smaller than that tolerance, the shortcut is accurate enough. Otherwise, solve the full balances and check. A short response time $1/(b+c)$ alone cannot guarantee an accurate rate. Keep X if the supply changes on that timescale, if the early response matters or if X can hold a large share of the pulse.

<a id="theory-2.1.3-p25"></a>
A related problem arises when light changes faster than gases can adjust. In a sunlit chamber, NO, NO₂ and O₃ settle toward a balance that depends on how fast light splits NO₂. Researchers inferred that rate from the three gases and compared it with a light sensor on an overcast day of rapid changes. The steady-state estimate lagged behind, with a correlation of 0.940. Including the rate of change of NO divided by the NO₂ concentration raised the correlation with the external radiometer to 0.994 [[3]](#bohn "Bohn et al. (2005) · pp. 497–498, Eqs. 17 and 19, Figs. 4–6 · Steady-state and time-dependent estimates on 9 March 2002, compared with radiometry."). This comparison tests how well the inferred frequency tracks the changing light. It gives no error bound for our synthetic pulse.

<a id="theory-2.1.3-p26"></a>
If we keep X in a box calculation, we need to give it a starting amount, even when that amount is zero. When you build a box from cataloged reactions, the [gas chemistry guide](../../guide/processes/gas-chemistry.md#inspect-box-inputs-before-export) shows how to list the gases that need initial concentrations. Our pulse used fixed frequencies. When sunlight breaks a molecule, the frequency follows the light. Which wavelengths count, and how many photons reach the molecule from all directions? The next section, on [actinic flux and photolysis rates](actinic-flux.md#theory-2.2), takes up those questions.

[Part I opening and symbols](../parts/part-i/index.md) · [Index for Part I](../parts/part-i/subject-index.md)

## Sources

<a id="sp"></a>
[1] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). §3.1, pp. 69–70, Eqs. 3.1 and 3.3, §3.2.1, p. 73, §3.3, pp. 76–77, Eqs. 3.11–3.17, §3.5, p. 80, with Eq. 3.25, and §3.6, pp. 81–82, Eqs. 3.27–3.35. Return to [the mechanism](#theory-2.1.1-p1), [reaction order](#theory-2.1.1-p3), [the collision estimate](#theory-2.1.1-p5), [the family balance](#theory-2.1.2-p2), [the family lifetime](#theory-2.1.2-p5), [the shortcut](#theory-2.1.3-p1), [the moving balance](#theory-2.1.3-p8), [the pressure limits](#theory-2.1.3-p20) or [real transitions](#theory-2.1.3-p22).

<a id="fs"></a>
[2] Richard C. Flagan and John H. Seinfeld (1988). *Fundamentals of Air Pollution Engineering*. Prentice-Hall. ISBN 0133325377. [Caltech record](https://authors.library.caltech.edu/records/ct9b4-4jj24). Ch. 1, Appendix A, p. 25, Eqs. A.18–A.22. Return to [the shortcut](#theory-2.1.3-p1) or [the moving balance](#theory-2.1.3-p8).

<a id="bohn"></a>
[3] Birger Bohn, Franz Rohrer, Theo Brauers and Andreas Wahner (2005). “Actinometric measurements of NO₂ photolysis frequencies in the atmosphere simulation chamber SAPHIR.” *Atmospheric Chemistry and Physics* 5, 493–503. [doi:10.5194/acp-5-493-2005](https://doi.org/10.5194/acp-5-493-2005). Pp. 497–498, Eqs. 17 and 19 and Figs. 4–6. [Return to the chamber test](#theory-2.1.3-p25).
