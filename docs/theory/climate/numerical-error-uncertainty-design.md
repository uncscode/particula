---
theorySection: true
theorySymbols:
  C: local-tracer-concentration@theory-9.8.1-p2
  T: local-exposure-time@theory-9.8.1-p2
  k: local-capture-rate@theory-9.8.1-p2
  L: local-capture-log-loss@theory-9.8.1-p2
  Y: local-observed-log-loss@theory-9.8.1-p4
  D: local-paired-difference@theory-9.8.1-p4
  d: local-dilution-loss@theory-9.8.1-p4
  b: local-channel-drift@theory-9.8.1-p4
  e: local-readout-error@theory-9.8.1-p4
  r: local-preparation@theory-9.8.1-p4
  j: local-channel@theory-9.8.1-p2
  μ: local-expected-difference@theory-9.8.1-p5
  δ: local-planning-shift@theory-9.8.1-p5
  σ: local-channel-standard-deviation@theory-9.8.3-p1
  n: local-preparation-count@theory-9.8.3-p1
  s: local-campaign-standard-error@theory-9.8.3-p1
  V: local-difference-variance@theory-9.8.3-p3
  Σ: local-channel-covariance@theory-9.8.3-p3
  c: local-rejection-cutoff@theory-9.8.4-p1
  z: local-normal-quantile@theory-9.8.4-p1
  Φ: local-normal-distribution@theory-9.8.4-p1
  h: local-time-step@theory-9.8.2-p1
  M: local-step-count@theory-9.8.2-p1
description: Follow the same chamber reading across two decision thresholds and find out when a finer time step, a better calibration or another experiment would help.
---

# 9.8 Numerical error, uncertainty and experimental design

<a id="theory-9.8"></a>
<a id="theory-9.8-fig1"></a>
![With corrected calibration, a chamber mean log-loss difference of 0.280 clears the exact cutoff of 0.260 but falls short of the two-step cutoff of 0.327.](../../images/numerical-error-uncertainty-design/toc.svg)

<a id="theory-9.8-p1"></a>
For five minutes, larger particles capture tracers in a synthetic chamber experiment. Two measurement channels track 3 nm and 12 nm tracers in the same air. Each channel’s **log loss** is the natural logarithm of starting concentration divided by final concentration. Subtract the 12 nm loss from the 3 nm loss. A campaign of eight independently prepared runs gives a mean difference of **0.280**. Is that enough to reject a reference model that predicts 0.20? Allow 5% false alarms in the upper tail. All eight runs share one corrected calibration. Assume the two channels drift independently. Across campaigns, each channel’s residual drift has a standard deviation of 0.015 in log-loss units. The exact cutoff is **0.260**, so we reject. Two calculation steps raise it to **0.327** and leave the same reading inconclusive.

## Knowledge graph

<a id="theory-9.8-fig2"></a>
![Coarse steps bias the predicted reference. Across each pair, common dilution cancels. Down each channel, drift repeats while readout noise changes. The spread of the drift difference and the reduced noise in the average both contribute to the standard error. Add about 1.645 standard errors to the reference to set the cutoff. Reject only if the measured mean exceeds that cutoff.](../../images/numerical-error-uncertainty-design/graph.svg)

<a id="theory-9.8-p2"></a>
On the left, divide the same five minutes into shorter steps. That changes the prediction while the readings stay fixed. On the right, subtract across a row to remove common dilution. Follow a channel down the column. Fresh readout noise averages down, but the same drift affects every run. Both the remaining readout noise and the spread of the drift difference across campaigns enter the standard error. For our one-sided test with known Gaussian errors, add about 1.645 standard errors to the predicted reference.

<a id="theory-9.8-p3"></a>
[Section 9.7](inverse-problems.md#theory-9.7.3-p11) asked when a second channel helps. How much could we learn by measuring just one size eight times if dilution were unknown in every run?

<a id="theory-9.8.1"></a>
## 9.8.1 What disappears when we subtract two losses?

<a id="theory-9.8.1-p1"></a>
Suppose the concentration of 3 nm particles falls by half. Did they collide with larger particles, or did clean air replace half the sample? With one size and an unknown dilution, either explanation can fit. Add 12 nm particles to the **same** air. Dilution removes the same fraction of both sizes. Collisions can discriminate between them.

<a id="theory-9.8.1-p2"></a>
How does a collision rate give us a logarithmic loss of 0.60 in five minutes? Start each tracer at 100 particles per cm³. Maintain a bath of 24 nm collectors at 100,000 per cm³ ($10^{11}$ m⁻³), replenishing collectors as needed. Each capture removes one tracer from its original class. Ignore collisions among tracers, gains into either class and changes in the bath. For each model $m$ and tracer channel $j$ (1 for 3 nm, 2 for 12 nm), multiply the [collision kernel](../dynamics/coagulation-statistics.md#theory-5.2) $K_{mj}$ (m³ s⁻¹) by collector concentration $N_c$ to get the capture rate $k=K_{mj}N_c$ (s⁻¹). Let $C(0)$ and $C(T)$ be positive tracer concentrations before and after $T=300$ s of capture alone. Call the dimensionless loss $L$. For the 3 nm tracer, a rate of 0.002 s⁻¹ gives $0.002\times300=0.60$. Subtract the other tracer’s loss of 0.40 to get the reference difference of 0.20. With capture alone,

<a id="theory-9.8.1-eq1"></a>
[Equation 9.8.1.1](#theory-9.8.1-eq1)

$$
L=-\ln\frac{C(T)}{C(0)}=kT.
$$

<a id="theory-9.8.1-p3"></a>
Choose the following rates by specifying their products with 300 s. The alternative changes only capture of the smaller tracer. These are invented contrasts for a calculation we can check by hand. The [Particula collision example](../../studies/examples/experimental-design/coagulation.py) uses the same diameters but evaluates physical kernels that change the losses in both channels.

| Model | 3 nm loss | 12 nm loss | Difference |
| --- | ---: | ---: | ---: |
| Reference | 0.60 | 0.40 | 0.20 |
| Alternative | 0.70 | 0.40 | 0.30 |

<a id="theory-9.8.1-p4"></a>
In run $r$ and channel $j$, write $Y_{rj}$ for the log loss from two instantaneous endpoint readings and $L_j$ for the capture loss. A fixed gain cancels in the ratio. A gain change between endpoints can distort it. Calibration scans supply one correction per channel. We assume its residual log error $b_j$ applies to all eight ratios in that channel. Without correction, $b_j$ is the full log error from that gain change. Add the common dilution loss $d_r$ and the independent readout error $e_{rj}$ in each measured log loss. All terms are dimensionless. The paired difference $D_r$ is

<a id="theory-9.8.1-eq2"></a>
[Equation 9.8.1.2](#theory-9.8.1-eq2)

$$
\begin{aligned}
Y_{rj}&=L_j+d_r+b_j+e_{rj},\\
D_r&=Y_{r1}-Y_{r2}\\
&=L_1-L_2+b_1-b_2+e_{r1}-e_{r2}.
\end{aligned}
$$

<a id="theory-9.8.1-p5"></a>
With centered errors across campaigns, the expected difference $\mu$ is 0.20 under the reference and 0.30 under the alternative. Before measuring, suppose the smallest shift worth designing for is $\delta=0.10$. Divide by 300 s to get a change of $3.33\times10^{-4}$ s⁻¹ in the difference of capture rates. Equivalently, the ratio of small to large tracer survival falls by $1-\exp(-0.10)$, or **9.52%**. This choice of what matters physically will set the precision we need.

<details class="theory-proof">
<summary>Show full derivation · How an exponential turns dilution into an additive loss</summary>

<a id="theory-9.8.1-p6"></a>
The change per second due to capture is $-kC$. Divide by the concentration and integrate over the exposure. For the reference small tracer, $k=0.60/300=0.002$ s⁻¹. The bath therefore implies a kernel of $2.0\times10^{-14}$ m³ s⁻¹. Let dilution alone leave the fraction $\exp(-d_r)$ of either tracer. Let $C_{\mathrm{end}}$ be the concentration after both capture and dilution. Multiplying the two survivals gives

<a id="theory-9.8.1-eq3" tabindex="-1"></a>
[Equation 9.8.1.3](#theory-9.8.1-eq3)

$$
\begin{aligned}
\int_{C(0)}^{C(T)}\frac{1}{C}\,\mathrm dC&=-kT \quad\text{(capture only)},\\
\frac{C_{\mathrm{end}}}{C(0)}&=\exp(-kT)\exp(-d_r).
\end{aligned}
$$

<a id="theory-9.8.1-p7"></a>
Without dilution, the reference leaves 54.88 and 67.03 particles per cm³. Halve both concentrations by dilution and their ratio stays the same. Taking the negative logarithm of each survival adds $\ln 2$ to each loss. A constant instrument gain also cancels inside each start/end ratio. A gain that changes between readings contributes the log of start gain divided by end gain. After any calibration correction, the remainder is $b_j$.

</details>

<a id="theory-9.8.1-p8"></a>
Now try a **different alternative**. Raise both reference losses by 0.10. The pairs (0.60, 0.40) and (0.70, 0.50) both give 0.20. Would doubling the collector concentration help? With fixed kernels the losses double to (1.20, 0.80) and (1.40, 1.00). Both differences are now 0.40. The new setting cannot recover what subtraction discarded.

<a id="theory-9.8.1-p9"></a>
Keep the individual 3 nm loss instead. Subtract its value in the original bath from its value in the denser bath. With dilution and channel offset unchanged, the reference predicts an increase of $1.20-0.60=0.60$ and the competing model predicts $1.40-0.70=0.70$. The shared offset cancels across the two measurements, but both independent readout errors remain. If dilution varies, [measure it independently](chamber-budgets.md#theory-9.6.1). A change in wall loss between baths could still mimic capture.

<a id="theory-9.8.2"></a>
## 9.8.2 Can a positive concentration still give the wrong answer?

<a id="theory-9.8.2-p1"></a>
Return to the case where only the 3 nm capture rate changes. Even without wall loss, could the calculation exaggerate the separation? Try advancing capture in steps of $h$ seconds. Take $M=T/h$ equal steps, a positive integer. Forward Euler subtracts $kh$ times the concentration **at the start** of each step. The actual capture rate per unit volume falls during the step as tracers disappear. Holding it at its initial value removes too many. Apply Euler **only to capture**. Multiply the resulting survival by the exact dilution factor $\exp(-d_r)$, common to both sizes. That factor cancels. A single Euler step on the sum of capture and dilution rates need not preserve this cancellation. For $0\le kh<1$, write $\widehat{L}(M)$ for the capture loss estimated in $M$ steps for one channel.

<a id="theory-9.8.2-eq1"></a>
[Equation 9.8.2.1](#theory-9.8.2-eq1)

$$
\widehat{L}(M)=-M\ln(1-kh).
$$

<a id="theory-9.8.2-p2"></a>
Take two 150 s steps. In the reference, the smaller tracer keeps 70% each time, the larger 80%. Their survival fractions are $0.70^2=0.49$ and $0.80^2=0.64$. Both look physically possible. Yet the difference of losses is $-\ln(0.49/0.64)=0.2671$, well above 0.20. For the alternative the smaller tracer keeps $0.65^2=0.4225$, raising the difference to 0.4153. The predicted gap has grown from 0.1000 to **0.1482**.

<a id="theory-9.8.2-p3"></a>
The same time-step error now pulls our judgment in opposite directions. A larger predicted gap makes the experiment look easier. A higher reference prediction makes an observation of 0.280 look less surprising.

<details class="theory-proof">
<summary>Show full derivation · Why halving the step eventually halves the bias</summary>

<a id="theory-9.8.2-p4"></a>
Each step multiplies the surviving concentration by $1-kh$. After $M$ steps the fraction remaining is $(1-kh)^M$. Taking its negative logarithm gives [Equation 9.8.2.1](#theory-9.8.2-eq1). Expand the logarithm at zero and use $Mh=T$.

<a id="theory-9.8.2-eq2" tabindex="-1"></a>
[Equation 9.8.2.2](#theory-9.8.2-eq2)

$$
\begin{aligned}
\widehat{L}(M)&=M\left(kh+\frac{(kh)^2}{2}+\cdots\right),\\
\widehat{L}(M)-L&=\frac{L^2}{2M}+\frac{L^3}{3M^2}+\cdots .
\end{aligned}
$$

<a id="theory-9.8.2-p5"></a>
For positive rates every term of the bias is positive. In the opening comparison the alternative and reference share their larger tracer, so the leading gap error is $(0.70^2-0.60^2)/(2M)=0.065/M$. Its sign depends on which losses enter the subtraction. A zero rate gives zero loss exactly. At $kh=1$ the first step leaves nothing to take a logarithm of. Above one it produces a negative concentration.

</details>

### Can a time step create a signal?

<a id="theory-9.8.2-p6"></a>
Try the [rival that raises both losses equally](#theory-9.8.1-p8). The reference (0.60, 0.40) and the rival (0.70, 0.50) both predict a difference of 0.20. Yet two steps give 0.26706 and 0.28620. Could more preparations reveal that gap of **0.01914**? At 64 steps the gap shrinks to **0.000318**. With exact survival it vanishes. More paired runs reduce readout noise around the same mean. They cannot turn a calculation error into a physical difference. To distinguish these models, [compare the 3 nm loss between baths](#theory-9.8.1-p9).

<a id="theory-9.8.3"></a>
## 9.8.3 What survives eight preparations?

<a id="theory-9.8.3-p1"></a>
Back in the opening comparison, only the 3 nm loss changes, from 0.60 to 0.70. How large is the two-step reference error of 0.0671 compared with the scatter of eight-run means? For $n$ independently prepared pairs under one calibration, draw one centered Gaussian drift per channel per campaign, independently with standard deviation $\sigma_b$. With the reading protocol fixed, each channel in each preparation has a fresh centered Gaussian log-loss readout error with standard deviation $\sigma_e=0.060$, independent of drift and other readouts. Treat both scales as known. The standard deviation $s$ of the campaign mean $\bar D$ over repeated campaigns satisfies

<a id="theory-9.8.3-eq1"></a>
[Equation 9.8.3.1](#theory-9.8.3-eq1)

$$
s^2=2\sigma_b^2+\frac{2\sigma_e^2}{n}.
$$

<a id="theory-9.8.3-p2"></a>
For comparison, suppose we skipped the correction. In this **uncorrected** design take $\sigma_b=0.060$ per channel. At eight preparations the readout contribution to the standard error is 0.030. The differential drift alone contributes 0.0849. Combining the variances gives **0.090**. Even infinitely many preparations under one calibration leave the 0.0849 floor. Taking extra independent endpoint readings could reduce readout noise within a preparation, but it would change the protocol without increasing $n$ or removing drift. Experiments using one instrument can share errors [[1]](#gum "JCGM (2008) · F.1.2.1 Note 2, p. 62 · A shared instrument can correlate experiments."). Here [Equation 9.8.1.2](#theory-9.8.1-eq2) shows why today’s scatter cannot tell us where today’s calibration put the mean. Subtracting the campaign mean from each reading removes the very offset we want to estimate.

<details class="theory-proof">
<summary>Show full derivation · Which covariance enters with a minus sign?</summary>

<a id="theory-9.8.3-p3"></a>
For either error source let $\Sigma$ be the covariance matrix of the two channel errors. Expand the square of their centered difference. Its variance $V$ follows directly from the covariance rule for a linear combination [[1]](#gum "JCGM (2008) · §5.2.2, Eq. 13, p. 21 · Propagation with correlated inputs.").

<a id="theory-9.8.3-eq2" tabindex="-1"></a>
[Equation 9.8.3.2](#theory-9.8.3-eq2)

$$
V=\Sigma_{11}+\Sigma_{22}-2\Sigma_{12}.
$$

<a id="theory-9.8.3-p4"></a>
Identical errors in the two channels give zero. Negative covariance makes the difference noisier. Across preparations, the sign changes role. Any two different paired readings share the same $b_1-b_2$, so their covariance is $V_b$, the variance of that difference. The variance of a single paired reading also includes readout variance $V_e$. Summing the diagonal and off-diagonal terms gives

<a id="theory-9.8.3-eq3" tabindex="-1"></a>
[Equation 9.8.3.3](#theory-9.8.3-eq3)

$$
\begin{aligned}
s^2&=\frac{n(V_b+V_e)+n(n-1)V_b}{n^2}\\
&=V_b+V_e/n.
\end{aligned}
$$

<a id="theory-9.8.3-p5"></a>
Independent equal-variance channels give $V_b=2\sigma_b^2$ and $V_e=2\sigma_e^2$. Split the same total of eight preparations evenly between two genuinely independent calibrations and the drift variance halves.

</details>

<a id="theory-9.8.3-p6"></a>
Return to the **corrected** opening campaign, still with one calibration for all eight preparations. Calibration scans estimate the change in relative response between endpoints. Suppose independent checks across calibration periods put the residual drift standard deviation at 0.015 per channel. The standard error of the mean falls to 0.0367. Is that enough to see a shift of 0.10?

<a id="theory-9.8.4"></a>
## 9.8.4 How many preparations give 80% power?

<a id="theory-9.8.4-p1"></a>
Choose the direction in advance. Reject the reference only when $\bar D$ exceeds a cutoff $c$. A tie leaves the comparison unresolved. Allow 5% false alarms under the reference and ask to detect the specified increase in at least 80% of campaigns generated by the alternative. This second probability is **statistical power**. Write $\Phi$ for the standard normal cumulative distribution and $z_{0.95}$ for its 95th percentile, about 1.645. The reference mean is $\mu_0=0.20$. With a Gaussian mean and known standard error common to both models, the upper-tail test sets the cutoff in the first line [[2]](#np "Neyman and Pearson (1933) · pp. 302–303, Eqs. 33–41 · One-sided test with known normal variance."). The second line follows by measuring the distance from that cutoff to the alternative mean in standard errors, as derived below.

<a id="theory-9.8.4-eq1"></a>
[Equation 9.8.4.1](#theory-9.8.4-eq1)

$$
\begin{aligned}
c&=\mu_0+z_{0.95}s,\\
\text{power}&=\Phi(\delta/s-z_{0.95}).
\end{aligned}
$$

<a id="theory-9.8.4-p2"></a>
With an uncorrected drift standard deviation of 0.060 per channel, power rises from 24.7% with two preparations to 29.7% with eight. Even the limiting power is only **32.0%**. With the standard deviation reduced to 0.015 by correction, six preparations give 79.3% and **seven** give 83.0%. Power increases with the number of preparations here, so seven is the minimum for 80% power. The opening campaign used eight preparations with that correction. Its exact power is **85.9%**. Keep those eight preparations fixed while changing the number of calculation steps.

<details class="theory-proof">
<summary>Show full derivation · From the upper tail to the first feasible integer</summary>

<a id="theory-9.8.4-p3"></a>
Under the reference, subtracting $\mu_0$ and dividing by $s$ puts the cutoff at the 95th percentile. Under the alternative the mean is $\mu_0+\delta$, so the same cutoff lies at $z_{0.95}-\delta/s$ in standard units. The fraction above it gives [Equation 9.8.4.1](#theory-9.8.4-eq1) by normal symmetry. For 80% power we need $\delta/s-z_{0.95}\ge z_{0.80}$. Thus

<a id="theory-9.8.4-eq2" tabindex="-1"></a>
[Equation 9.8.4.2](#theory-9.8.4-eq2)

$$
\begin{aligned}
s_{\max}&=\frac{\delta}{z_{0.95}+z_{0.80}}\approx0.04022,\\
n&\ge\frac{2\sigma_e^2}{s_{\max}^2-2\sigma_b^2}.
\end{aligned}
$$

<a id="theory-9.8.4-p4"></a>
Use the second line only when the denominator is positive. Otherwise, with nonzero readout noise, no finite number of preparations suffices. At drift 0.015 the right side is about 6.17. Round up. With zero separation and identical error laws the two distributions coincide and any 5% rule rejects both equally often.

</details>

<a id="theory-9.8.4-p5"></a>
The power and false-alarm rates above average over **new campaigns**, each with a new pair of offsets. On a particular day a positive differential drift moves both models’ readings closer to rejection. An unknown fixed offset and a physical shift enter the observations in exactly the same way. A separate reference measurement is then essential. As with [variation between repeated records](receptor-models.md#theory-9.4.3-p3), decide which conditions change each time you repeat the experiment.

<a id="theory-9.8.5"></a>
## 9.8.5 How fine a time step do we need?

<a id="theory-9.8.5-p1"></a>
For the eight corrected runs, both analysts add $z_{0.95}s\approx0.06044$ to their predicted reference. The exact cutoff is 0.26044 and the two-step cutoff is 0.32750. **Only the exact cutoff falls below 0.280.** The reference error alone exceeds the allowance for random scatter. Use the full normal quantile and round only once. The two-step cutoff is approximately 0.32749857, which rounds to 0.327 in the opening.

<a id="theory-9.8.5-p10"></a>
What if we obtained 0.280 under the **uncorrected** design instead? At a drift standard deviation of 0.060 per channel the exact cutoff would be 0.348 and the two-step cutoff 0.415. Both analysts would leave the comparison unresolved.

<a id="theory-9.8.5-p2"></a>
Now repeat the eight-run campaign many times, each time with a fresh corrected calibration shared by all eight runs. Use the corrected two-step cutoff (about 0.32750) for both predictions. Generate readings around the computed alternative mean of 0.4153 and **99.16%** of campaigns clear it. Generate them around the exact alternative mean of 0.3000 and only **22.71%** clear it. How quickly do those rates approach each other as the step shrinks?

<a id="theory-9.8.5-fig1"></a>
![With two steps the calculation forecasts 99.2 percent power, yet only 22.7 percent of exact alternative campaigns clear its cutoff. As the step count doubles both approach 85.9 percent.](../../images/numerical-error-uncertainty-design/power.svg)

**Figure 9.8.5.1.** Each pair of points uses the same computed cutoff. **Forecast power** uses the computed alternative. **Exact alternative detected** uses exponential survival. Both use eight preparations with campaign standard error $s=0.03674$ (rounded). The dotted line uses exact survival and the exact cutoff.

<a id="theory-9.8.5-p3"></a>
Among the step counts below, when does 0.280 first clear the cutoff? When does detection under the exact alternative first reach 80%?

| Steps | Cutoff | Forecast power | Exact reference rejected | Exact alternative detected |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.32750 | 99.16% | 0.026% | 22.71% |
| 4 | 0.28907 | 94.58% | 0.767% | 61.70% |
| 8 | 0.27378 | 90.62% | 2.232% | 76.23% |
| 16 | 0.26689 | 88.34% | 3.434% | 81.62% |
| 32 | 0.26361 | 87.14% | 4.170% | 83.90% |
| 64 | 0.26201 | 86.54% | 4.573% | 84.94% |
| Exact | 0.26044 | 85.92% | 5.000% | 85.92% |

<a id="theory-9.8.5-p4"></a>
Among these choices, **eight steps** first recover rejection at 0.280. Only 76.23% of exact alternative campaigns clear that cutoff. **Sixteen steps** first meet the 80% target on this doubling grid. These are the first successes tested, unlike the minimum of seven independent preparations. At a reading of 0.270, the first crossing on this grid moves to sixteen steps. Neither power curve changes.

<a id="theory-9.8.5-p11"></a>
Here the faster channel enters with a plus sign. Euler overstates its loss more, raising the cutoff and suppressing false alarms. If the **subtracted** channel decays faster, the computed reference falls too low. The same upper-tail rule then rejects more than 5% of exact reference campaigns. Adding the numerical bias in quadrature to random uncertainty would hide this direction.

<details class="theory-proof">
<summary>Show full derivation · One cutoff, three generating means</summary>

<a id="theory-9.8.5-p5"></a>
Let $\mu_{0,M}$ and $\mu_{1,M}$ be the two computed differences, with subscripts 0 and 1 for reference and alternative. At the computed cutoff $c_M$, any Gaussian mean $\mu$ with the same standard error gives

<a id="theory-9.8.5-eq1" tabindex="-1"></a>
[Equation 9.8.5.1](#theory-9.8.5-eq1)

$$
\begin{aligned}
c_M&=\mu_{0,M}+z_{0.95}s,\\
\Pr(\bar D>c_M)&=\Phi((\mu-c_M)/s).
\end{aligned}
$$

<a id="theory-9.8.5-p6"></a>
Use $\mu_{1,M}$ for the forecast, 0.20 for exact false alarms and 0.30 for exact detection. At two steps the computed reference rises by 0.0671 while the computed gap rises by 0.0482. Replacing the generating mean with $\mu_{0,M}$ would always give 5% false alarms by construction. That calculation cannot expose the error.

</details>

<a id="theory-9.8.5-p7"></a>
Return to the case where the 3 nm tracer disappears faster. Reproduce both curves at all six step counts with Python’s standard library. At each fixed cutoff, which generating mean changes between forecast and detection?

```python
from math import log1p, sqrt
from statistics import NormalDist

normal = NormalDist()
standard_error = sqrt(2 * 0.015**2 + 2 * 0.060**2 / 8)

def contrast(small_loss, steps):
    return steps * (log1p(-0.40 / steps) - log1p(-small_loss / steps))

for steps in (2, 4, 8, 16, 32, 64):
    cutoff = contrast(0.60, steps) + normal.inv_cdf(0.95) * standard_error
    forecast = normal.cdf((contrast(0.70, steps) - cutoff) / standard_error)
    detection = normal.cdf((0.30 - cutoff) / standard_error)
    print(steps, round(cutoff, 5), round(forecast, 4), round(detection, 4))
```

<a id="theory-9.8.5-p8"></a>
At two steps the cutoff prints as 0.3275. The last two outputs are fractions. Forecast power of 0.9916 means 99.16%, while detection of 0.2271 means 22.71%. Use unrounded values for decisions.

<a id="theory-9.8.5-p12"></a>
This exercise tests a time discretization of capture. For a [size grid](../dynamics/general-dynamic-equation.md#theory-5.3.3), refine the bin edges separately while keeping the detector’s physical window fixed. Sum the bin numbers weighted by detector response. Check positivity and conserved material as well as the two channel predictions. Repeat any fitting at each resolution. [Compensating errors](transport-models.md#theory-9.3.3-p17) can leave a difference nearly unchanged. Without an exact solution, a small change on one refinement alone supplies no error bound.

<a id="theory-9.8.5-p9"></a>
What does 0.280 tell us under the corrected calibration? The estimated increase over the exact reference is $0.280-0.200=0.080$. Under the assumed Gaussian campaign law, the two-sided 95% interval is $0.080\pm z_{0.975}s$, or **0.008 to 0.152** after rounding. The one-sided 95% lower bound is $0.080-z_{0.95}s\approx0.0196$. The multipliers are approximately 1.960 and 1.645, respectively. Both results support a positive shift. Neither establishes an increase of at least 0.10. That was the effect used to plan the experiment.

<a id="theory-9.8.5-p13"></a>
The chamber result supports an increase. Which mechanism produced it? What new reading could separate two explanations that fit the same observation?

<a id="theory-9.8.6"></a>
## 9.8.6 When would you change the measurement?

<a id="theory-9.8.6-p1"></a>
**Cloud condensation nuclei.** Two synthetic particle populations give the same activated count at one supersaturation. One includes particles that never activate over the settings tested. Predict a [setting withheld from the fit](../measurements/ccn-counters.md#theory-10.20.2-p23) and the counts separate. Now change the competing explanation. A [common error in the supersaturation scale](../measurements/ccn-counters.md#theory-10.20.2-p19) can look like a change in how readily the particles take up water across almost the entire scan. Check the scale against an independent standard before collecting more points on that curve.

<a id="theory-9.8.6-p2"></a>
**Optical extinction.** First ask whether the predicted light loss changes when you [integrate across finer slices of each size bin](../optics/population-extinction.md#theory-8.3.2-p8). Then ask what air reached the instruments. Suppose an inlet removes the same fraction of every size before the flow splits. Both a prediction based on the sampled size distribution and a direct extinction reading can fall by the same factor. Their ratio stays unchanged. This [shared sampling error](../measurements/field-closure.md#theory-10.5.2-p4) is a hypothetical failure. Test transmission upstream and downstream. Finer slices cannot recover missing particles.

<a id="theory-9.8.6-p3"></a>
The chamber calculation assumed high counts, positive endpoint readings and known errors. With [few counts](../measurements/condensation-counters.md#theory-10.6.2), model arrivals and the exposure windows directly. A zero count has no finite log loss. If fitting uncertain inputs or searching over settings, repeat the entire selection and fit under both candidates. [Calibrate the rule and test it on fresh campaigns](../methods/experimental-design.md#calibrate-and-validate-the-decision). Simulating more campaigns sharpens an estimate of power. It never improves the instrument.

<a id="theory-9.8.6-p4"></a>
For the eight preparations in the opening campaign, **eight time steps** first recover rejection at 0.280 on the tested doubling grid. **Sixteen steps** first reach 80% detection on that grid. For the uncorrected design, improve calibration first. More preparations reduce readout noise, but the independent channel drifts leave a [standard error floor of 0.0849](#theory-9.8.3-p2). When pairing removes the signal, [keep the 3 nm loss and compare baths](#theory-9.8.1-p9). As in [attributing a trend](climate-variability.md#theory-9.5.2), evidence against one explanation leaves room for others.

<a id="theory-9.8.6-p5"></a>
What if the sampling line removes a larger fraction of 3 nm particles than of larger ones? Constant transmission at each size cancels in its own end/start ratio, yet the relative abundance of the two sizes reaching the detector changes. [Which particles reach the detector?](../measurements/inlet-sampling.md#theory-10.1) Return to the [Part II index](../parts/weather-climate/subject-index.md) for the processes that shaped them.

[Part II opening and symbols](../parts/weather-climate/index.md)

## Sources

<a id="gum"></a>
[1] Joint Committee for Guides in Metrology (2008). [*Evaluation of measurement data — Guide to the expression of uncertainty in measurement*](https://www.bipm.org/documents/20126/2071204/JCGM_100_2008_E.pdf). JCGM 100:2008, §5.2.2, Eq. 13, p. 21 and F.1.2.1, Note 2, p. 62. Return to [shared calibration](#theory-9.8.3-p2) or [the variance of a difference](#theory-9.8.3-p3).

<a id="np"></a>
[2] J. Neyman and E. S. Pearson (1933). On the problem of the most efficient tests of statistical hypotheses. *Philosophical Transactions of the Royal Society of London A* 231, 289–337. [doi:10.1098/rsta.1933.0009](https://doi.org/10.1098/rsta.1933.0009). Pp. 302–303, Eqs. 33–41. [Return to the upper-tail rule](#theory-9.8.4-p1).
