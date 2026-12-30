---
theorySection: true
theorySymbols:
  σ: local-extinction@theory-10.5.1-p1
  i: bin-index@theory-10.5.1-p1
  N: number-concentration@theory-10.5.1-p1
  D: diameter@theory-10.5.1-p1
  Q: local-extinction-efficiency@theory-10.5.1-p1
  n: local-refractive-index@theory-10.5.1-p1
  λ: local-wavelength@theory-10.5.1-p1
  π: local-circle-constant@theory-10.5.1-p1
  u: local-relative-uncertainty@theory-10.5.1-p5
  k: local-input-number@theory-10.5.1-p5
  a: local-change-of-the-prediction@theory-10.5.1-p5
  P: local-prediction@theory-10.5.2-p3
  M: local-measurement@theory-10.5.2-p3
  T: local-true-value@theory-10.5.2-p3
  s: local-shared-error@theory-10.5.2-p3
  p: local-own-error-of-prediction@theory-10.5.2-p3
  m: local-own-error-of-measurement@theory-10.5.2-p3
  w: local-weight@theory-10.5.2-p7
  x: local-miss@theory-10.5.3-p5
  j: local-channel@theory-10.5.3-p5
  A: local-change-by-the-wrong-input@theory-10.5.3-p5
  B: local-change-by-the-tuned-input@theory-10.5.3-p5
  t: local-step-of-the-tuned-input@theory-10.5.3-p8
description: Predict extinction from measured particles, compare it with a cavity, and learn which errors their agreement can and cannot reveal.
---

# 10.5 Independent tests of field closure

<a id="theory-10.5"></a>
<a id="theory-10.5-fig1"></a>
![Air with many particles has an extinction of 84. It enters one inlet, which stops some of them. Behind it the line splits in two. The predicted and the measured extinction are both 67. They agree with each other, and both are 20% below the air outside.](../../images/field-closure/toc.svg)

<a id="theory-10.5-p1"></a>
Two methods can agree perfectly and both be wrong. In our synthetic case a particle sizer and a chemical analysis predict how strongly the air dims light, 67 per million meters. An optical cavity measures it and finds 67. The air outside has 84. Both instruments breathe through one inlet, and it has lost a fifth of the particles for both. So when is agreement independent evidence? **Agreement tests only the errors that the two estimates do not share, and only those large enough to stand out from the uncertainty of the comparison.**

## Knowledge graph

<a id="theory-10.5-fig2"></a>
<img src="../../images/field-closure/graph.svg" width="400" alt="Concept map, read from top to bottom. Air with an extinction of 84.2 per million meters passes one inlet that loses 20% for both instruments. In Section 10.5.1, number and size, composition and, for humid air, humidity give a prediction. For dry air at 550 nm it is 67.3 ± 13.6%. Number and size give most of the dry error. In Section 10.5.2, a cavity behind the same inlet reads 67.3 ± 5%. Divide the two, and the ratio is 1.00 ± 14.5%. The inlet’s loss has canceled and is not tested. Average them, and the result is 67.3 with an error of 12.3%. The inlet’s 10% is still in it, and the air had 84.2. In Section 10.5.3, a sizer that reads 10% too large shows as 2.2 errors. Tuning the index brings the ratio back to 1.00 and leaves no test. Observations kept aside then differ by less than 1 error for other colors, consistent, 1.4 errors for humid air, a hint, and 2.3 for the filter mass, find the cause. Humid air feels size and hardly the index. The filter mass feels size and ignores the index. One error is one standard deviation. All data are synthetic." />

<a id="theory-10.5-p2"></a>
Start at the top. Extinction, the dimming of light by particles, can be predicted from their number, size, composition and water. The prediction has an error of its own. One error means one standard deviation here, and so does every ± on this page unless a cited paper is named. In the middle, prediction and measurement meet behind one inlet. What the inlet does to both cannot appear in their ratio, and it stays in their average. At the bottom is a second way to lose the test. If you adjust the prediction until it fits, the fit is guaranteed, and only an observation you kept aside can still object.

<a id="theory-10.5.1"></a>
## 10.5.1 Prediction from measured size and composition

<a id="theory-10.5.1-p1"></a>
*Closure* means predicting a quantity from some measurements and comparing it with a measurement of the quantity itself. We predict the extinction $\sigma$. A sizer sorts the particles into bins, numbered $i$, and reports $N_i$ particles per volume of air with the diameter $D_i$. Each particle blocks light like a disk of area $\pi D_i^2/4$, multiplied by its [extinction efficiency](../optics/cross-sections.md#theory-8.1) $Q$. Mie theory gives $Q$ for a uniform sphere from the diameter, the wavelength $\lambda$ and the refractive index $n$, which says how strongly the material bends light. [Add up the particles](../optics/population-extinction.md#theory-8.3.2-eq1):

<a id="theory-10.5.1-eq1"></a>
[Equation 10.5.1.1](#theory-10.5.1-eq1)

$$
\sigma=\sum_i N_i\,\frac{\pi D_i^2}{4}\,Q(D_i,n,\lambda).
$$

<a id="theory-10.5.1-p2"></a>
Our air holds the fine particles of [Section 10.23](nephelometers.md#theory-10.23.1-fig1), and all data here are synthetic. There are 1000 per cm³, with a median diameter of 0.20 µm when dry and a geometric standard deviation, the spread of the sizes, of 1.6. They are ammonium sulfate with a refractive index of 1.53 and absorb no light. Their dry mass is 20.0 µg m⁻³. At 550 nm the sum is 84.2 per million meters (Mm⁻¹). Our sizer sorts particles by how fast they drift in an electric field, so it needs no refractive index.

<a id="theory-10.5.1-p3"></a>
Humid air needs two more inputs. The number κ says [how much water a particle takes up](nephelometers.md#theory-10.23.2-p4) for its dry volume, and we use 0.53. The relative humidity sets how strongly the air offers that water. At 85% the particles are 1.59 times as wide, the added water lowers their index to 1.38 (mixed as in that section), and the extinction is 255.4 Mm⁻¹.

### Which input matters most?

<a id="theory-10.5.1-p4"></a>
Every input is measured, so every input has an error. We chose the errors in the table for this example. To see what each one does, move that input up and down by one error and calculate the sum again. The last two columns give half of the change in the natural logarithm of the prediction. For changes this small it is the same as the change in percent, and we write it that way.

| Input | Value and error | Effect on dry extinction | Effect at 85% humidity |
| --- | --- | ---: | ---: |
| Number, with the sizer’s flow | 1000 ± 50 cm⁻³ | 5.0% | 5.0% |
| Median diameter | 0.200 ± 0.006 µm | 10.5% | 9.4% |
| Spread of the sizes | 1.600 ± 0.016 | 4.9% | 3.8% |
| Refractive index, from composition | 1.53 ± 0.02 | 5.1% | 1.3% |
| κ, from composition | 0.53 ± 0.05 | none | 6.4% |
| Relative humidity | 85 ± 2 points | none | 10.7% |
| All together | | **13.6%** | **16.8%** |

<a id="theory-10.5.1-p5"></a>
The last row assumes that the inputs err independently of each other. Let $a_k$ be the effect of input number $k$ from the table, and $u_P$ the relative error of the prediction. For small errors the squares add,

<a id="theory-10.5.1-eq2"></a>
[Equation 10.5.1.2](#theory-10.5.1-eq2)

$$
u_P^2=\sum_k a_k^2 .
$$

<a id="theory-10.5.1-p6"></a>
Dry, that is 5.0² + 10.5² + 4.9² + 5.1² = 185, and its square root is 13.6. **The diameter dominates.** An error of 3% in diameter grows to 10.5%, because the area rises with the square of the diameter and, for most of these particles, $Q$ rises as well. The other three add about 5% each. In humid air the humidity reading weighs as much as the diameter. The index hardly counts there, because the particles are then mostly water.

<a id="theory-10.5.1-p7"></a>
Some inputs act more than once. An optical sizer, unlike ours, infers each diameter from scattered light, so it needs a refractive index too. In one aircraft study off New England, only the index used for the sizing was changed. Calculated scattering at 550 nm moved from 41% below the measurement on average to 7% above it [[1]](#kassianov "Kassianov et al. (2015) · p. 1086, Table 2 · Mean observed scattering 14.85, calculated 8.80 with the original sizing and 15.89 with the adjusted index, at 0.55 µm. Ratios calculated by us."). In such a prediction, errors in size and index are not independent, and the squares alone do not give the total.

<a id="theory-10.5.2"></a>
## 10.5.2 Shared errors and independent observations

<a id="theory-10.5.2-p1"></a>
Now measure. A [cavity](cavity-extinction.md#theory-10.25.1) sends light back and forth through the sample and times how fast it fades. It gets extinction without knowing any size or composition. Its scale, the factor common to all its readings, is good to 5%.

<a id="theory-10.5.2-p2"></a>
Sizer and cavity stand behind the same inlet, and this inlet [loses 20% of the particles](inlet-sampling.md#theory-10.1.1) at every size. The sizer counts 800 per cm³ instead of 1000, so the prediction is 67.3 Mm⁻¹. The cavity receives the same 800 and also reads 67.3. The ratio is 1.00. (We let both work perfectly here, so the inlet is the only fault.) A loss that depends on size would pass unseen as well, as long as both instruments receive the same survivors.

### What cancels and what stays

<a id="theory-10.5.2-p3"></a>
Let $T$ be the true extinction of the outside air, $P$ the prediction and $M$ the measurement. We count errors in natural logarithms, because each error here multiplies the result. A small error of 0.05 in the logarithm is 5%. A factor too high and the same factor too low get equal size, which percentages do not give you. Both results share the error $s$, and each has its own, $p$ and $m$. Here $s$ is the departure from the loss you expect. Nobody has corrected for a loss, so we expect none. The three errors average to zero over many such setups and are independent of each other. Then

<a id="theory-10.5.2-eq1"></a>
[Equation 10.5.2.1](#theory-10.5.2-eq1)

$$
\begin{aligned}
\ln P&=\ln T+s+p,\qquad \ln M=\ln T+s+m,\\
\ln\frac{P}{M}&=p-m,\\
\frac{\ln P+\ln M}{2}-\ln T&=s+\frac{p+m}{2}.
\end{aligned}
$$

<a id="theory-10.5.2-p4"></a>
**The shared error is absent from the comparison and whole in the average.** (For results as close as these, the average of the logarithms is the ordinary average.) Write $u_s$, $u_P$ and $u_M$ for the standard deviations of $s$, $p$ and $m$. Then

<a id="theory-10.5.2-eq2"></a>
[Equation 10.5.2.2](#theory-10.5.2-eq2)

$$
u_{\mathrm{ratio}}^2=u_P^2+u_M^2,\qquad
u_{\mathrm{avg}}^2=u_s^2+\frac{u_P^2+u_M^2}{4}.
$$

<a id="theory-10.5.2-p5"></a>
Give the inlet an error of 10%, so that our loss of 20% is unlucky but possible. With 13.6% for the prediction and 5% for the cavity,

| Error of | Correct | Inlet put in the wrong place |
| --- | ---: | ---: |
| The ratio $P/M$ | 14.5% | 20.2%, if counted once for each instrument |
| The average | 12.3% | 7.2%, if left out |

<a id="theory-10.5.2-p6"></a>
Both mistakes have a price. Counting the inlet twice in the ratio makes the test blunt. A prediction 38% too high, which we will meet below, falls from 2.2 errors to 1.6. Leaving the inlet out of the average makes the result look too good. The average is 0.80 of the truth, and $\ln0.80=-0.22$. That is 1.8 errors of 12.3%, unlucky but possible, and 3.1 errors of 7.2%.

<a id="theory-10.5.2-fig1"></a>
<img src="../../images/field-closure/agreement.svg" width="430" alt="Prediction and cavity are both 0.80 of the extinction outside, with errors of 13.6% and 5%. Their average has an error of 7.2% if the inlet is left out and 12.3% with it. The true value lies 3.1 errors from the average without the inlet and 1.8 errors from the average that includes it." />

[Figure 10.5.2.1](#theory-10.5.2-fig1) · Four estimates of one extinction, divided by the true value outside, on a logarithmic axis. Thick bars show one error and thin bars two. The first three bars leave the inlet out, as people do when they judge each instrument by its own errors. Only the last bar includes it.

<details class="theory-proof">
<summary>Show full derivation · No weights can remove a shared error</summary>

<a id="theory-10.5.2-p7"></a>
Equal weights are only one choice. Give the prediction the weight $w$ and the measurement the rest, so that the weights add to one. Insert the first line of [Equation 10.5.2.1](#theory-10.5.2-eq1).

<a id="theory-10.5.2-eq3" tabindex="-1"></a>
[Equation 10.5.2.3](#theory-10.5.2-eq3) · Any average keeps the whole shared error

$$
\begin{aligned}
w\ln P+(1-w)\ln M-\ln T&=s+wp+(1-w)m,\\
u_{\mathrm{avg}}^2&=u_s^2+w^2u_P^2+(1-w)^2u_M^2,\\
w_{\mathrm{best}}&=\frac{u_M^2}{u_P^2+u_M^2}.
\end{aligned}
$$

<a id="theory-10.5.2-p8"></a>
The factor in front of $s$ is $w+(1-w)=1$ for every $w$. Setting the derivative of the second line to zero gives the third, and $u_s$ plays no part in it. Here the best weight on the prediction is 0.12, and the error of that average is 11.0%, still above the inlet’s 10%. Ten cavities behind the same inlet, averaged, would reach $\sqrt{0.10^2+0.05^2/10}=10.1\%$.

<a id="theory-10.5.2-p9"></a>
The cancellation needs the same $s$ in $\ln P$ and $\ln M$. An error that acts with different strength on the two leaves a remainder in the ratio.

</details>

### What do the instruments share?

<a id="theory-10.5.2-p10"></a>
Follow the air from outside to each result and mark the point where the paths split. Everything before the split is shared. Then do the same for the calibrations.

| Item | Shared? |
| --- | --- |
| Losses, drying or dilution before the line splits | Yes |
| Conversion to a [standard volume of air](inlet-sampling.md#theory-10.1.3) with one temperature and pressure | Yes |
| Losses and warming after the split | No |
| Sizer’s flow, counting and sizing | No, unless its counts also set the cavity’s scale |
| Index and κ from composition | No, the cavity does not need them |
| Cavity’s scale | No |

### What could the test have caught?

<a id="theory-10.5.2-p11"></a>
Call $\ln(P/M)$ the *miss*, and divide it by its error, 0.145. We use the limits of [Section 10.4](column-representativeness.md#theory-10.4.3-p14). Below one error the two are consistent, from one to two is a hint, and above two errors you look for the cause. The sign does not matter for this. Even without any fault, normally distributed errors go beyond two about once in 20 comparisons.

<a id="theory-10.5.2-p12"></a>
Our miss is zero, which is consistent. But so would be any ratio from 0.87 to 1.16. Always state what the test could have shown. The table changes one thing at a time in the full calculation, until the miss is two errors.

| Fault | Size needed for two errors |
| --- | --- |
| Number or flow of the sizer | 34% too high or 25% too low |
| Diameter | 8.9% too large or 7.8% too small |
| Refractive index | 0.14 too high or 0.10 too low |
| Dust that reaches the cavity and is too large for the sizer | about 100 µg m⁻³, five times the fine mass |

<a id="theory-10.5.2-p13"></a>
The dust has a median diameter by number of 2 µm, a spread of 1.8, a density of 2.6 g cm⁻³ and the index 1.53. It dims light by only 0.28 m² per gram, against 4.2 for our fine particles. So this test says little about coarse dust. It is nearly blind to absorption too. Give the particles an imaginary index of 0.02, and extinction rises by only 0.6%, because the light they absorb is mostly light they no longer scatter.

<a id="theory-10.5.2-p14"></a>
Even faults of this size are not caught for sure. If the real miss is exactly two errors, the other errors push the observed one below two half of the time. For a chance of four in five it must be 2.8 errors, a ratio of 1.5.

<a id="theory-10.5.2-p15"></a>
A real case shows the same width. On flights over the southeastern United States a sizer, a mass spectrometer and a cavity sampled behind one impactor, a device that removes large particles [[2]](#brock "Brock et al. (2016) · p. 4989 · Instruments downstream of an impactor with 50% efficiency at 1.0 µm aerodynamic diameter."). The authors give ±34% for the predicted extinction and ±5% for the dry measurement. The two agreed within the combined uncertainty on seven flights [[2]](#brock "Brock et al. (2016) · pp. 4990 and 4994 · Prediction ±34% from Monte Carlo draws, dry measurement ±5% for 1 s, and agreement within the combined experimental uncertainty."). The paper does not say whether ± means one standard deviation or two. Either way, two errors are at least 34%, so a prediction a quarter too low, a miss of −0.29, would have passed. We use only the dry channel. In humid air the authors had chosen κ of the organic part to match the measured growth, so that agreement was partly built in [[2]](#brock "Brock et al. (2016) · p. 4993 · Kappa of organic aerosol set to 0.05 to achieve consistency with the observed f(RH).").

<a id="theory-10.5.2-p16"></a>
Can you wait and average? Only what changes from hour to hour shrinks, and [neighboring hours count for less than their number](sensor-calibration.md#theory-10.35.2-eq6). The errors in our table belong to calibrations and stay. A study of calculated aerosol optics found the same. Its uncertainties would appear as a “constant or slowly changing bias rather than high frequency noise” [[3]](#telg "Telg et al. (2023) · p. 603 · Most propagated uncertainties vary slowly in time.").

<a id="theory-10.5.3"></a>
## 10.5.3 Shared calibration and circular comparisons

<a id="theory-10.5.3-p1"></a>
Leave the inlet as it is, since it cancels in every ratio from here on. To keep the numbers simple, we give all values for the air before the inlet. Now add a second fault that the instruments do not share. The sizer has been set up wrongly and reads every diameter 10% too large. That is more than three times its stated error. The prediction rises by 38%. The miss is 0.32, or 2.2 errors. The test tells you to look for the cause, as it should.

<a id="theory-10.5.3-p2"></a>
Suppose you blame the refractive index, which came from the chemical analysis. You lower it until the prediction fits the cavity. At 1.418 the ratio is 1.00. The mistake in the diameters is still there, and the index now hides it. One input was free and one observation was used to set it. Nothing is left over to test. **In general, subtract the number of tuned inputs from the number of independent observations. What remains is the largest number of tests you can have.** Compare two other choices of what to fit, [the index in a sizing comparison](electrical-and-optical-sizing.md#theory-10.2.4-p8) and [the contributions to a mass budget](mass-closure.md#theory-10.3.2-p22).

### Keep an observation aside

<a id="theory-10.5.3-p3"></a>
To test the tuned prediction, use an observation that had no part in the tuning. Call each kind of observation a *channel*. We keep four aside. Two are other colors in the same cavity, 450 and 700 nm. The third is the cavity at 85% humidity. For these three we allow 4% for errors that differ between the channels, next to the shared scale. The fourth is the dry mass on a filter behind the same inlet, good to 5%. The sizer’s number, diameters and spread, with a density of 1.77 g cm⁻³ ± 3%, predict that mass. In a chamber the same choice arises when deciding [which run to reserve for a test](../climate/chamber-budgets.md#theory-9.6.3-p1).

| Kept aside | Miss before tuning (in errors) | Miss after tuning ± error (in errors) | Verdict after tuning |
| --- | ---: | ---: | --- |
| 450 nm, dry | 0.29 (2.1) | 0.028 ± 0.044 (0.6) | Consistent |
| 700 nm, dry | 0.37 (2.2) | −0.021 ± 0.043 (−0.5) | Consistent |
| 550 nm, 85% humidity | 0.29 (1.6) | 0.22 ± 0.16 (1.4) | A hint |
| Filter mass | 0.29 (2.3) | 0.29 ± 0.13 (2.3) | Find the cause |

<a id="theory-10.5.3-p4"></a>
Here the other colors see almost nothing. Their errors are small after tuning, because most of the remaining errors move all dry colors together, and tuning has removed that common part. What is left is mainly our 4% between channels. A cavity whose colors agree to 1% would turn both into hints. The filter still objects as loudly as before. (The misses before tuning are not four separate discoveries. All come from the same sizer.) What makes the difference is how each channel responds to the two inputs.

<a id="theory-10.5.3-fig1"></a>
<img src="../../images/field-closure/withheld.svg" width="430" alt="Miss divided by its error for a sizer that reads 10% too large. Before tuning every channel lies between 1.6 and 2.3. With the index tuned at 550 nm dry, the misses are 0.6 at 450 nm, minus 0.5 at 700 nm, 1.4 in humid air and 2.3 for the filter mass, which has not changed. With the number tuned instead, all lie between minus 0.8 and 0.9." />

[Figure 10.5.3.1](#theory-10.5.3-fig1) · The same 10% sizing fault, seen by each channel before and after tuning at 550 nm dry. Gray bands mark one and two errors. Above, the index was tuned. Below, the number was tuned instead, and no channel objects any more.

### Choose a channel that responds differently

<a id="theory-10.5.3-p5"></a>
Number the channels with $j$, and let 0 be the one used for tuning. Let $A_j$ be the change that the fault causes in the logarithm of channel $j$. Let $B_j$ be the change that one step of the tuned input causes there. Tuning takes as many steps as it needs to cancel $A_0$, and each step also moves the other channels. For small changes the miss that remains is

<a id="theory-10.5.3-eq1"></a>
[Equation 10.5.3.1](#theory-10.5.3-eq1)

$$
x_j=A_j-A_0\,\frac{B_j}{B_0}.
$$

<a id="theory-10.5.3-p6"></a>
The program near the end prints the effect of one error of each input on each channel, and the table below takes its numbers from there. An error of 3% in diameter fits 3.2 times into our fault, since $\ln1.10=0.095$. One step of the index is 0.02.

| Channel | $A_j$, diameters 10% too large | $B_j$, one step of the index | Miss by the equation | Full calculation |
| --- | ---: | ---: | ---: | ---: |
| 550 nm, dry | 0.33 | 0.051 | 0 | 0 |
| 450 nm, dry | 0.30 | 0.041 | 0.03 | 0.028 |
| 700 nm, dry | 0.37 | 0.061 | −0.02 | −0.021 |
| 550 nm, 85% humidity | 0.30 | 0.013 | 0.21 | 0.22 |
| Filter mass | 0.29 | 0 | 0.29 | 0.29 |

<a id="theory-10.5.3-p7"></a>
In the humid row, for example, 0.30 − 0.33 × 0.013/0.051 = 0.21. Size and index change all dry colors in nearly the same proportion, so tuning one hides the other. The mass does not depend on the index at all, and the whole fault stays visible. It shows that something is wrong, and not what. A wrong count would leave a large miss in the mass as well. **Keep aside a channel that ignores the input you tuned and feels the others.**

<details class="theory-proof">
<summary>Show full derivation · Why tuning hides a fault in similar channels</summary>

<a id="theory-10.5.3-p8"></a>
Move the tuned input by $t$ steps. Changes small enough to add give the misses in channel 0 and in channel $j$. Choose $t$ so that the first is zero, then insert it in the second.

<a id="theory-10.5.3-eq2" tabindex="-1"></a>
[Equation 10.5.3.2](#theory-10.5.3-eq2) · The tuned step travels to every channel

$$
\begin{aligned}
x_0&=A_0+tB_0=0\quad\Rightarrow\quad t=-\frac{A_0}{B_0},\\
x_j&=A_j+tB_j=A_j-A_0\,\frac{B_j}{B_0}.
\end{aligned}
$$

<a id="theory-10.5.3-p9"></a>
The miss is zero, as long as the changes are small, when $A_j/B_j=A_0/B_0$, that is, when fault and tuned input change the two channels in the same proportion. The error of every other input, and of the cavity’s scale, passes through the tuning by the same rule. The program applies it to each and then adds the squares. For 450 nm the error falls from 0.136 to 0.044 in this way, and for humid air only from 0.18 to 0.16.

</details>

### Another knob, another blind spot

<a id="theory-10.5.3-p10"></a>
Is the filter always the best witness? Tune the number instead of the index. At 723 particles per cm³ instead of 1000 the ratio is 1.00 again. Now every channel follows, because all of them rise in proportion to number and with about the third to fourth power of diameter. The filter misses by −0.039 ± 0.094, and the colors and the humid channel stay below one error as well.

<a id="theory-10.5.3-p11"></a>
The evidence has moved into the tuned value. The sizer counted 1000, and $\ln(1000/723)=0.32$ is the miss before tuning. Judge it by the same error as before, 0.145, and you get the same 2.2 errors. The tuned index works alike. It lies more than five times 0.02 below 1.53, which looks alarming. But it has also absorbed the errors of number, size and cavity, and with those counted it is the first test again. So publish the tuned value beside the independent one, and a reader can recover that test. It is no second one.

<a id="theory-10.5.3-p12"></a>
A better check goes straight to the suspect. Send spheres of known size, good to 1%, through the sizer. With the sizer’s own 3% the comparison has an error of 3.2%, and our fault stands out by three errors. **Test the input you doubt directly if you can.**

### Agreement in a forest

<a id="theory-10.5.3-p13"></a>
In the summer of 2013 a group in a Finnish forest calculated the scattering of dry particles from their size distribution. (Scattering is all of the extinction if nothing absorbs.) They had fitted the refractive index to a nephelometer, an instrument that measures scattered light, in the same cottage. The two showed “almost perfect agreement”, which the authors call reasonable, “since the same measurement was used” for the fit. A second nephelometer in a container 30 m away had no part in the fit. Against that one the prediction was 8 to 30% too low on average [[4]](#zieger "Zieger et al. (2015) · p. 7260 and Fig. 9a · Fitted index, agreement with the fitted nephelometer, and underestimate against the container nephelometer. The 30 m are on p. 7248.").

<a id="theory-10.5.3-p14"></a>
The authors conclude that the sizer and the first nephelometer “were affected by the same loss effect”. An index taken from ammonium sulfate gave almost the same result, so the shared loss mattered more than the fit. A small part of the gap may be the calibration of the second instrument. In the ratio of humid to dry scattering the gap canceled, and the calculated ratio lay within the measured range [[4]](#zieger "Zieger et al. (2015) · p. 7260 and Fig. 9a · Same loss effect, same result with the index of ammonium sulfate, and cancellation in the scattering enhancement."). Where the particles were lost is not proven. The authors suspect the trees [[4]](#zieger "Zieger et al. (2015) · p. 7261 · Losses in the canopy suggested, losses in inlet and tubing called rather unlikely."). It took an instrument in another place to show that something was missing.

<a id="theory-10.5.3-p15"></a>
A remote instrument can be a stronger witness, because it needs no inlet. Over California and Texas, the index and the water uptake were tuned to instruments on an aircraft, and a [high-spectral-resolution lidar](raman-hsrl-lidar.md#theory-10.28.1) on another aircraft was kept aside. Where the lidar gives 100 Mm⁻¹ at 532 nm, the fitted lines put the prediction at 74 in California and 71 in Texas [[5]](#sawamura "Sawamura et al. (2017) · p. 7238, Table 1, and pp. 7233–7234 · Prediction from the fitted lines y = 0.94x − 20.4 and y = 0.67x + 4.1, evaluated by us at x = 100. Index and growth tuned on the aircraft."). The authors point to large particles that the inlet or the sizer missed. The aircraft were up to 10 km and 30 minutes apart, so different air adds an error of its own [[5]](#sawamura "Sawamura et al. (2017) · p. 7232 · Matching within 10 km and 30 min. P. 7238 and the conclusions name coarse particles as the likely cause.").

### Circles that are easy to miss

<a id="theory-10.5.3-p16"></a>
A comparison is circular if the same measurement enters on both sides. The circle may close far from your own work, inside a data product. In one product of the U.S. ARM program, long gaps in optical depth are filled by a fit that uses surface scattering and humidity [[6]](#arm "Flynn et al. (2012) · p. 2 · Gaps predicted by a multivariate regression with surface RH, surface total scattering and boundary-layer RH."). A filled value cannot test surface scattering. A measured one can.

| Comparison | What enters twice | What would break the circle |
| --- | --- | --- |
| Lidar column against a photometer, after [tuning the lidar ratio](column-representativeness.md#theory-10.4.2-p17) to it | The photometer | A lidar that needs no ratio, or extinction at the ground |
| Absorption against extinction minus scattering, with a [scale set by that difference](cavity-extinction.md#theory-10.25.2-p17) | The extinction cell and the nephelometer | A scale set with an absorbing gas |
| Filled optical depth against surface scattering | Surface scattering | Only the measured optical depths |
| Droplet counts against counts predicted with a κ that was taken from them | The droplet counts | κ from composition |

<a id="theory-10.5.3-p17"></a>
A tuned value can also warn you. In laboratory smoke, one size distribution had missed part of the mass. The fit made up for it with a refractive index of about 1.6 [[7]](#mack "Mack et al. (2010) · p. 9023 · Missing mass forced the retrieval to a large real refractive index of about 1.6."). You see that this is odd only if you know the index from elsewhere.

### Calculate the case yourself

<a id="theory-10.5.3-p18"></a>
The program predicts all five channels, moves each input by one error, adds the fault in diameter, tunes one input and lists the misses. The inlet is left out, because it cancels in every ratio. Particula supplies the water uptake and the Mie calculation, and the rest is numpy.

```python
import numpy as np
from particula import optics
from particula.optics.humidity import hydrate_index, subsaturated_growth

# Nephelometer fine mode and the standard deviation of each input.
names = ("number", "median", "spread", "index", "kappa", "humidity")
truth = dict(zip(names, (1000, 0.20, 1.6, 1.53, 0.53, 0.85)))
error = dict(zip(names, (50, 0.006, 0.016, 0.02, 0.05, 0.02)))
steps = np.linspace(-5, 6, 400)
share = np.exp(-(steps**2) / 2) / np.exp(-(steps**2) / 2).sum()


def predict(channel, **changed):
    """Extinction in Mm⁻¹, or dry mass in µg m⁻³, from the inputs."""
    x = {**truth, **changed}
    number = x["number"] * 1e6 * share  # m⁻³
    diameter = x["median"] * 1e-6 * x["spread"] ** steps  # m
    if channel == "mass":
        return 1770 * np.sum(number * np.pi / 6 * diameter**3) * 1e9
    wavelength, wet = channel
    rh = x["humidity"] if wet else 0.0
    radius, water = subsaturated_growth(diameter / 2, rh, x["kappa"], 0.0)
    index = hydrate_index(x["index"], 1.333, water)
    efficiency = optics.get_mie_efficiencies(radius, wavelength * 1e-9, index)
    areas = optics.get_cross_sections(efficiency, radius).extinction  # m²
    return np.sum(number * areas) * 1e6


def shifts(channel):
    """Change of ln(prediction) for one standard deviation of each input."""
    pairs = [
        [predict(channel, **{k: truth[k] + sign * error[k]}) for sign in (1, -1)]
        for k in names
    ]
    return np.array([np.log(up / down) / 2 for up, down in pairs])


channels = {  # wavelength in nm, humid air or not
    "550 nm dry": (550, False),
    "450 nm dry": (450, False),
    "700 nm dry": (700, False),
    "550 nm humid": (550, True),
    "filter mass": "mass",
}
print("one standard deviation of", ", ".join(names))
for name, channel in channels.items():
    moves = shifts(channel)
    print(f"{name}: {predict(channel):.1f} ± {np.linalg.norm(moves):.1%} from", end=" ")
    print(", ".join(f"{move:.1%}" for move in moves))
tested = channels["550 nm dry"]
cavity, inlet = 0.05, 0.10  # scale error of the cavity, shared error of the inlet
own = np.hypot(np.linalg.norm(shifts(tested)), cavity)
print(f"ratio ± {own:.1%}, average ± {np.hypot(own / 2, inlet):.1%}")

# The sizer reads every diameter too large. Tune one input until 550 nm dry agrees.
fault = 1.10
knob, low, high = "index", 1.30, 1.80
large = fault * truth["median"]
for _ in range(40):
    middle = (low + high) / 2
    if predict(tested, median=large, **{knob: middle}) > predict(tested):
        high = middle
    else:
        low = middle
print(f"tuned {knob}: {middle:.4g}")

turn = names.index(knob)
for name, channel in channels.items():
    scale = 0.0 if channel == "mass" else cavity  # one scale for all colors
    extra = 0.0 if channel == tested else 0.04  # between the channels of the cavity
    if channel == "mass":
        extra = np.hypot(0.05, 0.03)  # filter, density
    follow = shifts(channel)[turn] / shifts(tested)[turn]  # what the tuning passes on
    left = shifts(channel) - follow * shifts(tested)
    before = np.sqrt(np.sum(shifts(channel) ** 2) + scale**2 + extra**2)
    after = np.sqrt(np.sum(left**2) + (scale - follow * cavity) ** 2 + extra**2)
    raw = np.log(predict(channel, median=large) / predict(channel))
    tuned = np.log(predict(channel, median=large, **{knob: middle}) / predict(channel))
    line = f"{name}: miss {raw:+.3f} ± {before:.3f}, {raw / before:+.1f} errors"
    if channel != tested:
        line += f"; tuned {tuned:+.3f} ± {after:.3f}, {tuned / after:+.1f} errors"
    print(line)
```

```text
one standard deviation of number, median, spread, index, kappa, humidity
550 nm dry: 84.2 ± 13.6% from 5.0%, 10.5%, 4.9%, 5.1%, 0.0%, 0.0%
450 nm dry: 109.4 ± 12.0% from 5.0%, 9.4%, 3.7%, 4.1%, 0.0%, 0.0%
700 nm dry: 55.7 ± 15.6% from 5.0%, 11.8%, 6.4%, 6.1%, 0.0%, 0.0%
550 nm humid: 255.4 ± 16.8% from 5.0%, 9.4%, 3.8%, 1.3%, 6.4%, 10.7%
filter mass: 20.0 ± 11.1% from 5.0%, 9.0%, 4.2%, 0.0%, 0.0%, 0.0%
ratio ± 14.5%, average ± 12.3%
tuned index: 1.418
550 nm dry: miss +0.324 ± 0.145, +2.2 errors
450 nm dry: miss +0.289 ± 0.136, +2.1 errors; tuned +0.028 ± 0.044, +0.6 errors
700 nm dry: miss +0.366 ± 0.168, +2.2 errors; tuned -0.021 ± 0.043, -0.5 errors
550 nm humid: miss +0.290 ± 0.180, +1.6 errors; tuned +0.216 ± 0.157, +1.4 errors
filter mass: miss +0.286 ± 0.126, +2.3 errors; tuned +0.286 ± 0.126, +2.3 errors
```

<a id="theory-10.5.3-p19"></a>
Before you change anything, predict what happens if you tune the number instead. Then set `knob, low, high = "number", 500, 1500` and run it again. The tuned number is 723, and the four misses after tuning become −0.036, 0.041, −0.034 and −0.039, all below one error. Set `fault` to 0.90 for a sizer that reads too small, and the signs turn around, with similar sizes.

### Work in this order

1. **Name** the quantity, the wavelength, the humidity and the size range, and say how large a fault would matter to you.
2. **Trace** the air and the calibrations from the source to both results. List what is shared.
3. **Choose** what to keep aside before you look at any comparison. Take something that ignores the input you may tune and feels the others. If you can, give it its own inlet. The errors of both inlets then belong in the comparison.
4. **Check** the instruments directly: spheres of known size for the sizer, filtered air and then a gas of known extinction for the cavity, and the flows of both.
5. **Predict** with untuned inputs. Vary each input by its error, and add the squares only for errors that are independent.
6. **Compare** prediction and measurement at the same humidity and air volume. Divide the logarithm of their ratio by its error, without the shared part. Report also the fault that would have reached two errors.
7. **Tune** only if you must. Report the tuned value beside its independent estimate, and judge the two by the full error of the untuned test. Count what is left to test.
8. **Test** the tuned prediction once on what you kept aside. Calculate its error again, because tuning has changed it. If you then change the prediction, that observation is used up and you need a new one. Give any average the shared error in full.

### What did you observe?

| What you observed | What it establishes | What is still open |
| --- | --- | --- |
| Untuned prediction and measurement within one error | No separate fault stood out at this precision | Shared faults, faults below about two errors, and faults that cancel |
| Any miss between one and two errors, either way | A hint | Whether it repeats with the calibrations checked |
| More than two errors apart, either way | Probably a separate fault, or an error larger than stated | Which input it is. The shared part is still untested |
| Agreement after tuning on the same data | Nothing about the inputs. Some value of the tuned one makes them match | The tuned value and every other input |
| A channel kept aside is within one error after tuning | Faults to which this channel responds differently are limited in size | Shared faults, and faults that change both channels in the same proportion as the tuned input |
| A channel kept aside disagrees by more than two errors | Probably a fault that the tuning did not hide | Whether it is an input, a missing kind of particle, a loss shared by the first two, or the instrument you kept aside |
| Two instruments with separate inlets agree | No large fault in either inlet stood out | Faults that both inlets have alike |

### Check your understanding

1. Dust joins the air, 20 µg m⁻³ of the kind described above. It reaches the cavity and the filter, but the sizer cannot see it. Leave the inlet out. What do the cavity and the filter say? The fine particles have 20.0 µg m⁻³.
2. You give the sizer its own inlet without losses, and the cavity keeps the old one. What is the ratio now, and what is the verdict? How could the cavity alone find the loss?
3. A colleague averages ten cavities behind one inlet and reports an error of 1.6%, which is 5% divided by the square root of ten. What do you answer?

<details>
<summary>Show the answers</summary>

1. The dust adds 20 × 0.28 = 5.5 Mm⁻¹ (with 0.275 before rounding). The ratio is 84.2/89.7 = 0.94, a miss of −0.06 or 0.4 errors. Extinction passes with half of the mass missing. The filter finds 40 µg m⁻³ where the sizer predicts 20. The miss is $\ln0.5=-0.69$, more than five errors of 0.126.
2. It is 84.2/67.3 = 1.25. The loss has moved from the shared part into the comparison, and so has the error of the old inlet. The error is now $\sqrt{0.145^2+0.10^2}=0.176$, and the miss of 0.22 is 1.3 errors, a hint. Switch the cavity between the two inlets, and its scale cancels. If a single reading repeats to 3%, the ratio of the two is good to 4.2%, and the miss of 0.22 is more than five errors.
3. The error of ten cavities is 1.6% only for the air behind the inlet. For the air outside, the inlet’s 10% stays, and the total is 10.1%.

</details>

### When is agreement independent evidence?

> When the two estimates could have disagreed. Agreement speaks only about errors they do not share, and only about those above roughly twice the error of the comparison. Shared errors stay in the average, however many instruments you add. Tuning uses up the observation it fits. So trace what is shared, keep something aside that responds differently, and say how large a fault you would have seen.

<a id="theory-10.5.3-p20"></a>
Know the limits of our numbers. The particles, all errors, the inlet’s loss and the 10% sizing fault are chosen. The algebra of shared errors holds beyond them. The ranking of the inputs and of the withheld channels does not. Give the particles a median diameter of 0.40 µm, still good to 3%, and after tuning the other colors miss by 0.10 and −0.12. Both are just above one error, so they then give a hint. Real particles may also be irregular, mixed or partly absorbing. We found no published study that lists every shared input and also gives the smallest fault it could have seen.

<a id="theory-10.5.3-p21"></a>
This chapter took instruments out of the laboratory. A [moving platform](mobile-profiles.md) mixes height with time, a [flux tower](turbulent-fluxes.md) must catch the fast eddies, a [calibration](sensor-calibration.md) may not travel, and a [column](column-representativeness.md) hides the order of its layers. In each case one more record that could have disagreed told more than another repeat of the first. The next time two of your results agree, ask first what would have made them differ. Take that test to the ocean in Part V. If two cameras agree on the [area of white water](../marine/wave-breaking.md#theory-11.1-p1), do they count only breaking waves? Return to the [Part IV reading routes](../parts/observations-remote-sensing/index.md) or the [Part IV index](../parts/observations-remote-sensing/subject-index.md).

## Sources

<a id="kassianov"></a>
[1] E. Kassianov, L. K. Berg, M. Pekour, J. Barnard, D. Chand, C. Flynn, M. Ovchinnikov, A. Sedlacek, B. Schmid, J. Shilling, J. Tomlinson and J. Fast (2015). Airborne aerosol in situ measurements during TCAP: a closure study of total scattering. *Atmosphere* 6, 1069–1101. [doi:10.3390/atmos6081069](https://doi.org/10.3390/atmos6081069). P. 1086, Table 2. [Return to the two sizings](#theory-10.5.1-p7).

<a id="brock"></a>
[2] C. A. Brock, N. L. Wagner, B. E. Anderson and coauthors (2016). Aerosol optical properties in the southeastern United States in summer – Part 1: Hygroscopic growth. *Atmospheric Chemistry and Physics* 16, 4987–5007. [doi:10.5194/acp-16-4987-2016](https://doi.org/10.5194/acp-16-4987-2016). Pp. 4989–4990 and 4993–4994. [Return to the flights](#theory-10.5.2-p15).

<a id="telg"></a>
[3] H. Telg, D. R. Collins and A. McComiskey (2023). Aerosol optical properties calculated from size distribution measurements: an uncertainty study. *Aerosol Science and Technology* 57, 597–607. [doi:10.1080/02786826.2023.2202703](https://doi.org/10.1080/02786826.2023.2202703). P. 603. [Return to averaging](#theory-10.5.2-p16).

<a id="zieger"></a>
[4] P. Zieger, P. P. Aalto, V. Aaltonen, M. Äijälä and coauthors (2015). Low hygroscopic scattering enhancement of boreal aerosol and the implications for a columnar optical closure study. *Atmospheric Chemistry and Physics* 15, 7247–7267. [doi:10.5194/acp-15-7247-2015](https://doi.org/10.5194/acp-15-7247-2015). Pp. 7248 and 7260–7261, Fig. 9. Return to [the fitted index](#theory-10.5.3-p13) or [the shared loss](#theory-10.5.3-p14).

<a id="sawamura"></a>
[5] P. Sawamura, R. H. Moore, S. P. Burton, E. Chemyakin, D. Müller, A. Kolgotin, R. A. Ferrare, C. A. Hostetler, L. D. Ziemba, A. J. Beyersdorf and B. E. Anderson (2017). HSRL-2 aerosol optical measurements and microphysical retrievals vs. airborne in situ measurements during DISCOVER-AQ 2013: an intercomparison study. *Atmospheric Chemistry and Physics* 17, 7229–7243. [doi:10.5194/acp-17-7229-2017](https://doi.org/10.5194/acp-17-7229-2017). Pp. 7232–7234 and 7238, Table 1. [Return to the lidar](#theory-10.5.3-p15).

<a id="arm"></a>
[6] C. Flynn, D. Turner, A. Koontz, D. Chand and C. Sivaraman (2012). *Aerosol Best Estimate (AEROSOLBE) Value-Added Product*. DOE/SC-ARM/TR-115. [PDF at ARM](https://www.arm.gov/publications/tech_reports/doe-sc-arm-tr-115.pdf). P. 2. [Return to the filled gaps](#theory-10.5.3-p16).

<a id="mack"></a>
[7] L. A. Mack, E. J. T. Levin, S. M. Kreidenweis and coauthors (2010). Optical closure experiments for biomass smoke aerosols. *Atmospheric Chemistry and Physics* 10, 9017–9026. [doi:10.5194/acp-10-9017-2010](https://doi.org/10.5194/acp-10-9017-2010). P. 9023. [Return to the forced index](#theory-10.5.3-p17).
