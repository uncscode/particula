---
theorySection: true
theorySymbols:
  x: local-size-bin-numbers@theory-9.7.1-p2
  y: local-channel-readings@theory-9.7.1-p2
  K: local-response-matrix@theory-9.7.1-p2
  ε: local-channel-noise@theory-9.7.1-p2
  v: local-unseen-change@theory-9.7.1-p4
  σ: local-standard-deviation@theory-9.7.2-p2
  J: local-retrieval-cost@theory-9.7.2-p2
  G: local-gain-matrix@theory-9.7.2-p3
  P: local-retrieval-covariance@theory-9.7.2-p3
  I: local-identity-matrix@theory-9.7.2-p3
  A: local-averaging-kernel@theory-9.7.2-p4
  h: local-withheld-response@theory-9.7.2-p17
  q: local-emission-rates@theory-9.7.3-p2
  H: local-transport-sensitivity@theory-9.7.3-p2
description: Fit a peak and a dip equally well to the same two readings, find out which part of each came from the data, and choose a measurement that can tell them apart.
---

# 9.7 Inverse problems, resolution and uncertainty

<a id="theory-9.7"></a>
<a id="theory-9.7-fig1"></a>
![Two possible starting distributions, one with a middle peak and one with a dip, give identical predicted signals in both channels. Each dot represents 10 particles per cubic centimeter.](../../images/inverse-problems/toc.svg)

<a id="theory-9.7-p1"></a>
[Section 9.6](chamber-budgets.md#theory-9.6.3-p26) ended with measurements that fix some combinations of the unknowns and leave others free. How do we find those combinations, and what fills in the rest? Two broad detector channels read 52 and 48 particles per cm³. From those readings one analyst estimates a peak, with 23, 60 and 17 per cm³ in three size bins. Another estimates a dip, with 43, 20 and 37. Both estimates miss each reading by just 0.2 per cm³, a tenth of the noise standard deviation of 2. The whole difference between them was assumed before the measurement. A third channel, kept out of both fits, sees mostly the middle bin. The peak predicts **52 ± 6.1** per cm³ there and the dip predicts **24 ± 6.1**, each with one standard deviation of uncertainty. It reads **53**. By the end you will be able to say which features of a retrieved distribution the data can see, and to pick a measurement that tests the others. All the numbers are synthetic and describe no real instrument.

## Knowledge graph

<a id="theory-9.7-fig2"></a>
![Both channels fit both distributions. From a dip prior of 40, 20, 40 the fit gives 43, 20, 37. From a peak prior of 20, 60, 20 it gives 23, 60, 17. The withheld channel reads 53 against predictions of 24 and 52 per cubic centimeter, each with a predictive standard deviation of 6.1.](../../images/inverse-problems/graph.svg)

<a id="theory-9.7-p2"></a>
Compare the middle bars. At 100 nm the two estimates give 20 and 60 particles per cm³. Both fit the first two channels equally well. The small windows above the bars give the fraction of particles each channel counts at 50, 100 and 200 nm, from left to right. Move 40 particles per cm³ out of the middle bin and put 20 in each outer bin. The first channel loses 20 from the middle and gains 16 and 4 on the sides. The second gains 4 and 16. Neither predicted signal changes.

<a id="theory-9.7-p4"></a>
The *prior* means are the starting estimates, (40, 20, 40) for the dip and (20, 60, 20) for the peak, in particles per cm³. In both fits the data add 3 per cm³ at 50 nm (solid cap), leave 100 nm alone and remove 3 per cm³ at 200 nm (dashed outline).

<a id="theory-9.7-p3"></a>
The third channel gives the middle bin more weight than the outer two combined. The same move now costs 32 and restores only 4. That difference of 28 separates the predictions below. We kept this channel out of the fit so its reading could test them.

<a id="theory-9.7.1"></a>
## 9.7.1 Forward operators and nonuniqueness

<a id="theory-9.7.1-p1"></a>
Before inferring sizes from readings, run the measurement forward, as in [§3.4.4](../properties/equivalent-diameters.md#theory-3.4.4-eq4). There, two channels with known and different responses recovered two bins. Now ask them for three.

<a id="theory-9.7.1-p2"></a>
The bins have equal logarithmic widths and are centered at 50, 100 and 200 nm. Let $x$ list the number of airborne particles in each, in cm⁻³. These are totals for each bin, not densities per unit diameter. Two channels sample separate portions of the same air. Channel 1 responds to 0.8 of the particles in the small bin, 0.5 in the middle and 0.2 in the large. Channel 2 does the reverse. These weights form the *response matrix* $K$, with one row per channel and one column per bin. The readings $y$, in cm⁻³, also contain noise $\varepsilon$, which we take as independent and Gaussian with zero mean and a known standard deviation (SD) of 2 per cm³.

<a id="theory-9.7.1-eq1"></a>
[Equation 9.7.1.1](#theory-9.7.1-eq1) · From three bins to two readings

$$
\begin{aligned}
y&=Kx+\varepsilon,\\
K&=\begin{pmatrix}0.8&0.5&0.2\\0.2&0.5&0.8\end{pmatrix}.
\end{aligned}
$$

<a id="theory-9.7.1-p3"></a>
This rule from state to reading is the *forward operator*. Suppose the readings are 52 and 48. Here are two retrieved distributions. Section 9.7.2 shows how each was found.

| | 50 nm | 100 nm | 200 nm | Channel 1 | Channel 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Peak, cm⁻³ | 23 | 60 | 17 | 51.8 | 48.2 |
| Dip, cm⁻³ | 43 | 20 | 37 | 51.8 | 48.2 |
| Reading, cm⁻³ | | | | 52 | 48 |

<a id="theory-9.7.1-p4"></a>
Both miss each reading by 0.2 per cm³, a tenth of the noise SD. To see why, turn one into the other. Take 40 particles per cm³ from the middle bin and put 20 per cm³ in each neighbor. Channel 1 loses 40 × 0.5 = 20 and gains 20 × 0.8 + 20 × 0.2 = 20. Channel 2 balances in the same way. Any multiple of the change $v=(1,-2,1)$ is invisible to both.

<a id="theory-9.7.1-eq2"></a>
[Equation 9.7.1.2](#theory-9.7.1-eq2) · A change that neither channel sees

$$
Kv=\begin{pmatrix}0.8-1.0+0.2\\0.2-1.0+0.8\end{pmatrix}
=\begin{pmatrix}0\\0\end{pmatrix}.
$$

<a id="theory-9.7.1-p5"></a>
What can the channels see? Add their two rows and every bin has weight 1, so the sum of the readings estimates the total number. Subtract them and the weights are 0.6, 0 and −0.6, so the difference estimates 0.6 times the small-bin concentration minus 0.6 times the large-bin concentration. Those two combinations are all the data offer. The channels miss a third combination, how far the middle bin stands above the average of its neighbors. Call it the *peak contrast*. It is +40 per cm³ for the peak and −20 for the dip. In terms of the unseen change it is $-v^\top x/2$, so adding $20v$ to the peak lowers the contrast by 60 and moves neither reading.

<a id="theory-9.7.1-p6"></a>
Repeating the measurement would sharpen the total and the balance but say nothing about the contrast. A finer size grid adds unknowns without adding readings. Requiring positive numbers limits the choice, but here both answers are positive.

<a id="theory-9.7.1-p9"></a>
Another instrument will have its own unseen changes, and they need not be a peak or a dip. A *singular value decomposition* finds them for any matrix. If the channel errors are independent, first divide each row by its noise SD. The decomposition then returns perpendicular directions in the space of bins and a shorter or equal list of *singular values*. Each value is the size of the signal, in noise SDs, from a change of 1 per cm³ along its direction. Ask for the full set of directions, one per bin.

```python
import numpy as np

channel_response = np.array([[0.8, 0.5, 0.2], [0.2, 0.5, 0.8]])
noise_sd = np.array([2.0, 2.0])  # cm^-3, one per channel
scaled_response = channel_response / noise_sd[:, None]

_, singular_values, directions = np.linalg.svd(
    scaled_response, full_matrices=True
)
rounding = np.finfo(float).eps * max(scaled_response.shape)
rank = np.sum(singular_values > rounding * singular_values[0])
unseen = directions[rank:]  # one unseen direction per row
print("singular values:", singular_values.round(3))
print(f"bins: {directions.shape[0]}, rank: {rank}, unseen: {len(unseen)}")
print("signals vanish:", np.allclose(scaled_response @ unseen.T, 0))
# For comparison with v, set the first entry to 1 when possible.
if len(unseen) and abs(unseen[0, 0]) > 1e-8:
    print("rescaled:", (unseen[0] / unseen[0, 0]).round(2))
```

```text
singular values: [0.612 0.3  ]
bins: 3, rank: 2, unseen: 1
signals vanish: True
rescaled: [ 1. -2.  1.]
```

<a id="theory-9.7.1-p10"></a>
Both singular values are positive, yet one change is unseen. Two channels can return at most two singular values, and three bins need three directions. The third has no value listed beside it. The number of values above rounding error is the *rank*, here 2, and the rows of `directions` after the first `rank` span the *null space*, the set of all unseen changes. A search for a zero among the listed values would have missed ours. Your computer may return the row with the opposite sign, which describes the same change. If several rows are left over, any mixture of them is unseen too. If none are left, every change moves some reading.

<a id="theory-9.7.1-p11"></a>
The threshold only separates zero from rounding error. It does not say that a change above it can be measured. A small singular value marks a change that noise can hide, and how small is too small depends on the size of change you expect. We return to that with the prior.

<a id="theory-9.7.1-p7"></a>
Real retrievals meet the same trade-offs. For aerosol dominated by fine particles, optical depth alone does not fix the real refractive index in an AERONET retrieval. A lower real index can be offset by a larger fine-mode volume, which keeps the total scattering nearly the same [[1]](#sinyuk "Sinyuk et al. (2020) · p. 3401 and Fig. 25a, p. 3402 · Optical depth constrains the real refractive index only jointly with fine-mode volume."). The combination is better known than either part.

<a id="theory-9.7.1-p8"></a>
Both fits still report a peak contrast. Where does that contrast come from?

<a id="theory-9.7.2"></a>
## 9.7.2 Regularization and averaging kernels

<a id="theory-9.7.2-p1"></a>
To settle on one answer, we add information that the readings lack. Before fitting, we choose a prior mean for each bin and a common prior standard deviation (SD) that describes our uncertainty about each bin total. Adding such information to select one answer is called *regularization*.

<a id="theory-9.7.2-p2"></a>
Write $\sigma$ for the noise SD and $\sigma_\text{prior}$ for the prior SD, the same in every bin and independent between bins. We start with $\sigma_\text{prior}=10$ per cm³. For any candidate $x$, the cost $J$ adds its misfit to the readings and its distance from the prior mean, by summing the squared differences after dividing each difference by its own SD [[2]](#povey "Povey (2013) · §1.5.1, p. 20, Eq. 1.5.5 · Cost combining misfit to the measurement and departure from the prior."). The retrieved state is the candidate with the lowest cost.

<a id="theory-9.7.2-eq1"></a>
[Equation 9.7.2.1](#theory-9.7.2-eq1) · Balance the readings against the prior

$$
J(x)=\frac{\lVert y-Kx\rVert^2}{\sigma^2}
+\frac{\lVert x-x_\text{prior}\rVert^2}{\sigma_\text{prior}^2} .
$$

<a id="theory-9.7.2-p3"></a>
Assume a Gaussian prior independent of the measurement noise. We allow all real values in the calculation, so check that the result makes physical sense for particle counts. With a linear response the minimum is also the mean of the distribution of the true state given the readings, called the *posterior*. The *gain* $G$ turns a surprise in the readings into a correction to the prior, and $P$ is the covariance of that posterior [[2]](#povey "Povey (2013) · §1.5.2, p. 21, Eqs. 1.5.14 and 1.5.17 · Solution covariance and the update from the prior."). $I$ is the identity matrix.

<a id="theory-9.7.2-eq2"></a>
[Equation 9.7.2.2](#theory-9.7.2-eq2) · The retrieved state and its covariance

$$
\begin{aligned}
\hat x&=x_\text{prior}+G\,(y-Kx_\text{prior}),\\
G&=PK^\top/\sigma^2,\\
P&=\left(\frac{K^\top K}{\sigma^2}+\frac{I}{\sigma_\text{prior}^2}\right)^{-1}.
\end{aligned}
$$

### Which peak did the data see?

<a id="theory-9.7.2-p5"></a>
Give one analyst the prior mean (20, 60, 20) and the other (40, 20, 40), both with an SD of 10. These are the two starting distributions in the opening drawing, and each predicts readings of 50 and 50. The measured values are 52 and 48, so both analysts see the same surprise and make the same correction, +3, 0 and −3.

| Prior mean, cm⁻³ | Retrieved, cm⁻³ | Peak contrast before | Peak contrast after |
| --- | --- | ---: | ---: |
| 20, 60, 20 | 23, 60, 17 | +40 | +40 |
| 40, 20, 40 | 43, 20, 37 | −20 | −20 |

<a id="theory-9.7.2-p6"></a>
The data tilted both distributions toward small particles. They left the contrast exactly where each prior had put it. With equal, independent prior SDs, every correction is a weighted sum of the two response rows, and each row has zero contrast. The middle bin itself can still move when the readings change the estimated total. For another matrix, the quantity that stays at its prior value is $v^\top x$ for each unseen $v$. **Neither the peak nor the dip was observed.** The good fit supports the total and the tilt, which the two answers share.

<a id="theory-9.7.2-p4"></a>
Changing the prior is one test. We can also change the truth and ask how the retrieval responds. Substitute $y=Kx+\varepsilon$, where $x$ is now the true state, and the answer splits into three parts [[2]](#povey "Povey (2013) · §1.5.2, p. 21, Eq. 1.5.19 and the text after it · The estimate as true state, prior and noise, with A = GK."). The matrix $A$ is the *averaging kernel*.

<a id="theory-9.7.2-eq3"></a>
[Equation 9.7.2.3](#theory-9.7.2-eq3) · Truth, prior and noise in one estimate

$$
\begin{aligned}
\hat x&=Ax+(I-A)\,x_\text{prior}+G\varepsilon,\\
A&=GK .
\end{aligned}
$$

<details class="theory-proof">
<summary>Show full derivation · The estimate and its three parts (Equations 9.7.2.4–9.7.2.6)</summary>

<a id="theory-9.7.2-p7"></a>
At the minimum of [Equation 9.7.2.1](#theory-9.7.2-eq1) the derivative with respect to every bin is zero.

<a id="theory-9.7.2-eq4" tabindex="-1"></a>
[Equation 9.7.2.4](#theory-9.7.2-eq4) · Set the slope of the cost to zero

$$
\begin{aligned}
\frac{K^\top(y-K\hat x)}{\sigma^2}
&=\frac{\hat x-x_\text{prior}}{\sigma_\text{prior}^2},\\
\frac{K^\top(y-Kx_\text{prior})}{\sigma^2}
&=P^{-1}(\hat x-x_\text{prior}) .
\end{aligned}
$$

<a id="theory-9.7.2-p8"></a>
The second line adds $K^\top K(\hat x-x_\text{prior})/\sigma^2$ to both sides. Multiply by $P$ to get [Equation 9.7.2.2](#theory-9.7.2-eq2). Then put $y=Kx+\varepsilon$ into it.

<a id="theory-9.7.2-eq5" tabindex="-1"></a>
[Equation 9.7.2.5](#theory-9.7.2-eq5) · Separate the truth from the prior

$$
\begin{aligned}
\hat x&=x_\text{prior}+GK(x-x_\text{prior})+G\varepsilon\\
&=Ax+(I-A)\,x_\text{prior}+G\varepsilon .
\end{aligned}
$$

<a id="theory-9.7.2-p9"></a>
Since $P^{-1}=K^\top K/\sigma^2+I/\sigma_\text{prior}^2$, multiplying by $P$ gives $I=A+P/\sigma_\text{prior}^2$. Apply this to the unseen change, for which $Kv=0$.

<a id="theory-9.7.2-eq6" tabindex="-1"></a>
[Equation 9.7.2.6](#theory-9.7.2-eq6) · The unseen change stays with the prior

$$
\begin{aligned}
P&=\sigma_\text{prior}^2\,(I-A),\\
Av&=GKv=0,\\
Pv&=\sigma_\text{prior}^2\,v .
\end{aligned}
$$

<a id="theory-9.7.2-p10"></a>
Now multiply the first line of [Equation 9.7.2.4](#theory-9.7.2-eq4) by $v^\top$. The left side vanishes because $Kv=0$, so $v^\top\hat x=v^\top x_\text{prior}$. Along $v$ the retrieval keeps the prior mean and the full prior variance, for any common prior SD. With unequal prior SDs each bin’s departure is divided by a different variance, and this step fails. The two prior means here differ by exactly $20v$, so no choice of a shared SD lets these channels bring the answers together.

</details>

### Read the kernel by column and by row

<a id="theory-9.7.2-p11"></a>
Add 10 particles per cm³ to the true middle bin and leave everything else alone. How much of this pulse comes back, and where? Column 2 of $A$ answers. The mean estimate rises by 3.2 per cm³ in *every* bin. A narrow pulse goes in and a flat rise comes out. The channels saw more particles in total and could not say where.

<a id="theory-9.7.2-p12"></a>
A column follows one true bin out into all the retrieved ones. A row works the other way. It shows how one retrieved bin averages the true ones [[2]](#povey "Povey (2013) · §1.5.2, pp. 21–22 · Rows of the averaging kernel show how a retrieved bin averages its neighbors, and the trace gives the degrees of freedom for signal."). The middle row is (0.32, 0.32, 0.32), so the retrieved middle bin responds equally to a true change at 50, 100 or 200 nm. It is labeled 100 nm, but it does not resolve 100 nm. Here the row and the column hold the same numbers because every bin has the same prior SD. Give the middle bin an SD of 20 instead. In [Equation 9.7.2.2](#theory-9.7.2-eq2), replace $I/\sigma_\text{prior}^2$ by a diagonal matrix with entries $1/100$, $1/400$ and $1/100$. The row becomes (0.66, 0.66, 0.66) while the column becomes (0.16, 0.66, 0.16).

<a id="theory-9.7.2-p13"></a>
Return to an SD of 10 in every bin. The sum of the diagonal of $A$, the *trace*, counts the degrees of freedom for signal. Ours is 1.87. Two channels can supply at most 2, however many bins we print. The singular values show where the 1.87 comes from. Multiplied by the prior SD of 10 they become 6.1 and 3.0, the signal in noise SDs from a typical change along each visible direction. A direction with product $s$ contributes $s^2/(1+s^2)$, here 0.97 and 0.90, and the unseen one adds nothing. The trace does not say that 1.87 bins are resolved, and it depends on the prior as well as the instrument.

### Two kinds of uncertainty

<a id="theory-9.7.2-p14"></a>
The square roots of the diagonal of $P$ give an SD of 8.2 per cm³ for the middle bin and 4.7 for each of its neighbors. Now hold the truth fixed, repeat the noisy measurement many times and retrieve each one. The middle bin scatters by only 0.9 and its neighbors by 2.3. The bin we know least repeats best. Its error lies mostly in the contrast, which every run copies unchanged from the prior. Only noise in the total makes it scatter. With the dip prior and a true peak of (20, 60, 20), the repeats would cluster around 20 in the middle bin, 40 below the truth. **Repeatability is not accuracy.**

<details class="theory-proof">
<summary>Show full derivation · Smoothing and noise in the covariance (Equation 9.7.2.7)</summary>

<a id="theory-9.7.2-p15"></a>
Subtract the truth from [Equation 9.7.2.3](#theory-9.7.2-eq3). The error is $(I-A)(x_\text{prior}-x)+G\varepsilon$. If the truth varies about the prior mean with SD $\sigma_\text{prior}$, independently of the noise, the two variances add.

<a id="theory-9.7.2-eq7" tabindex="-1"></a>
[Equation 9.7.2.7](#theory-9.7.2-eq7) · Two sources of variance

$$
\begin{aligned}
P&=\sigma_\text{prior}^2\,(I-A)(I-A)^\top\\
&\quad+\sigma^2\,GG^\top .
\end{aligned}
$$

<a id="theory-9.7.2-p16"></a>
The first term gives the covariance of smoothing errors over the assumed prior. The second gives the covariance due to measurement noise across repeats. For the middle bin they are 66.7 and 0.8 cm⁻⁶, which add to 67.5, or an SD of 8.2. For one fixed truth the smoothing part is not a scatter at all. It is a fixed offset, $(I-A)(x_\text{prior}-x)$, which repeats cannot reveal. The first term is its average square over the truths that the prior allows.

</details>

### Predict a channel kept out of the fit

<a id="theory-9.7.2-p17"></a>
To test the contrast we need a channel that sees it. A center channel responds to 0.1, 0.8 and 0.1 of the three bins. Call this row $h$. The unseen change moves its reading by $hv=0.1-1.6+0.1=-1.4$, so the channel sees the contrast. Whether it can settle the question also depends on the uncertainty. Before opening its reading, predict it with an uncertainty that includes both the retrieved state and the new channel’s own noise. That noise must be independent of the first two channels, again with an SD of 2.

<a id="theory-9.7.2-eq8"></a>
[Equation 9.7.2.8](#theory-9.7.2-eq8) · Prediction for the withheld channel

$$
\begin{aligned}
\hat y_\text{center}&=h\hat x,\\
\sigma_\text{pred}^2&=hPh^\top+\sigma^2\\
&=33.5+4=37.5\ \text{cm}^{-6} .
\end{aligned}
$$

<a id="theory-9.7.2-p18"></a>
The prediction SD is 6.1 per cm³. The peak predicts 52 and the dip 24. We fix an illustrative rule now and reject a retrieval if it misses by more than two prediction SDs, or 12.3. Could any reading leave both standing? Each band reaches two SDs from its prediction, so they separate only if the predictions differ by more than four prediction SDs, or 24.5. They differ by 28. The bands run from about 39.7 to 64.3 for the peak and 11.7 to 36.3 for the dip. Use the unrounded limits to decide. A reading of 38 would rule out both.

<a id="theory-9.7.2-p19"></a>
Now open the reading. It is 53. The peak misses by 1 per cm³, or 0.2 SD. The dip misses by 29, or 4.7 SD, and is rejected. Dividing by the channel noise alone would have given 14.5 SD and hidden how vague the prediction was.

<a id="theory-9.7.2-fig1"></a>
![Two panels of synthetic results in particles per cubic centimeter. Top: retrieved numbers in size bins centered at 50, 100 and 200 nanometers are 23.0, 60.0, 17.0 with the peak prior and 43.0, 20.0, 37.0 with the dip prior. Posterior standard deviations are 4.7, 8.2, 4.7 for both. The middle bin stays at its prior mean each time. Bottom: both retrievals give 51.8 and 48.2 for the two channels used, measured as 52 and 48. For the withheld channel, measured as 53, they predict 52.0 and 24.0, each plus or minus 6.1.](../../images/inverse-problems/retrieval.svg)

**Figure 9.7.2.1.** Two distributions fit the same measurements. Circles and squares are offset horizontally so both estimates are visible at each bin center. In the upper panel, dashes mark the prior means and bars extend one posterior standard deviation above and below each estimate. Both priors use a standard deviation of 10 per cm³. In the lower panel, diamonds mark the synthetic readings. Only channels 1 and 2 entered the fit. The bars on channel 3 show one predictive standard deviation in each direction, including measurement noise. The reading of 53 lies 0.2 standard deviations from the peak prediction and 4.7 from the dip prediction. See [Equation 9.7.2.8](#theory-9.7.2-eq8).

<a id="theory-9.7.2-p20"></a>
What did we learn? The dip prior, with its SD of 10, does not fit this channel together with the assumed responses and noise. A failed prediction tests all of these at once. We know which part was wrong only because we built the case. The truth was (20, 60, 20), the noise was +2, −2 and +1, and one prior mean was set equal to the truth. In an experiment the truth is unknown, and passing one test would not prove the peak.

<a id="theory-9.7.2-p21"></a>
This block repeats both retrievals, the prediction and the kernel. It runs on its own. The last three arguments of `retrieve` let you replace the response matrix, the readings and the noise SDs with your own. Residuals here are measured minus predicted.

```python
import numpy as np

# Three equal log-width bins centered at 50, 100 and 200 nm.
# Each entry is a bin-integrated number concentration in cm^-3.
channel_response = np.array([[0.8, 0.5, 0.2], [0.2, 0.5, 0.8]])
measured_signal = np.array([52.0, 48.0])  # cm^-3
signal_variance = 2.0**2  # cm^-6, withheld channel
withheld_response = np.array([0.1, 0.8, 0.1])
withheld_signal = 53.0  # cm^-3, not used in the retrieval


def retrieve(prior_mean, prior_standard_deviation,
             response=channel_response, readings=measured_signal,
             noise_sd=2.0):
    """Return the posterior mean, covariance and averaging kernel.

    Each SD is one shared value or an array, per bin or per channel.
    """
    noise_sd = np.broadcast_to(noise_sd, len(readings))
    scaled_response = response / noise_sd[:, None]
    scaled_residual = (readings - response @ prior_mean) / noise_sd
    signal_precision = scaled_response.T @ scaled_response
    identity = np.eye(response.shape[1])
    total_precision = signal_precision + identity / prior_standard_deviation**2
    covariance = np.linalg.solve(total_precision, identity)
    averaging_kernel = covariance @ signal_precision
    mean = prior_mean + covariance @ scaled_response.T @ scaled_residual
    return mean, covariance, averaging_kernel


middle_peak = np.array([20.0, 60.0, 20.0])  # cm^-3
middle_dip = np.array([40.0, 20.0, 40.0])  # cm^-3

for prior_name, prior_mean in [("peak", middle_peak), ("dip", middle_dip)]:
    mean, covariance, averaging_kernel = retrieve(prior_mean, 10.0)
    residual = measured_signal - channel_response @ mean
    prediction = withheld_response @ mean
    prediction_variance = withheld_response @ covariance @ withheld_response
    prediction_error = np.sqrt(prediction_variance + signal_variance)
    print(f"{prior_name} prior")
    print("  retrieved (cm^-3):", mean.round(1))
    print("  posterior SD (cm^-3):", np.sqrt(np.diag(covariance)).round(1))
    print("  fit residuals (cm^-3):", residual.round(2))
    print(f"  withheld: {prediction:.1f} +/- {prediction_error:.1f},")
    print(f"    measured {withheld_signal:.1f} cm^-3")

print("trace of averaging kernel:", np.trace(averaging_kernel).round(2))
print("middle row:", averaging_kernel[1].round(2))
print("middle column x 10 cm^-3:", (10 * averaging_kernel[:, 1]).round(1))
```

```text
peak prior
  retrieved (cm^-3): [23. 60. 17.]
  posterior SD (cm^-3): [4.7 8.2 4.7]
  fit residuals (cm^-3): [ 0.2 -0.2]
  withheld: 52.0 +/- 6.1,
    measured 53.0 cm^-3
dip prior
  retrieved (cm^-3): [43. 20. 37.]
  posterior SD (cm^-3): [4.7 8.2 4.7]
  fit residuals (cm^-3): [ 0.2 -0.2]
  withheld: 24.0 +/- 6.1,
    measured 53.0 cm^-3
trace of averaging kernel: 1.87
middle row: [0.32 0.32 0.32]
middle column x 10 cm^-3: [3.2 3.2 3.2]
```

### Tighten the prior at fixed mean

<a id="theory-9.7.2-p22"></a>
So far we changed the prior mean and held its SD fixed. Now keep both means and cut the SD from 10 to 2 per cm³. Will the middle bin become better known? Run this after the retrieval block.

```python
# Continues the retrieval block: tighten the prior SD from 10 to 2 cm^-3.
for prior_standard_deviation in [10.0, 2.0]:
    peak_mean, covariance, averaging_kernel = retrieve(
        middle_peak, prior_standard_deviation
    )
    dip_mean, _, _ = retrieve(middle_dip, prior_standard_deviation)
    dip_residual = measured_signal - channel_response @ dip_mean
    print(f"prior SD {prior_standard_deviation:.0f} cm^-3")
    print("  trace:", np.trace(averaging_kernel).round(2))
    print("  middle-bin SD (cm^-3):", np.sqrt(covariance[1, 1]).round(1))
    print("  middle bin, peak and dip priors (cm^-3):",
          peak_mean[1].round(1), dip_mean[1].round(1))
    print("  dip-prior fit residuals (cm^-3):", dip_residual.round(1))
```

```text
prior SD 10 cm^-3
  trace: 1.87
  middle-bin SD (cm^-3): 8.2
  middle bin, peak and dip priors (cm^-3): 60.0 20.0
  dip-prior fit residuals (cm^-3): [ 0.2 -0.2]
prior SD 2 cm^-3
  trace: 0.86
  middle-bin SD (cm^-3): 1.8
  middle bin, peak and dip priors (cm^-3): 60.0 20.0
  dip-prior fit residuals (cm^-3): [ 1.5 -1.5]
```

<a id="theory-9.7.2-p23"></a>
The reported SD of the middle bin falls from 8.2 to 1.8 per cm³. No measurement improved. The trace falls too, from 1.87 to 0.86, so the data now contribute *less*, and the fit is worse. The peak and dip stay as far apart as before. As long as the bins have equal, independent prior uncertainties, the prior mean sets the peak contrast and the common SD sets its uncertainty. Give the bins different prior SDs and the contrast can change too.

<a id="theory-9.7.2-p24"></a>
Colosimo and colleagues found the same dependence in simulated spectra of the oxygen A-band, used to retrieve aerosol by altitude. In one heavily polluted simulated case, a tighter prior lowered the degrees of freedom at every spectral resolution they tested [[3]](#colosimo "Colosimo et al. (2016) · pp. 1895–1897, Eqs. 11–12 and Fig. 5a · Degrees of freedom fall as the assumed prior variance falls, in simulated spectra."). When you compare the resolution of two retrievals, compare their priors too.

### Only now refit

<a id="theory-9.7.2-p25"></a>
With the test recorded, return the prior SD to 10 and add the center channel to the fit, as a third row of $K$ and a third reading. In the code, pass `np.vstack([channel_response, withheld_response])` and `np.append(measured_signal, withheld_signal)` as the third and fourth arguments of `retrieve`. The peak prior gives (22.4, 61.3, 16.4) and the dip prior (25.6, 56.7, 19.6). The contrasts were 60 per cm³ apart and are now 41.9 and 34.1. The trace rises to 2.74 and the SD of the middle bin falls to 2.7, this time because of a measurement. We could even drop the prior. The center channel sees the change the first two miss, so the three rows are linearly independent. Multiply the center reading by three, subtract the first two readings and divide by 1.4. This gives the peak contrast directly, 42.1 per cm³ with a noise SD of 4.7 per cm³.

<a id="theory-9.7.2-p26"></a>
After the refit the dip prior misses the center reading by only 3.1 per cm³. That looks harmless, but this residual is no longer a prediction. The miss of 4.7 SD is the result to report.

### Would any extra channel do?

<a id="theory-9.7.2-p27"></a>
Go back to the moment before we chose the third channel, when 53 was unknown. The two fits, a candidate’s weights and its noise are enough to judge it. Compare three candidates, each with independent noise of SD 2. Run this after the retrieval block.

```python
candidates = {
    "average": [0.5, 0.5, 0.5],
    "weak": [0.49, 0.52, 0.49],
    "center": [0.1, 0.8, 0.1],
}
candidate_noise = 2.0  # cm^-3, SD
unseen_change = np.array([1.0, -2.0, 1.0])
peak_mean, covariance, _ = retrieve(middle_peak, 10.0)
dip_mean, _, _ = retrieve(middle_dip, 10.0)

for name, weights in candidates.items():
    weights = np.array(weights)
    pair = np.array([weights @ peak_mean, weights @ dip_mean])
    error = np.sqrt(weights @ covariance @ weights + candidate_noise**2)
    # Readings in this range lie within two SDs of both predictions.
    low, high = pair.max() - 2 * error, pair.min() + 2 * error
    overlap = f"{low:.1f} to {high:.1f}" if low <= high else "none"
    print(f"{name}: hv = {weights @ unseen_change:z.2f}")
    print(f"  peak {pair[0]:.1f}, dip {pair[1]:.1f} cm^-3")
    print(f"  gap {np.ptp(pair):.1f}, four SDs {4 * error:.1f} cm^-3")
    print(f"  both survive: {overlap}")
```

```text
average: hv = 0.00
  peak 50.0, dip 50.0 cm^-3
  gap 0.0, four SDs 9.8 cm^-3
  both survive: 45.1 to 54.9
weak: hv = -0.06
  peak 50.8, dip 49.6 cm^-3
  gap 1.2, four SDs 9.8 cm^-3
  both survive: 45.9 to 54.5
center: hv = -1.40
  peak 52.0, dip 24.0 cm^-3
  gap 28.0, four SDs 24.5 cm^-3
  both survive: none
```

<a id="theory-9.7.2-p41"></a>
The average is half the sum of the two channels we have, so it could never choose between the answers. The weak channel does see the contrast, and with it the three rows are linearly independent. Yet any reading from 45.9 to 54.5 would leave both answers standing. Even if we eliminated its own noise, the uncertainty in the fitted bins gives a prediction SD of 1.4, larger than the gap of 1.2. Only the center channel separates the bands. **Independent noise is not enough. The new row must see what the old rows miss, and see it clearly enough to separate the predictions.**

<a id="theory-9.7.2-p42"></a>
To judge your own channel, change its weights and `candidate_noise`. At a noise SD of 4, even the center channel leaves a sliver of overlap, from 37.9 to 38.1. The four-SD condition belongs to our two-SD rule with equal prediction SDs. In general, the gap must exceed the sum of the two rejection distances. Meeting it does not promise that either answer is right, since a reading of 38 rejects both at a noise SD of 2. Missing it does not make a channel useless, since a reading outside the overlap still rejects at least one. The comparison depends on the two priors we chose and on trusting the responses and the noise.

<a id="theory-9.7.2-p28"></a>
Even well-separated predictions can mislead if the channels share an error. Suppose all three really respond at 80% of the values in $K$ and $h$, perhaps because of one wrong flow. Leave out the noise and use the peak prior. The retrieved total is 80.5 per cm³ where the truth is 100, about seven of its reported SDs too low. The center reading still falls within 0.7 SD of its prediction. The test passes, because $P$ takes the responses as exact. Check the flow independently or compare with a separately calibrated counter.

<a id="theory-9.7.2-p40"></a>
**Particula fitting note.** To reproduce this fit with `fit_observations` from the [Particula experimental design guide](../../guide/experimental-design.md), append the three prior means to the data and the three bin totals to the model output, each with an independent variance of 100 cm⁻⁶. Keep these entries apart from the instrument readings when judging the fit. Particula reports predicted minus measured residuals, and for independent channels its `heldout_score` uses measurement noise alone. Use [Equation 9.7.2.8](#theory-9.7.2-eq8) to include uncertainty in the fitted bins.

<a id="theory-9.7.2-p29"></a>
We have trusted $K$ as a property of an instrument. What happens when the weather sets it?

<a id="theory-9.7.3"></a>
## 9.7.3 Transport inversion and sensitivity tests

<a id="theory-9.7.3-p1"></a>
Replace the size bins with two smoke sources and the channels with monitors downwind. The question keeps its form. Which source emitted how much? Regional emissions of long-lived trace gases are often inferred this way. [A transport model](transport-models.md#theory-9.3.2) supplies the sensitivity of each observation to upwind emissions, and a cost like [Equation 9.7.2.1](#theory-9.7.2-eq1) weighs the observations against prior emissions [[4]](#wmo "WMO (2022) · Chapter 1, Box 1-2, pp. 74–75 · Linear emission sensitivities from a transport model, with observation and prior covariances."). That work concerns gases. For our synthetic smoke example we assume that doubling an emission doubles its contribution to measured mass. Coagulation alone conserves mass, but if it changes particle sizes enough to alter deposition along the way, that proportionality can fail.

<a id="theory-9.7.3-p2"></a>
Let $q$ hold the two emission rates, in g s⁻¹. The row $H$ gives the concentration at the monitor per unit emission from each source, in µg m⁻³ per g s⁻¹. The wind is steady, the smoke is not removed on the way and the background has been subtracted. At the first monitor both sources count equally. Here $y$ and $\varepsilon$ are a single concentration and its measurement error in µg m⁻³. The posterior covariance $P$ now describes emission rates, in (g s⁻¹)².

<a id="theory-9.7.3-eq1"></a>
[Equation 9.7.3.1](#theory-9.7.3-eq1) · One monitor, two sources

$$
\begin{aligned}
y&=Hq+\varepsilon,\\
H&=\begin{pmatrix}0.4&0.4\end{pmatrix}.
\end{aligned}
$$

<a id="theory-9.7.3-p3"></a>
It reads 16 µg m⁻³. Assume Gaussian measurement noise with zero mean and SD 1 µg m⁻³. The two source rates have independent Gaussian priors, independent of those errors. Prior emissions of (30, 10) and (10, 30) g s⁻¹ both predict exactly 16, so neither moves. The unseen change is now a swap, more from one source and equally less from the other. With a prior SD of 10 g s⁻¹ per source, the total and the difference each start with a variance of 200. The monitor measures 0.4 times the total with unit noise variance, so the variance of the total falls to $1/(1/200+0.4^2)=200/33$, an SD of 2.5 g s⁻¹. The SD of the difference stays at 14.1. Before the reading, these Gaussian priors give the source at 10 g s⁻¹ a chance of about 16% of being negative. Requiring positive rates would change the SDs quoted here.

### Does a correct sensitivity identify the source?

<a id="theory-9.7.3-p4"></a>
Check the model by a *finite difference*. Raise the first source by 1 g s⁻¹, run it again and the model predicts a rise of 0.4 µg m⁻³, as $H$ says. Do the same for the second source and it rises by 0.4 again. Both sensitivities are correct and neither is small. The monitor still cannot tell the sources apart, *because* the two are equal. Whether the data identify a source depends on how the responses differ from one another.

### Choose the next monitor, then doubt the wind

<a id="theory-9.7.3-p5"></a>
Give the second monitor independent noise with the same SD of 1 µg m⁻³. A site with weights (0.2, 0.2) would be the redundant channel again. Pick a site that the wind connects mostly to the first source, with weights (0.6, 0.1). The two answers predict 19 and 9 µg m⁻³. This site responds to the total with weight 0.35 and to the difference with weight 0.25, and these two combinations are independent here. The prediction variance is $0.35^2(200/33)+0.25^2(200)+1^2\approx14.2$ µg² m⁻⁶, an SD of 3.8. Nearly all of it comes from the unseen difference.

<a id="theory-9.7.3-p13"></a>
The predictions differ by 10, short of the 15.1 that four SDs require, and the bands overlap from about 11.5 to 16.5. Could a different site separate them? The source difference has means of +20 and −20 g s⁻¹ and an SD of 14.1 under either fit. Any linear monitor scales that gap of 40 and that SD by the same absolute weight. Uncertainty in the total and independent measurement noise can only add variance here. Even a perfect measurement of the difference would separate the predictions by just 2.8 SDs. The site can still be worth using if we accept that it may not decide. A reading of 19 matches the first answer and misses the second by 2.6 SD.

<a id="theory-9.7.3-p6"></a>
That verdict rests on the wind. Let the true emissions be (30, 10), but let the wind really give this site weights of (0.1, 0.6). It reads 9. An analyst using the wrong wind rejects the correct answer by the same 2.6 SD and finds that the wrong one matches exactly. The failed test was real, but it blamed the emissions for an error in transport. Before believing it, check the wind against measurements or release a known amount of tracer.

<a id="theory-9.7.3-p7"></a>
Errors like this do not appear in $P$, which takes the transport as exact. For the trace-gas inversions, biased transport, the assumed prior emissions and the subtracted boundary values are first-order sources of uncertainty, and some studies run ensembles over them. More measurements within and just downwind of the sources reduce the dependence on the prior [[4]](#wmo "WMO (2022) · Chapter 1, Box 1-2, p. 74 · First-order uncertainty from biased transport, assumed prior emissions and boundary values, and the value of measurements near sources.").

<a id="theory-9.7.3-p8"></a>
Such a *sensitivity test* changes an input and repeats the inversion. Report its spread beside $P$ and do not call it the total uncertainty, because it covers only the inputs that were changed. AERONET’s U27 is the spread over 27 inversions with perturbed inputs. Its authors do not report it for the real refractive index, where it would underestimate the uncertainty because it omits the variability caused by slightly noisy data [[1]](#sinyuk "Sinyuk et al. (2020) · §5.1, pp. 3391–3392, and p. 3402 · U27 as a standard deviation over 27 perturbed inversions, and why it is not reported for the real refractive index.").

Use the same checklist for a detector response $K$ or a transport matrix $H$. In either case $h$ is the proposed new row. The first reading of a new channel can test a prediction only once, so refit last.

| Step | What to do | What it cannot show |
| --- | --- | --- |
| 1. Check the response | Finite difference for the calculation, then calibration, wind data or a tracer release for the operator | Whether the unknowns can be told apart |
| 2. Find the unseen changes | Full decomposition of the noise-scaled matrix | Whether the response is right |
| 3. Find what the prior supplied | Vary prior means and widths, read $A$, compare $P$ with repeats | Errors that every run shares |
| 4. Choose a new channel | Check $hv\ne0$, then compare the predicted gap with both rejection distances | Whether either answer is right |
| 5. Test it | Record the prediction and its uncertainty, then open the reading | Which assumption failed, if it misses |
| 6. Refit | Add the reading and report the earlier miss | A fresh test of the same reading |

### Return to the size bins with a flat prior

<a id="theory-9.7.3-p9"></a>
Return to the three size bins. A third analyst dislikes both priors and chooses a flat one, 20 per cm³ in every bin with an SD of 10. It predicts readings of only 30 and 30, so this time the data must move the answer. Before running this after the retrieval block, decide three things. Will the retrieved total come close to 100? Will a peak appear? Will the prediction for the center channel survive our two-SD rule?

```python
flat_prior = np.array([20.0, 20.0, 20.0])  # cm^-3
mean, covariance, _ = retrieve(flat_prior, 10.0)
prediction = withheld_response @ mean
prediction_variance = withheld_response @ covariance @ withheld_response
prediction_error = np.sqrt(prediction_variance + signal_variance)
peak_contrast = mean[1] - (mean[0] + mean[2]) / 2
print("retrieved (cm^-3):", mean.round(1))
print(f"total: {mean.sum():.1f} cm^-3")
print(f"peak contrast: {peak_contrast:z.1f} cm^-3")
print(f"withheld: {prediction:.1f} +/- {prediction_error:.1f} cm^-3")
miss = (withheld_signal - prediction) / prediction_error
print(f"miss: {miss:.1f} prediction SDs")
```

```text
retrieved (cm^-3): [36. 33. 30.]
total: 99.0 cm^-3
peak contrast: 0.0 cm^-3
withheld: 33.0 +/- 6.1 cm^-3
miss: 3.3 prediction SDs
```

<a id="theory-9.7.3-p10"></a>
The total rises from 60 to 99, so the data can move an answer a long way in a direction they see. The middle bin rises from 20 to 33, but its neighbors rise by the same amount on average, so the contrast stays at zero. The flat prior looked neutral, yet it made a claim about the peak, and the center channel rejects it. If the third channel had been the redundant one, the prediction would have been 49.5 against a true value of 50, and the flat answer would have passed with no peak at all.

<a id="theory-9.7.3-p12"></a>
Keep the flat prior mean but double the prior SD of the middle bin. In the code, pass `np.array([10.0, 20.0, 10.0])` as the prior SD, which divides each bin’s squared departure in [Equation 9.7.2.1](#theory-9.7.2-eq1) by its own variance. The fit now adds more to the middle because moving that bin costs less. The contrast rises to +19.7 per cm³. The center prediction becomes 42.4 with an SD of 8.5, so 53 is only 1.3 SD away. A flat mean can produce a peak through the choice of prior widths. We have already seen the reading, so this is a sensitivity check, not a fresh test.

### Which features came from the observations?

> Two channels constrained the total and the balance between small and large particles. With equal independent prior SDs, the peak contrast came from the prior until the center channel supported it. A good fit cannot distinguish states that differ only by changes the channels miss, so find those changes and choose a measurement that responds to them. If the rival bands overlap, some readings will leave both answers standing, but a reading outside the overlap can still decide. Whether to trust the new channel depends on its calibration, just as a second smoke monitor depends on the wind.

<a id="theory-9.7.3-p11"></a>
In this section the columns of the matrix came from an instrument or from the wind. They can also be chemical fingerprints, the amounts of several species that each source adds at one monitor. Two fingerprints need not be identical to cause trouble. When they are nearly the same, trading one source for the other barely changes the readings, and a small error in the data becomes a large error in the split. The full decomposition then lists a small singular value instead of leaving a direction unlisted. Return to the [source mixture in §II.4.4](receptor-models.md#theory-9.4.1) and ask which exchange between sources the monitor would barely register. Try the question again with the [hazy column that opened this chapter](aerosol-radiative-effects.md#theory-9.1-p1). If you knew only the change in sunlight at the top, what else would you need to separate the effects of haze and surface reflectivity? When two explanations predict nearly the same reading, would you repeat the measurement or add a second channel? [Compare the two designs in §II.4.8](numerical-error-uncertainty-design.md#theory-9.8). Before adding a detector, ask [which particles will reach it](../measurements/inlet-sampling.md#theory-10.1). Part III starts at the inlet. See the [Part II index](../parts/weather-climate/subject-index.md) for routes back to the individual processes.

[Part II opening and symbols](../parts/weather-climate/index.md)

## Sources

<a id="sinyuk"></a>
[1] A. Sinyuk, B. N. Holben, T. F. Eck and coauthors (2020). The AERONET Version 3 aerosol retrieval algorithm, associated uncertainties and comparisons to Version 2. *Atmospheric Measurement Techniques* 13, 3375–3411. [doi:10.5194/amt-13-3375-2020](https://doi.org/10.5194/amt-13-3375-2020). §5.1, pp. 3391–3392, and pp. 3401–3402, Fig. 25a. Return to [the trade-off](#theory-9.7.1-p7) or [the spread of perturbed inversions](#theory-9.7.3-p8).

<a id="povey"></a>
[2] A. C. Povey (2013). [*The application of optimal estimation retrieval to lidar observations*](https://eodg.atm.ox.ac.uk/eodg/theses/Povey.pdf). DPhil thesis, University of Oxford. §§1.5.1–1.5.2, pp. 20–22, Eqs. 1.5.5, 1.5.14, 1.5.17 and 1.5.19. The thesis retrieves lidar profiles. The three-bin case, its numbers and the tests are our own. Return to [the cost](#theory-9.7.2-p2), [the solution](#theory-9.7.2-p3), [its three parts](#theory-9.7.2-p4) or [the rows of the kernel](#theory-9.7.2-p12).

<a id="colosimo"></a>
[3] Santo Fedele Colosimo, Vijay Natraj, Stanley P. Sander and Jochen Stutz (2016). A sensitivity study on the retrieval of aerosol vertical profiles using the oxygen A-band. *Atmospheric Measurement Techniques* 9, 1889–1905. [doi:10.5194/amt-9-1889-2016](https://doi.org/10.5194/amt-9-1889-2016). Pp. 1895–1897, Eqs. 11–12 and Fig. 5a. All spectra are simulated. Return to [the effect of the prior SD](#theory-9.7.2-p24).

<a id="wmo"></a>
[4] World Meteorological Organization (2022). [*Scientific Assessment of Ozone Depletion: 2022*](https://csl.noaa.gov/assessments/ozone/2022/downloads/2022OzoneAssessment.pdf), GAW Report 278. Chapter 1, Box 1-2, pp. 74–75. The box concerns long-lived trace gases, not aerosol. The two-source smoke case is our own. Return to [the inversion of emissions](#theory-9.7.3-p1) or [errors in transport](#theory-9.7.3-p7).
