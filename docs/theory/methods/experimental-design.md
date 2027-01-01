---
description: Propagate aerosol and measurement uncertainty, calibrate a process comparison, and use statistical power to choose a measurement design.
---

# Which aerosol processes can an experiment distinguish?

A collision model predicts how quickly small particles disappear. A counter
observes a concentration that also responds to dilution, inlet losses, and
calibration drift. An experiment can reveal a difference between two collision
models only to the extent that their predictions remain distinguishable after
those other effects have been fitted. Start with a candidate process, a
reference process, and a difference large enough to change the physical
interpretation. Then ask how often the planned measurements would reveal it.

[Return to repeated errors in the chamber comparison in §II.4.6](../climate/chamber-budgets.md#theory-9.6.3-p20).

## From a simulated state to an observation

Let $x_m(t;\theta)$ be an aerosol state produced by process model $m$ with
inputs $\theta$. An observation model $h_j$ converts that state to the
quantity recorded by channel $j$, with calibration parameters $\gamma$.
For a detector that reports a mean signal during $[a,b]$, the expectation is

$$
\mu_{j,[a,b]}=\frac{1}{b-a}\int_a^b h_j(x_m(t;\theta),\gamma)\,dt.
$$

The [experimental design guide](../../guide/experimental-design.md) shows how to
define a named response and exposure schedule on a Particula aerosol state.
An instantaneous sample uses $h_j(x_m(a;\theta),\gamma)$ directly. A counter
that totals arrivals integrates its expected count *rate* over the exposure.
Specify the quantity and units before combining channels. For example, a
mobility classifier selects a distribution of dry diameters upstream of a CCN
counter, where particles encounter supersaturation and activated droplets are
detected. Using a single dry diameter or a noiseless fraction changes the
experiment being evaluated. [Simulated activation experiment](../../studies/examples/experimental-design/activation.py)

Propagate joint draws of the uncertain initial aerosol and process parameters
through the simulation. Apply the channel response, then generate readings
at the proposed resolution, cadence and detection limit. Preserve correlations
by drawing shared calibration once per calibration period, initial preparation
once per independent run, and counting noise per exposure. Include a
measurement threshold in the fitting procedure if readings below it are
censored. Retain both the conditional expected signal and the simulated
reading. State which error scales are measured, bounded, or assumed.
[JCGM guidance on propagating input distributions](https://www.bipm.org/en/doi/10.59161/jcgm101-2008)

## How many independent runs help?

In the [two-size collision example](../../studies/examples/experimental-design/coagulation.py),
the expected loss of tracer size $j$ to collectors is
$L_{m,j}=K_{m,j} N_{\rm collector}\,\Delta t$. Here $K$ is in m³/s,
$N$ in m⁻³ and $\Delta t$ in seconds. $L$ is dimensionless and predicts the
measured log concentration ratio $-\log(C_{\rm end}/C_{\rm start})$.
For run $r$, suppose the readout equals

$$
Y_{r,j}=L_{m,j}+d_r+b_j+e_{r,j}.
$$

The dilution $d_r$ can vary freely between runs. Both candidates can fit a
single channel by changing $d_r$. Pairing two diameters in the same run
eliminates it. The difference $D_r=Y_{r,1}-Y_{r,2}$ retains the kernel's
size dependence and the difference between the channel drifts. Averaging
over $n$ independent preparations that share one calibration gives

$$
\operatorname{Var}(\bar D)=2\sigma_{\rm drift}^2+
                              \frac{2\sigma_{\rm read}^2}{n}.
$$

This expression assumes independent, equal-variance channels within each
error source. With correlated channels, replace each factor $2\sigma^2$
by the contrast variance $\Sigma_{11}+\Sigma_{22}-2\Sigma_{12}$ for that
source. Independent runs reduce the readout contribution. The differential
drift remains until the calibration changes. Counting more particles in one
run, preparing an independent chamber, and simulating more campaigns answer
different design questions.

### Find the precision limit before adding runs

The collision example assumes a standard deviation of 0.06 for each
channel's readout and 0.06 for its campaign drift, both in log-loss units.
Going from two preparations to eight reduces the standard deviation of the
mean paired contrast from 0.104 to 0.090. Even infinitely many preparations
under that calibration would leave a standard deviation of about 0.085,
because the same two channel offsets enter every run.

For a target standard deviation of 0.05 in this scenario, increasing the
number of preparations alone cannot reach the target. Reducing the drift
to 0.015 per channel gives a standard deviation of about 0.037 at eight
preparations. This check tells you which designs can meet a precision
requirement. Their power also depends on the difference between the two
kernels' predicted contrasts and the decision threshold.
In [§II.4.8](../climate/numerical-error-uncertainty-design.md#theory-9.8), shorten the time step in a two-size
calculation and check how far the threshold moves relative to the measured
contrast.

## Calibrate and validate the decision

Choose a statistic $T$ that increases when the observations favor the proposed
process. Fit admissible nuisance parameters under *each* candidate and give
both the same observations, constraints and fitting budget. A fit comparison
can use the difference in predictive loss on held-out runs or conditions.
If the procedure searches over channels or networks, reproduce the entire
search in each simulated campaign. This preserves its opportunities for false
discoveries. For a composite reference, check performance across plausible
parameter settings, including the hardest cases. [Simulation study design and reporting](https://doi.org/10.1002/sim.8086)

Set a cutoff $c$ from an independent set of reference campaigns for the
chosen false-positive budget $\alpha$. Freeze the rule, including its treatment
of ties, and score fresh reference and alternative campaigns. For an upper-tail
rule $T>c$, the two denominators in the resulting contingency table answer
different questions.

| Generating process | Score at or below cutoff | Score above cutoff |
| --- | --- | --- |
| Reference $H_0$ | True negative (TN) | False positive (FP) |
| Alternative $H_1$ | False negative (FN) | True positive (TP) |

The false-positive rate is $\mathrm{FP}/(\mathrm{TN}+\mathrm{FP})$.
Power for the specified alternative is $\mathrm{TP}/(\mathrm{FN}+\mathrm{TP})$.
Report binomial uncertainty for each rate, such as a Wilson interval
conditional on the frozen cutoff. Repeating calibration estimates additional
variability from choosing the cutoff. A balanced simulation of both processes
does not establish their prevalence in an actual campaign. [Wilson's score interval](https://doi.org/10.1080/01621459.1927.10502953)

The paired collision score also has an independent analytical check. Subtract
the reference mean contrast and orient the sign toward the alternative.
Under independent Gaussian errors its mean is zero under the reference and
$|\delta|$ under the alternative, where $\delta$ is the difference of the two
kernels' mean contrasts. Write $s^2=\operatorname{Var}(\bar D)$. With the
frozen cutoff $c$, power is $1-\Phi((c-|\delta|)/s)$, where $\Phi$ is the
standard normal cumulative distribution function. The executable comparison
saves both the analytical probability and the decision counts.
[Paired-size kernel comparison](../../studies/examples/experimental-design/coagulation.py)

## Interpret an observed experiment

Apply the frozen procedure to real observations using the same channel names,
units, masks, exposure windows and covariance. For an observed score $t$ and
$B$ exchangeable upper-tail null scores, a Monte Carlo p-value is
$(1+\#\{T_b\ge t\})/(B+1)$. It measures how surprising the score is under
the specified reference and its error model. Check exchangeability when
fitting unknown parameters from the observations. Report the estimated effect
and interval in physical units, absolute fit quality, and held-out agreement
for each candidate. [Monte Carlo p-values](https://pubmed.ncbi.nlm.nih.gov/21044043/) · [ASA statement on p-values](https://doi.org/10.1080/00031305.2016.1154108)

### Does a score tied with the cutoff count?

Suppose the 99 reference scores are the integers 0 through 98 and the
prespecified upper-tail test rejects at $p \le 0.05$. The cutoff is 94.
An observed score of **94** ties the cutoff. Five reference scores are
at least as large, including 94 itself, so $p=(1+5)/100=0.06$. Keep the
comparison unresolved. At **94.5**, only four reference scores are as large,
so $p=(1+4)/100=0.05$ and the test rejects the reference.

Use the unrounded score for the decision. Counting only strictly larger
reference scores in the p-value would wrongly reject at 94. The two rules
agree when you include ties in the p-value and require the measured score
to **exceed** the cutoff.

### What would resolve the comparison?

Power becomes an experimental choice when the comparison is repeated across
feasible designs. Vary precision, cadence, independent runs or channel
selection at the same false-positive budget and record where the target power
is reached. Confirm a selected design on fresh campaigns. If fitted mechanisms
predict indistinguishable signals, keep an unresolved outcome. Demonstrating
equivalence would additionally require a physical tolerance specified before
fitting and an interval or test that supports that tolerance. In the
[evaporation comparison](../../studies/examples/experimental-design/evaporation.py)
a vapor channel tests competing explanations of particle shrinkage. In the
[chemistry comparison](../../studies/examples/experimental-design/chemistry.py)
a product-sensitive channel tests a pathway that bulk responses can leave
unresolved.
