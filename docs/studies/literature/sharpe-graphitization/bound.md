# How much mass can evaporation leave after cooling?

In the [cooling experiments](decision.md), one group of particles cools in its own vapor.
We remove most of the vapor around the second group just before it cools.
How much more of its inlet mass can that second group retain through evaporation and condensation alone?

For two isolated, well-mixed parcels we can bound the difference even when the volatility distribution is unknown and vapor returns repeatedly.
The idea is to give the second parcel enough time at high temperature to overcome any advantage of particle size.
We also limit its vapor supply relative to the first parcel.
The proof below compares the most material that could survive the second parcel’s hot interval with the material left in the first parcel after cooling.

## The decision and its assumptions

Divide the measured dry mass per particle after cooling by its dry mass immediately before heating.
Call this ratio $s$ for the reference path and $l$ for the path with a vapor separator.
In the size comparison the reference path is shorter.
In the temperature comparison it is cooler.

Let $\delta$ bound the difference in inlet composition, $\epsilon$ the net mass gain after the separator and $e$ the absolute error in each measured ratio.
All three are fractions of the relevant inlet particle mass.
If the controls hold and the **time and gas tests below pass**, evaporation alone requires

$$
l-s\le \delta+\epsilon+2e.
$$

We use $\delta=0.03$, $\epsilon=0.01$ and $e=0.02$, giving a limit of **0.08**.
The simulated conversion case gives 0.11695 across sizes and 0.13800 across temperatures.
Each exceeds the limit.
A violation in a real experiment would leave open which assumption failed.

| Physical control | Two sizes | Two temperatures |
|---|---:|---:|
| Inlet diameter for $s$, then $l$ | 200 and 400 nm, each ±3% | Both 400 nm, each ±5% |
| Maximum inlet mass concentration ratio $\eta=L_l/L_s$ | 0.55 | 1.10 |
| Maximum integrated vapor loss rate $\Lambda$ on $s$ | 0.10 | 0.30 |
| Highest reference temperature $z_h$ | 575.15 K | 513.15 K |
| Time above $z_c$ on $s$, including cooling | ≤0.95 s | ≤10.6 s |
| Time at or below $z_c$ on $s$, including cooling | ≤0.50 s | ≤4.8 s |
| Temperature dividing the two intervals, $z_c$ | 480 K | 435.15 K |
| Final 7.3 s immediately before separation, $[V,U]$ | 571.15–575.15 K | 568.15–578.15 K |

Both tests require the following conditions.

- Uniform spheres with one composition per path, common constant density and no change in particle number. Compare the actual inlets after any size selection and dilution. The total variation is half the sum of absolute differences in species mass fractions. For one stable seed and one volatile component it equals the difference in seed fractions in absolute value.
- Dry, initially vapor-free gas at fixed pressure. Report loadings at $T_0=298.15$ K. The reference temperature stays at or above $T_0$. Before separation the only gas exchanges are with the particles and irreversible sinks. Removing 99% of the vapor inventory and excluding new sources suffices for $\epsilon=0.01$.
- One ideal liquid mixture, including the stable component. Use mass-based activity or mole fractions with largest molar mass at most twice the smallest. Require at least 1% stable material by mass on path $l$.
- Each volatile follows the [transport law](heating.md), with vaporization enthalpy 40–140 kJ/mol, Kelvin length at $T_0$ up to 8 nm and accommodation in $(0,1]$ varying by at most a factor of 1.05 across and within the runs.

Each species has the same reference properties on both paths.
Diffusivity scales with $T^{1.75}$ and Kelvin length with $1/T$.
A solid core with a pure liquid coating, variable activity coefficients, or internal transport barriers would require a different model.
Replacing a distribution of travel times with its mean also needs justification.

## Why follow each species?

Each volatile species can leave and return at its own rate.
We compare species present on both paths before summing the mass contributions.

Let $w_{ij}$ be the inlet mass fraction of species $j$ on path $i$.
Let $x_{ij}$ be the fraction of that species’ initial mass currently in the particle, including any vapor that returned.
The fraction of total inlet particle mass remaining is $m_i=\sum_j w_{ij}x_{ij}$.
Stable species have $x=1$ throughout.

For a shared volatile species, drop the subscript $j$ and write $g_i$ for its gas mass divided by its own initial mass.
Before the separator, the particle and gas balances are

$$
\dot x_i=-h_i(x_i-b_i g_i),\qquad
\dot g_i=-\dot x_i-\lambda_i g_i.
$$

The coefficient $\lambda_i\ge0$ represents irreversible vapor loss.
The reference integral $\Lambda=\int\lambda_s\,dt$ includes cooling.
The evaporation frequency $h_i$ and equilibrium ratio $b_i$ of condensed to gas mass are

$$
h_i=\frac{4\pi r_i D_i F_i C_i^*\exp(\ell_i/r_i)}
{m_{0i} M_j n_i},\qquad
b_i=\frac{L_i(T_0/T_i)M_j n_i}{C_i^*\exp(\ell_i/r_i)} .
$$

Here $L_i$ is the inlet particle mass per air volume, $m_{0i}$ is the initial mass per particle, and $C_i^*$ is the flat-surface saturation concentration at the local temperature.
For mole-fraction activity, $n_i=\sum_j w_{ij}x_{ij}/M_j$ gives condensed moles per unit initial particle mass, where $M_j$ is the molar mass of species $j$.
For mass-based activity, replace $M_jn_i$ by $m_i$.
Actual molar masses still determine molecular speeds and curvature corrections.

### A bound for a fluctuating heater

Temperature can fall within the hot interval and some material can condense again.
To allow for this, construct an upper bound $y$ on the fractions $x_l$ of all species still in the particles.
Start $y_j=1$ at the beginning of the last 7.3 s before separation.
Earlier evaporation can only have reduced the inventory available then.

Fix each species’ actual, possibly unknown, properties and its accommodation interval, with upper to lower ratio at most 1.05.
At each $y$, consider every condensed state $Z$ with $0\le Z_j\le y_j$, keeping stable species at one.
Use path $l$’s inlet weights, all temperatures in $[V,U]$ and that species’ accommodation interval.
Let $h_-(y)$ be the smallest $h_l$ in this set and $b_+(y)$ the largest $b_l$.
They can occur at different states.
The positive seed keeps the denominators finite.
Writing $Z_j=y_j v_j$ for volatile species with $0\le v_j\le1$ puts the extrema on a fixed compact set, so they inherit local Lipschitz continuity from the rate laws.

For each volatile evolve

$$
\dot y_j=-h_-(y)\max\{0,\ y_j-b_+(y)(1-y_j)\}.
$$

Each $y_j$ can only decrease, so the set defining $b_+$ shrinks and $b_+$ cannot increase.
The driving force $y_j-b_+(y)(1-y_j)$ starts positive and stays nonnegative.
If it became negative, $y_j$ would be fixed on that interval and the force could only increase from zero.

At any boundary where $x_{lj}=y_j$ and all other fractions are below or at their bounds, conservation gives $g_{lj}\le1-y_j$.
The actual driving force is at least the nonnegative one in the equation for $y_j$.
The actual rate is at least $h_-$.
Thus $\dot x_{lj}\le\dot y_j$ at that boundary, preserving $x_l\le y$ by the differential equation comparison principle.
Only the upper bound needs to decrease monotonically.

### Why the comparison can include cooling

Pair the **entire reference path**, including cooling, with this final hot interval.
We specify the relative timing below.
Initially $y=x_s=1$ for shared species.
Suppose a shared volatile first reaches equality on its way to crossing above the reference value.
At contact $x_s$ must be at its lowest value so far, because at every earlier paired time $u$,

$$
x_s(u)\ge y(u)\ge y(\text{contact})=x_s(\text{contact}).
$$

Even if vapor returned earlier, the gas fraction at contact satisfies $g_s\ge e^{-\Lambda}(1-x_s)$.
To see why, let $v=1-x_s-g_s$ be the fraction lost to walls.
It starts at zero and obeys $\dot v=\lambda_s(1-x_s-v)$.
Its upper bound is $(1-e^{-\Lambda})$ times the largest value of $1-x_s$ up to and including contact.

At contact the reference driving force $x_s-b_sg_s$ is nonnegative because $x_s$ has reached a minimum.
If $e^\Lambda b_+/b_s<1$ and $x_s<1$, the driving force for $y$ is strictly larger.
If the comparison clock also gives $h_-\,dt_l>h_s\,dt_s$, then $y-x_s$ cannot cross upward.
At $x_s=1$ the strict rate condition alone suffices, including at the start.
We assume continuous states, piecewise smooth temperature histories and one-sided slopes at segment boundaries.

The comparison therefore preserves $x_l\le y\le x_s$ for every shared species.
Weighting by the inlet fractions gives $m_l-m_s\le\delta$ when path $l$ reaches the separator and path $s$ finishes cooling.
Species unique to $l$ contribute at most their share of the total variation.
Adding the post-separator gain and the two measurement allowances gives the decision rule.

## Checking the rates without individual saturation concentrations

Before a first crossing, the sum of positive differences in condensed species masses between $y$ and $x_s$, each normalized to its own path’s inlet mass, is at most $\delta$.
The total mass of $y$ never falls below its final value, which is at least $l-e-\epsilon$.
Thus $m_s\ge m_*=l-e-\epsilon-\delta$ throughout the comparison.
We withhold the test if $m_*<0.01$ or $d=\delta/m_*>1/3$.

Write $r_*$ for the smallest allowed reference inlet radius times $m_*^{1/3}$, $q$ for the inlet radius ratio of $l$ to $s$, $Q$ for its upper bound and $c=1+2d$.
For any candidate $Z\le y$ used to calculate either extremum, let $m_Z$ and $n_Z$ denote the condensed mass and moles per unit inlet mass.
Then $a=m_Z/m_s\le1+d$ and $n_Z/n_s\le c$.
The mass of $Z$ can be much smaller than that of $y$.
We need two bounds that hold even as $a$ falls,

$$
\frac{n_Z}{n_s}a^{-1/3}\le c,\qquad
\frac{n_Z}{n_s}a^{-2/3}\le \frac{4c}{3\sqrt[3]{2}} .
$$

For $a\ge1$ these follow immediately.
For $a<1$, divide the species masses by $m_s$ and scale inverse molar masses to lie in $[1,2]$.
Let $p\le d$ be the sum of positive mass differences between $Z$ and $x_s$ in these units.
The common mass $a-p$ contributes a scaled mole count $C$ between $a-p$ and $2(a-p)$.
Assigning the excess to the lightest species and the deficit to the heaviest gives

$$
\frac{n_Z}{n_s}\le\frac{C+2p}{C+1-a+p}\le c\,\frac{2a}{1+a}.
$$

For $p\le1-a$, the maximum over $C$ is $2a/(1+a-p)$, and $1/(1-d)\le c$.
Otherwise the maximum is $a+p$, which satisfies the last inequality since $a>1-d\ge2/3$.
Multiplying $2a/(1+a)$ by the two powers of $a$ gives maxima at 1 and 1/2, respectively.
Mass-based activity satisfies the same bounds with $n_Z/n_s$ replaced by $a$.

For reference temperatures up to $z$, define

$$
A(z,H)=\exp\left[
\frac{H}{R}\left(\frac1V-\frac1z\right)
+\frac{8\,{\rm nm}\,T_0}{r_*}
\left(\frac1z-\frac{1}{UQ(1+d)^{1/3}}\right)
\right].
$$

This bounds the vapor-pressure and curvature factors in the ratio of reference to test-path evaporation rates.
Use $H=140000$ J/mol at $z\ge V$ and $40000$ J/mol below $V$.
Over each temperature interval both $A$ and $A/\sqrt{z}$ increase with $z$ because $H/R-8\,{\rm nm}\,T_0/r_*>z/2$.

For Knudsen number $K_n\propto T^{1.25}/r$ and accommodation $\alpha$, Particula uses

$$
F=\frac{0.75\alpha(1+K_n)}{K_n^2+K_n+0.283\alpha K_n+0.75\alpha}.
$$

At fixed accommodation, $F$ decreases and $K_nF$ increases with $K_n$.
These properties give $F_s/F_Z\le1.05\max(1,(T_l/T_s)^{1.25}/(qa^{1/3}))$.
Combining this with $D/T$, the particle sizes and the two mole bounds gives

$$
\frac{h_s}{h_-}\le P(z)=1.05 Q^2 c A(z,H)
\max\left[(z/V)^{0.75},
\frac{4\sqrt{U/z}}{3Q\sqrt[3]{2}}\right].
$$

Allocate the final hot interval in proportion to $P(z)\,dt_s$ for each reference interval $dt_s$.
If the total weighted duration is less than 7.3 s, each pair satisfies $h_-\,dt_l>h_s\,dt_s$.
For the gas check, $\eta c A(z_h,H)$ bounds $b_+/b_s$.
Writing $t_h$ and $t_c$ for the allowed reference times above and below the dividing temperature, the two checks are

$$
t_hP(z_h)+t_cP(z_c)<7.3\,{\rm s},\qquad
\eta e^\Lambda c A(z_h,H)<1 .
$$

Both examples have $l=0.57109$ and $m_*=0.51109$.

| Comparison | $P(z_h)$ | $P(z_c)$ | Required hot time | Gas factor |
|---|---:|---:|---:|---:|
| Two sizes | 6.7205 | 0.9759 | 6.872 s | 0.858 |
| Two temperatures | 0.5916 | 0.1203 | 6.848 s | 0.674 |

Both pass. The time margin depends on the assumed material properties.
For the temperature test alone, allowing a 12% change in accommodation instead of 5% raises the required time to $6.848(1.12/1.05)=7.305$ s.
The test would then give no decision.

## Can low loading replace the separator?

There is another way to limit vapor return.
Reduce the number of particles so that even gas molecules moving at their thermal speed cannot carry much material back to a particle.
This version uses **no separator** and allows any irreversible gas loss on either path.
An outside vapor source would defeat the argument because it would add to the available inventory.

Keep the two-temperature design but set $\delta=0.01$ and bound the hot feed at $L=5$ µg/m³.
Use density $\rho\ge1000$ kg/m³, minimum molar mass $M_{\min}\ge0.100$ kg/mol, and at most 15 s from inlet to detector in the hotter run.
It spends at least 7.3 s in the same final hot band before cooling and never falls below $T_0$.
The diameter, mixture and rate-law assumptions still apply.

### Bound the part that returned

For one volatile species follow its **actual** evaporation frequency from the inlet on each imposed path. Neither the integral nor the vapor inventory resets at the final hot interval.
Let $z(t)=\exp(-\int_0^t h\,dt)$.
This is the fraction of its inlet mass that has never evaporated.
The fraction in the particle that has returned from the vapor is $u=x-z$.
The species equation and $g\le1-x$ give

$$
0\le u,\qquad \dot u=-hu+kg\le k(1-z-u),
\qquad k=\frac{4\pi r D F}{m_0}L\frac{T_0}{T}.
$$

The transport correction satisfies $K_n F\le0.75\alpha$.
Substituting the [Knudsen number](heating.md) gives $4\pi rDF\le\pi r^2\sqrt{8RT/(\pi M)}$.
No species has a source beyond its initial inventory, so the sphere never exceeds its initial radius.
Using the smallest permitted initial radius $r_{\min}=190$ nm, the integral of $k$ over the entire hotter run satisfies

$$
\int k\,dt\le\kappa=
\frac{3L}{4\rho_{\min}r_{\min}}\sqrt{\frac{8RT_0}{\pi M_{\min}}}
\left(7.7+7.3\sqrt{\frac{T_0}{568.15\,{\rm K}}}\right){\rm s}
=0.06441.
$$

Use $L=5\times10^{-9}$ kg/m³ here.
Since $1-z$ increases, integrating the inequality gives $u(t)\le(1-z(t))(1-e^{-\kappa})$.
Write $Z_l$ for the inlet-weighted sum of $z$ on the hotter path.
At the detector, the fraction outside the particles is at least $(1-Z_l(\mathrm{end}))e^{-\kappa}$ and at most $1-l+e$.
At **any** earlier time, the inlet-weighted sum of $u$ is therefore at most

$$
(1-e^{-\kappa})(1-Z_l(\mathrm{end}))
\le G=(e^\kappa-1)(1-l+e).
$$

This bounds how much of the particle mass could have visited the gas.
It allows the same molecule to circulate repeatedly.

### Compare the fractions that never left

Compare $z_l$ through the final hot interval with $z_s$ through the entire cooler path.
At the beginning $z_l\le z_s=1$.
Before a first crossing each positive part satisfies

$$
(w_{lj}x_{lj}-w_{sj}x_{sj})_+\le (w_{lj}-w_{sj})_+ + w_{lj}u_{lj}.
$$

This follows from $x_l=z_l+u_l$, $z_l\le z_s\le x_s$ on shared species and $x_l\le1$ on unique ones.
Summing gives at most $\delta+G$.
Also $m_s\ge Z_l(\mathrm{end})-\delta\ge l-e-G-\delta$.
The previous **time** check therefore applies with $m_*=l-e-G-\delta$ and $d=(\delta+G)/m_*$.
The strict rate inequality prevents crossing since $\dot z=-hz$ on both paths.
No gas factor is needed.
The hotter path’s $z_l$ can only decrease during cooling.

If the time check passes, evaporation requires

$$
l-s\le\delta+(e^\kappa-1)(1-l+e)+2e.
$$

The limit depends on the measured $l$.
For the simulated $l=0.56736$, the return allowance is 0.03011 and the limit is **0.08011**.
The required hot time is 7.099 s.
The simulated rise of 0.14283 exceeds the limit.
The experiment still needs a clean flow path, accurate temperature histories and a prepared mixture with known properties.

## How easily can a decision change?

In the two-size comparison, the required hot time exceeds 7.3 s if we increase the temperature allowance from 2 to 3 K, the diameter allowance from 3% to 5%, or $\delta$ from 0.03 to 0.05.
Raising $\Lambda$ from 0.1 to 0.3 instead makes the gas factor exceed one.
Each change alone leaves the test inconclusive.
The short path already spends 0.933 s above 480 K, close to its 0.95 s limit.
A laboratory needs measured thermal trajectories, vapor loss, and inlet composition after dilution.

Even a small number of multiply charged particles can carry appreciable mass.
Particula mobility calculations at 298.15 K and one atmosphere put doubly charged spheres at about 324 and 697 nm at the nominal 200 and 400 nm settings, respectively.
In a worst-case check, we let this unresolved population retain any fraction from zero to 1.01.
We added 1.01 times the larger of its two inlet mass fractions to each measurement allowance.
At about 0.35% contamination by number in both feeds, that allowance consumes the entire margin.
Vapor exchange between sizes would require a separate calculation.

### Numerical checks for both designs

We tested 512 mixtures with three volatile components and a stable seed at each of three reference mass concentrations.
We shifted composition, diameter, accommodation, gas loss, temperature and measurement error to favor false rejection.
In the temperature test the hotter path falls from 578.15 to 568.15 K during its last 7.3 seconds, challenging the bound with some vapor return before separation.

| Reference loading (µg/m³) | Eligible across sizes | Eligible across temperatures |
|---:|---:|---:|
| 10 | 439 | 443 |
| 1,455 | 453 | 469 |
| 10,000 | 485 | 500 |

None of the eligible cases exceeded the limit.
Doubling resolution from 120 to 240 steps per segment for the size test and from 480 to 960 for the temperature test changed retained fractions by at most 0.000011.

For the dilute variant we gave the cooler path a gas loss rate of 5 s⁻¹ and the hotter path none.
Of 512 cases at each of 1, 3 and 5 µg/m³, the time check admitted 485, 413 and 344 respectively.
None crossed its own observation-dependent limit.
Refining from 240 to 480 steps per segment changed retained fractions by at most 0.0000011.
These tests check the implementation. The inequalities supply the conditional guarantees.

### How much would repeated measurements help?

For a prospective calculation with the two sizes, assume independent normal errors in the mass ratios with known standard deviation 0.02 and persistent bias bounded by 0.005 per setting.
The errors that can inflate $l-s$ are an underestimate of $s$ and an overestimate of $l$.
For independent standard normal errors $Z_s$ and $Z_l$, we simulated the 95% threshold of $\max(-Z_s,Z_l)$ with Particula and took the larger of the simulated and exact thresholds.
This gives a joint one-sided allowance $e=0.005+1.95451(0.02)/\sqrt{n}$ for $n$ replicates per setting.

We simulated 50,000 experiments at each of the four combinations of extreme biases.
For the conversion case, the lowest rejection frequency across those combinations was 53.3% with two replicates, 89.8% with four, and 99.8% with eight.
These probabilities assume that the physical limits hold.
Replication cannot correct an unknown residence time, an unsuitable activity model, or unmeasured vapor.

[Return to the cooling experiment](decision.md) or [inspect the code and data](data.md).
