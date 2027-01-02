# Can the oil residue rank molecular losses?

Can the heated measurements predict what remains after concentrating one oil? In [Xie et al., Table S1](https://doi.org/10.1073/pnas.2614944123), B1 is a pyrolysis condensate and B2 is the residue after reducing it to 75% of its initial volume. The rank order looks promising for a subset of the formulas. Allowing each signal ratio to vary by a factor of 1.068 can erase the trend when missing outcomes take favorable ranks.

## Formulas unique to the residue carry 42% of its signal

A [related preparation reported by Calderon-Arrieta et al.](https://doi.org/10.1021/acs.est.3c10184.s001) used a heater near 350 °C under nitrogen for 20 minutes and reported similar densities for the two oils. The heater temperature does not establish the liquid's temperature history. We use 623 K as a sensitivity endpoint. The sample descriptions also differ on the wood source. We retain the B1 and B2 designations and make no cross-study assignment of individual peaks.

We use the apparent effective saturation concentration ($C^*$, in µg/m³) from [heated samples](measurement.md) to rank volatility. The test asks whether that ranking predicts relative losses from the oil.

Let $\xi_{ij}$ be the assigned signal fraction for formula $i$ in oil $j$ and $L_i=\log_{10}(\xi_{i2}/\xi_{i1})$. If signal per mole is stable within each formula, differences between $L_i$ values rank relative retention. A common normalization cancels, leaving the comparison sensitive to formula-specific response changes.

Dataset S1 lists 52 B1 and 56 B2 features. Two B1 rows, 203 and 208, disagree between formula and atom counts. We omit both from matched comparisons and retain the printed sample totals for the coverage check. This leaves 35 unambiguous pairs. We counted 15 B1-only and 19 B2-only formula strings. The latter carry 41.9% of the B2 signal. Absence from a table can mean that a slope could not be fitted.

![Only part of the shared set follows a decreasing trend. Allowing for missing outcomes lets the unscreened rank correlation cross zero at every temperature.](../../../images/xie-matrix/residue.webp)

*Left, B1 volatility against the change in normalized signal. Crosses fail the [conditional ramp check](measurement.md) in at least one sample. Triangles have initial signal below twice the smallest B2 signal. Right, possible Kendall rank correlations when missing outcomes can take any rank. These ranges are logical bounds, separate from sampling uncertainty.*

The Spearman correlation between extrapolated B1 log concentration at 623 K and $L$ is +0.13 across the 35 pairs. It is −0.69 among 20 pairs that pass the ramp check in both samples. The smallest assigned B2 signal fraction is 0.00793, about 14 times the B1 minimum of 0.000570. A weak B1 feature is more likely to have a B2 match if it becomes relatively stronger. Restricting the 20 to the nine starting above twice the B2 minimum gives −0.05. Both the inclusion rule and the volatility predictor depend on the fitted values.

One formula shows how the selection changes. In column `K` of [`oil_inputs.csv`](replay.md) in the input archive, C₁₁H₁₀O₃ accounts for 0.380% of B1 signal (`sheet_row` 207) and 1.104% of B2 signal (`sheet_row` 276). Its share grows by a factor of 2.907, so the results table `oil_points.csv` gives `change` near $\log_{10}(2.907)=0.463$. This formula passes the ramp check in both oils (`within` is true). Its B1 share falls below the roughly 1.59% cutoff for inclusion in the nine-formula subset (`high` is false). Even the largest increase in signal share can occur as other compounds disappear, without any increase in the amount of this compound.

We also checked pairs separated by at least a decade in the same direction in both oils and at both temperature endpoints, 298 and 623 K. Of 154 such pairs only three contradict the expected ordering by more than a factor of two in relative enrichment. One remains among 20 eligible pairs after screening. These comparisons reuse formulas and do not establish an evaporation law.

## A 6.8% allowance can erase the screened trend

We then applied the ramp check to B1 alone to avoid choosing formulas by their measured outcomes in B2. Of 50 unambiguous B1 features, 24 pass the conditional ramp check. Four lack a measured outcome. If the remaining 20 ranks are exact, the best possible Kendall correlation at 623 K is −0.210 and the worst is −0.580. Even placing all four missing values favorably leaves the sign negative. At 298 K the allowed range is −0.261 to +0.225.

Now allow each measured log ratio to differ from its true value by up to $\delta$ decades after a common shift. Two ranks are forced if their measured separation exceeds $2\delta$. We maximized concordance across all orders consistent with those constraints. The first reversal occurs just beyond

$$
\delta=0.02857,\qquad 10^\delta=1.0680 .
$$

This is about 6.8% in the ratio, or about 3.3% in each measurement if the two errors act in opposite directions. The result is a worst-case tolerance under the stated model. The spectra alone cannot tell us whether the response meets this tolerance. If we omit the four missing outcomes, the factor rises to 1.167.

The calculation stores the best concordance count at every feasible prefix of the ordering. Sorting unconstrained items by volatility cannot decrease concordance. We verified small instances by exhaustive enumeration. An [independent calculation](../../../../studies/xie-matrix/verify_order.py) read the workbook directly and optimized all pair orderings subject to transitivity. Its linear relaxation returned integral solutions at every tested step, bracketing both reversal factors to within $10^{-9}$. The [replay tables](replay.md) include a limiting order that witnesses the reversal. At the threshold ties are interpreted as the limit of slightly wider intervals.

The calculation above makes no assumption about why a feature disappears. To see what a detection limit would change, we allowed missing signals in either sample to fall anywhere below an assumed inclusion limit. This brings 69 distinct formulas into the comparison. Using each sample's observed minimum as its limit, a formula-only volatility predictor from [Li et al. (2016), equation 2 and Table 1](https://doi.org/10.5194/acp-16-3327-2016) gives a **positive** rank association even if all ambiguous pairs oppose it. Let the limits increase tenfold and either sign becomes possible. The observed minima only approximate inclusion limits. We have no compound-specific detection limits.

## A mass balance dominated by one formula

For a separate diagnostic assume equal densities, no production of any compound, and proportional response across formulas. Let $f_1,f_2$ be the fractions of total mass represented by the listed ions. The B1 and B2 signal fractions each sum to one in the workbook. This normalization cannot establish mass coverage. The signal-weighted molecular masses are 227.30 and 186.76 g/mol.

The largest matched ratio is 2.907 for C₁₁H₁₀O₃. To avoid net production it requires $f_1\ge0.75(227.30/186.76)(2.907)f_2$. The B2-only features also require $1-f_1\ge0.75(0.3263)f_2$ if they came entirely from unassigned B1 material. Together these give $f_2\le0.345$. Removing the first formula relaxes the limit to 0.865. A change in ion response, molecular identity, chemistry or the mass ratio could account for the tension.

Before using the oil spectra as a retention assay, measure the response of the same standards in B1, B2 and a mixture of the two. Include spikes before and after concentration and an independent quantitative assay. The paper's regional sensitivity calculation does not depend on this proposed rank test.

[Return to the study](index.md) · [Read the temperature audit](measurement.md)
