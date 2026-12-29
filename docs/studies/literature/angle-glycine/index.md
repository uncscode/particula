# Can nitric acid loss explain the Raman signal of a trapped glycine droplet?

![A trapped droplet at 64 and 82 minutes. The measured glycinium-to-zwitterion signal falls 32%, while the central fixed-composition optical calculation predicts a 14% rise.](../../../images/angle-glycine/toc.svg)

Angle and Grassian measured a fading nitrate Raman band and a shift toward less protonated glycine in a single trapped droplet over 82 minutes. Could the nitrate leaving as nitric acid carry away enough protons to explain the change? At the composition of the generating solution, even losing every nitrate ion leaves most of the inferred pH rise unexplained. The answer depends on what entered the trap and how the shrinking droplet scattered Raman light. We used the authors’ spectra to test both effects and to predict what a change of carrier gas could reveal. [Angle and Grassian (2023)](https://doi.org/10.1039/D2SC06994F)

## The feed contains too little nitrate to explain the pH rise

Starting from pH 1.89, an ideal acid–base calculation driven by the measured nitrate decline reaches just 1.91. Even exhausting the feed nitrate gives 1.95. The late glycine bands imply pH 2.51.

![The refitted Raman pH rises above the feed-nitrate ceiling, with companion panels showing the glycine-band prediction and uncertainty in the starting nitrate inventory.](../../../images/angle-glycine/chem-proton-inventory.webp)

*Figure 1. The left panel compares pH inferred from the glycine bands with the maximum attainable by nitric acid loss at the feed composition. The right panel shows why the nitrate content of the trapped droplet matters.*

A calibration transferred from other droplets suggests roughly one nitrate per glycine in the trap, compared with 0.050 in the feed. Water evaporation alone preserves that mole ratio, even as both solutes concentrate. The initial nitrate inventory therefore remains the largest uncertainty in the acid budget. [Inventory, calibration and parent-droplet drying](inventory.md)

## Droplet optics can reproduce the change in one pair of glycine bands

Between 64 and 82 minutes, the central fixed-composition model reproduces the decline between two bands of the same glycinium ion. It predicts a sulfate-to-glycine decline and a glycinium-to-zwitterion rise, both opposite to the observations. The much smaller measured nitrate change depends on which peaks are retained.

| Raman peak-height ratio | Measured change | Predicted from optics alone |
| --- | ---: | ---: |
| Two glycinium bands (1740 / 878 cm⁻¹) | −22.9% | −22.7% |
| Glycinium / zwitterion (878 / 898 cm⁻¹) | −32.3% | +14.3% |
| Sulfate / total glycine | +10.0% | −16.4% |
| Nitrate / total glycine | +1.2% | −23.1% |

*Table 1. Each change is relative to the same droplet at 64 minutes. Narrow resonances in the spectra constrain the optical calculation independently of the four peak-height ratios.*

How can nitrate fade over the experiment yet rise slightly in Table 1? The table covers only the last 18 minutes and expresses nitrate relative to total glycine. To compare the two ions directly, divide the nitrate change factor (1.012) by the sulfate change factor (1.100). The common glycine signal cancels. Nitrate relative to sulfate fell by 8.0% ($1.012/1.100 = 0.920$). The central optical model predicts almost the same fall with both ion inventories held fixed, so that decline alone cannot establish nitric acid loss.

Varying the radius, resonance assignment and damping changed which bands agreed. None of the 13,068 optical cases reproduced all four observed fold changes within 10%. [Measured spectra and optical variations](optics.md)

## Two chemical fits agree on the signals and disagree on the product

At the feed nitrate inventory, two pathways in an AIOMFAC-based equilibrium model reproduce all four late ratios to within 0.2%. Three ratios constrained each fit, leaving the fourth as a check. Both require ammonia uptake. One fit reduces the Raman response of glycine by 19.4%. The other converts about 19% of the starting glycine into diglycine.

![Two fitted pathways nearly coincide for the four Raman ratios, while only the condensation pathway produces a diglycine inventory.](../../../images/angle-glycine/chem-process-comparison.webp)

*Figure 2. Compare the predicted Raman signals with the fitted chemical inventories. Condensation consumes two glycine molecules per diglycine, yielding 0.097 mol of peptide per mole of starting glycine.*

These endpoint fits show how much change each explanation requires. The spectra leave peptide formation unresolved, and a higher starting nitrate inventory also permits fits driven by acid export. [Reaction pathways, time histories and alternative fits](process-fits.md)

## A carrier-gas switch could distinguish ammonia uptake from acid loss

Reducing ammonia in the carrier gas separates the fitted mechanisms in the simulations, using the same two glycine bands already recorded in the experiment.

| Fitted mechanism | Predicted 878/898 cm⁻¹ change on bypass | Predicted change with ammonia scrubber |
| --- | ---: | ---: |
| Ammonia uptake with weaker glycine bands or diglycine formation | −32.3% | −10.2% to −7.5% |
| Nitric acid export with acid exchange held fixed | −30.9% to −30.5% | Same as bypass for each fit |

*Table 2. Simulated changes from 64 to 82 minutes for comparable optical histories. The scrubber scenario allows residual ammonia exposure downstream.*

The practical next test is to pair a scrubber switch with a bypass-to-bypass control and track the narrow resonances in both. A resonance crossing alone can imitate a chemical response of this size. [Gas-switch, resonance and peptide-detection variations](raman-tests.md) · [Replay the comparison](raman_replay.py) · [Data and figure sources](resources.md)
