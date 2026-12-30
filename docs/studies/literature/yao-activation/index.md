# Equal cloud nucleus counts can hide opposite changes in a second cloud

![At 100 m in a second simulated cloud, nitrate changes the number of wet particles above 2 µm by +330 per cm³ with fixed growth and −417 per cm³ with feedback, relative to sulfate alone.](../../../images/yao-activation/toc.svg)

[Yao et al. (2021)](https://doi.org/10.1029/2021JD034992) found that processing an urban plume in a cloud made more particles ready to form droplets, yet later simulated clouds produced fewer droplets. Could measuring the retained nitrate and counting cloud condensation nuclei (CCN) tell us which way the droplet count would move? In two Particula simulations, particles kept the same added nitrate and supplied 169 CCN/cm³ at 0.02% supersaturation. Yet 100 m into a second ascent at 1.8 m/s, one history gave **330 more particles/cm³ above 2 µm wet diameter** than sulfate alone. The other gave **417 fewer**. Above 3 µm, both histories gave more particles than sulfate alone. Both histories reduced the count above each particle’s own critical diameter at that height. Neither reproduced the paper’s 547 CCN/cm³ after evaporation. A second counter setting separated the histories at full retention, but the distinction became uncertain when only a tenth of the nitrate remained.

## More nuclei competed for the same water

Yao and colleagues followed individual particles through the growth and evaporation of successive clouds with PartMC–MOSAIC–CAPRAM. For their high-emission plume at hour 12, the first cloud raised the calculated CCN concentration at 0.02% supersaturation from 25 to 547/cm³. The equilibrium calculation asks how many particles would activate at a chosen supersaturation. In rising air, cooling supplies supersaturation while growing droplets consume vapor. Larger residues can take up enough water to suppress the peak and leave fewer droplets in the next cloud. The authors report both declines in their [discussion of Figures 11 and S5](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2021JD034992).

We fitted a single dry size distribution to the initial CCN count and the 2,011 particles/cm³ above 2 µm at the first supersaturation peak. We then grew and evaporated a reference cloud, assigned salts to the residues and reset the air for a second ascent. Both ascents ran at 1 m/s.

When nitric acid uptake began as soon as the air started rising, we recovered the reversal at a **common height**. Sulfate alone accounted for most of the loss above 2 µm at 100 m.

| Particles entering the ascent | CCN at 0.02% (cm⁻³) | Peak supersaturation | Wet diameter >2 µm at 100 m (cm⁻³) | Wet diameter >2 µm at the peak (cm⁻³) |
|---|---:|---:|---:|---:|
| Untreated | 25 | 0.0994% | 3,025 | 2,044 |
| After sulfate addition | 65 | 0.0791% | 2,443 | 2,375 |
| After sulfate and nitrate addition | 473 | 0.0626% | 2,381 | 2,370 |

Sampling at each ascent’s own supersaturation peak reversed that comparison. The untreated count was 2,044/cm³ at 32.65 m and the nitrate count was 2,370/cm³ at 61.3 m. We could not recover the numerical S5 trajectories, so the common-height result establishes only a conditional reversal. We measure height from the start of each ascent at 99% relative humidity, below cloud base.

The sampling interval alone can change the apparent peak count. The [Illinois archive description](https://doi.org/10.13012/B2IDB-8367769_V2) lists one snapshot per minute. When we sampled our water-only reference that way, the highest recorded supersaturation came at 60 s, with 3,232 particles/cm³ above 2 µm. Sampling every 0.125 s placed the peak at 32.625 s, with 2,044/cm³. This test uses our trajectory. It cannot establish how the authors sampled their reported peak.

## When uptake began at saturation, the same nitrate reached different particles

To isolate the effect of nitrate, we gave every processed population the same sulfate distribution. Yao’s early nitrate increase sets the dose. We let particles take up nitric acid from the first sampled saturation point through 100 m of the first ascent. We assumed that all 28.1 µg of added nitrate per initial cubic metre survived evaporation. Neutralizing both salts would require 13.83 µg/m³ of ammonium, well above the reported early rise of 5.1 µg/m³. The changes cover different stages of the cloud.

With **fixed growth**, we calculated water uptake first and added the captured salt afterward. With **feedback**, we updated particle size and water affinity as salt arrived, so growth changed how the remaining gas was shared. Particles at or below 2 µm in the first cloud’s water-only reference at 100 m received 3.91 µg/m³ of nitrate with fixed growth and only 1.65 with feedback.

At 1.8 m/s in cloud two, the two histories produced almost the same peak supersaturation. They disagreed on the sign of the wet-size change at both heights. The count above critical diameter split in opposite directions only at 200 m.

![At 100 and 200 m the changes in wet count are +330 and +452 per cm³ with fixed growth and −417 and −177 with feedback. Changes above critical diameter are −1,048 and +288 with fixed growth and −1,837 and −314 with feedback.](../../../images/yao-activation/heights.webp)

*Each bar subtracts sulfate alone at the same height. A particle can exceed 2 µm while still below the maximum of its own Köhler equilibrium curve. The critical count records which particles are beyond that maximum at the sampled instant. It does not count every particle that crossed earlier.*

| Second ascent at 1.8 m/s | Sulfate alone | Fixed growth | Feedback |
|---|---:|---:|---:|
| CCN at 0.02% | 65 | 169 | 169 |
| CCN at 0.08% | 2,865 | 4,394 | 3,428 |
| Peak supersaturation | 0.1086% | 0.0779% | 0.0787% |
| Wet diameter >2 µm at 100 m | 3,736 | 4,066 | 3,319 |
| Above critical diameter at 100 m | 3,744 | 2,696 | 1,907 |
| Wet diameter >2 µm at 200 m | 3,464 | 3,916 | 3,286 |
| Above critical diameter at 200 m | 3,462 | 3,750 | 3,148 |

*Counts are per cm³ of initial air for equilibrium CCN and per cm³ of expanded air for droplet diagnostics. Differences use unrounded values.*

The sign depends on which treatment you want to test. At 100 m, adding nitrate to the sulfate history gave 330 more particles per cm³ above 2 µm with fixed growth and 417 fewer with feedback. To ask about the combined effect of both salts, compare each result with **untreated air at the same 1.8 m/s**. Against its 4,617 particles per cm³, fixed growth gave 551 fewer and feedback gave 1,298 fewer. Both histories left fewer particles above the cutoff than untreated air did. [Download the calculation tables](../../../../website/public/study-data/yao-activation/figure-data.zip)

## The 2–3 µm band explains the opposite signs at 100 m

Both histories put **more particles above 3 µm** than sulfate alone. With feedback, however, the model left virtually no particles between 2 and 3 µm. Losing 735/cm³ in that band more than offset the gain of 318/cm³ above 3 µm. With fixed growth the smaller loss of 245/cm³ left a net gain.

| Wet diameter at 100 m | Sulfate alone | Fixed growth | Feedback |
|---|---:|---:|---:|
| Above 2 through 3 µm | 735 | 490 | 0 |
| Above 3 µm | 3,001 | 3,576 | 3,319 |
| Of those, above 5 µm | 1,236 | 893 | 977 |

*Counts in cm⁻³ at 1.8 m/s. Add the first two rows to recover the wet count above 2 µm before rounding. The last row is a subset of the second.*

Raising the cutoff to 5 µm puts both histories below sulfate alone and reverses their ordering. These snapshots describe how many particles occupy each size range. They cannot show which particles crossed their activation barriers earlier. [Grabowski and Pawlowska (2025), Figure 2](https://acp.copernicus.org/articles/25/5273/2025/) separate a droplet’s position relative to its critical radius from whether it is growing or evaporating.

## Slower gas uptake can reverse the feedback result

Halving the exchange step left the feedback count above 2 µm at 3,319/cm³ to the nearest particle. Cutting the transfer rate to a quarter while keeping feedback raised it to 4,123/cm³, above the sulfate control. The sign alone cannot tell us whether growth responded to nitrate.

The first cloud gives a sharper warning. At its supersaturation peak the feedback case produced 3,334 particles/cm³ above 2 µm, rising to 4,000 at the slower rate. Both exceed Yao’s 2,011. Fixed growth gave 2,044, close to the value we used to choose the starting distribution. Both members of the original pair missed the post-cloud CCN target by 378/cm³.

## A second counter setting separates the pair, but the uptake rate matters

The fixed-growth and baseline feedback cases also tied at the two neighboring settings we tested. Both histories supplied 128 CCN/cm³ at 0.019% and 240 at 0.021%. At 0.04%, feedback gave 213 more CCN/cm³ than fixed growth. At 0.08%, it gave 966 fewer. Even if each 0.08% setting drifted independently by 5%, the ranges would still be 743/cm³ apart before counting error.

The slower feedback case nearly overlaps fixed growth on this second channel. Its minimum gap from fixed growth falls to **29 CCN/cm³**. Allowing a further ±15/cm³ of counting error on each side would close that gap. This third case gives 154 CCN/cm³ at 0.02%, so it also breaks the original tie.

![At 0.08% the fixed-growth range starts at 4,248 CCN per cubic centimetre. Feedback reaches 3,506 at the baseline rate and 4,220 at a quarter of that rate.](../../../images/yao-activation/counter.webp)

*Symbols mark nominal equilibrium counts. Lines span the illustrative range from 0.076% to 0.084%. Gaps use unrounded endpoints. These three nitrate histories assume full retention. The intervals exclude counting error and finite growth time inside a counter.*

## At 10% retention, the second counter ranges overlap

What if most nitrate leaves as the cloud evaporates? We kept the recipients from each first ascent and reduced the added ammonium nitrate on every particle by the same fraction. At all three doses, fixed growth and feedback still gave opposite changes above 2 µm. At the lowest dose, the second counter could no longer separate them reliably under the assumed setting errors.

| Nitrate retained | CCN at 0.02%, both histories | Wet change, fixed growth | Wet change, feedback | CCN range at 0.08%, fixed growth | CCN range at 0.08%, feedback |
|---|---:|---:|---:|---:|---:|
| 10% | 72 | +81 | −238 | 3,151–3,611 | 3,200–3,351 |
| 50% | 106 | +246 | −417 | 3,909–4,220 | 3,351–3,428 |
| 100% | 169 | +330 | −417 | 4,248–4,512 | 3,376–3,506 |

*All counts in cm⁻³. Wet changes use the sulfate control at 100 m and 1.8 m/s. Ranges span 0.076% to 0.084% supersaturation. Overlap means these bounds cannot guarantee separation. It does not imply identical responses at a shared, precisely known setting.*

The low-dose result also holds when both simulations let growth respond to nitrate. At 10% retention, reducing the uptake rate to a quarter gave 191 more wet particles/cm³ than sulfate alone, compared with 238 fewer at the baseline rate. Both rates gave 72 CCN/cm³ at the low setting. Their ranges at 0.08% overlapped by 126/cm³. [Repeat the rate comparison](compare.py)

## A field test needs measurements on both sides of evaporation

[Farley et al. (2026)](https://doi.org/10.1029/2025JD045943) found nitrate enrichment and a shift toward larger sizes in cloud residues at a California coastal site. They inferred that these changes could make particles more effective nuclei in later clouds. Our calculation shows why that inference alone leaves the later droplet count uncertain.

[Shen et al. (2025)](https://acp.copernicus.org/articles/25/5711/2025/) compared cloud residues with particles between droplets at a mountain site. Neither comparison tracks the same air through evaporation and a second ascent. A useful test would pair nitrate and ammonium by dry size with gas-phase ammonia and nitric acid before and after evaporation. A size-resolved nitrate measurement alone cannot tell us which particles would have stayed below 2 µm in the water-only reference.

Calibrate both CCN settings before comparing histories. [Rose et al. (2008)](https://acp.copernicus.org/articles/8/1153/2008/) tested a continuous-flow counter down to 0.05%, above our 0.02% setting. The ±5% range here illustrates sensitivity and makes no claim about instrument accuracy. First check whether a history reproduces the first peak and post-cloud scan within sampling and measurement uncertainties. Reserve the second ascent for an independent test with droplet sizes and updrafts at both heights.

[Reconstruct the parcels and redraw the figures](reproducibility.md) · [Compare the two droplet definitions](compare.py)
