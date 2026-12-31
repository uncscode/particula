# Dried residue held a third of the cloud-water nitrate in two Puy de Dôme events

![Nitrate in dried residue reached 31% of cloud-water nitrate in event 2 and 33% in event 5.](../../../images/sellegri-recovery/toc.svg)

How well does a dried particle represent the droplet it came from? In two of five winter clouds at Puy de Dôme, France, Sellegri and colleagues measured just 31% and 33% as much nitrate in dried residue as in cloud water per cubic metre of air. In a sensitivity test that favors high recovery, instrument and size adjustments raised the ratios to 54% and 57%. Those adjustments leave out differences in sampling time.

Ammonium also fell. In our event 2 model using Particula for vapor transport, ten seconds at a fixed liquid volume after shrinkage left too much ammonium to match both ions under a shared collector correction and a 10% allowance per ion. Some 100-second cases matched both. Without the droplets’ liquid lifetime or the gases leaving the sampler, the collector comparison cannot tell us how much nitrate survives evaporation outdoors.

## The two collectors sampled the same clouds in different ways

[Sellegri et al. (2003)](https://doi.org/10.5194/acp-3-1509-2003) asked how much cloud solute came from gases and how much came from particles. In February and March 2001, one impactor collected cloud water with a 7 µm diameter cutoff. A counterflow virtual impactor admitted drops above roughly 5 µm, heated them to 25 °C in clean, dry air and sent the residue to a cascade impactor. The authors attributed roughly half the nitrate to release during evaporation.

We divided each ion’s concentration in the residue by its concentration in cloud water. The median apparent nitrate loss was 42.45%, close to the 42.6% in Table 6. That median hides a large difference between clouds. Event 3 recovered nearly nine tenths of the nitrate while events 2 and 5 recovered about a third.

| Event | Nitrate, wet → residue | Nitrate recovered | Ammonium, wet → residue | Ammonium recovered | Nitrate deficit minus ammonium deficit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 10.4 → 6.0 | 57.7% | 11.6 → 5.9 | 50.9% | −1.3 |
| 2 | 85.6 → 26.3 | 30.7% | 62.5 → 26.2 | 41.9% | +23.0 |
| 3 | 4.0 → 3.5 | 87.5% | 7.4 → 6.0 | 81.1% | −0.9 |
| 4 | 13.9 → 8.0 | 57.6% | 20.3 → 12.1 | 59.6% | −2.3 |
| 5 | 14.3 → 4.7 | 32.9% | 14.3 → 7.4 | 51.7% | +2.7 |

*Concentrations and differences are in nmol per m³ of air. Both collectors estimate the droplet inventory. Adding them would count that inventory twice.*

Read across event 2. The residue collector measured 26.3 nmol/m³ of nitrate and the cloud-water collector measured 85.6 nmol/m³. The apparent recovery was 26.3 / 85.6 = 30.7%. The apparent loss was the remaining 69.3%. The 41.9% ammonium recovery uses a different starting amount, 62.5 nmol/m³. To compare how many moles of each ion were missing, use the concentrations in the two columns with arrows.

## Could equal molar losses explain the two deficits?

Losing ammonium nitrate alone would remove equal moles of the two ions. Subtract the residue from the wet measurement for each ion in event 2. The nitrate deficit was 85.6 − 26.3 = 59.3 nmol/m³ (3.68 µg/m³). The ammonium deficit was 62.5 − 26.2 = 36.3 nmol/m³. That leaves 23.0 nmol/m³ of missing nitrate unexplained by an equal loss of ammonium. If each instrument scales both ions by the same factor, the gap stays positive across the instrument ranges (16.1–29.9 nmol/m³).

That conclusion depends on how the errors vary together. Opposing shifts of 11.5% in the four concentrations could erase the event 2 gap. In event 5, 6.6% would suffice. These are deliberately aligned errors. The measurements cannot establish whether such errors occurred or whether different counterions, selective vapor loss or unequal sampling caused the gap.

Equal percentages pose a different question. Dividing nitrate recovery by ammonium recovery cancels a collection efficiency shared by both ions. The result rises to 73% in event 2 and 64% in event 5 because ammonium itself fell. To bring each ratio to 100%, the four channels would have to shift in opposing directions by 7.8% in event 2 or 11.3% in event 5 if all shifts were the same size. Using the authors’ sodium reference instead gives 42% and 22%. The reference matters whenever the tracer can also escape or the collectors sample different drops.

## Faster ventilation increases the simulated loss

Only event 3 reaches full nitrate recovery within the instrument allowances alone. In the left panel, adding a two-sided size allowance brings events 1 and 4 just past 100%. The simulated drops on the right retain less nitrate when fresh air removes vapor faster. Even then, the median stays above the event 2 range through 100 seconds.

![Measured nitrate and ammonium recoveries are lowest in event 2. After a 100-second liquid hold, median simulated nitrate recovery is 76% with slow ventilation and 59% with fast ventilation.](../../../images/sellegri-recovery/recovery.webp)

*Left, circles show nitrate with instrument and size bounds. Diamonds show ammonium means. Right, each point summarizes 320 liquid scenarios at the indicated hold time. Lines connect selected times. Shading shows the event 2 nitrate bounds, which exclude timing differences.*

At 100 seconds, increasing the airflow from 0.1 to 10 carrier volumes per second lowered nitrate recovery in all 320 pairs. The median decrease was 11.8 percentage points. Subtracting the two plotted medians gives 16.9 points because the middle case can change rank when airflow changes. With fast ventilation, 16 of 320 cases matched both ions at 100 seconds and none did at ten seconds. In a separate test that removed vapor immediately, every ten-second case also retained too much ammonium at the 10% allowance. These results do not set a minimum residence time. [See the model, timing tests and replay instructions](methods.md).

## What would separate vapor release from collection bias?

At a German mountain site, [van Pinxteren et al. (2016)](https://doi.org/10.5194/acp-16-3185-2016) also found about 3.5 times as much nitrate in cloud water as in residue in one event. [Schneider et al. (2017)](https://doi.org/10.5194/acp-17-1571-2017) found that nitrate enrichment varied with temperature in that same campaign. Those observations give no residence time for the French inlet.

A direct test would split the same drops between paths with matched size cuts and sampling windows. Randomize airflow between paths, measure how long the drops stay liquid and track a nonvolatile tracer. Collect nitric acid and ammonia from each exhaust, subtract blanks and compare each gas with its corresponding ion deficit per cubic metre of source air. If faster ventilation increases the missing mass and the exhaust accounts for it, that would support vapor release. If the deficit follows the tracer without corresponding gas export, investigate collection losses first. Until then, keep cloud water, inlet residue and ambient particles separate.

[Calculate both ion budgets](budget.py) · [Download measurements and figure data](../../../../website/public/study-data/sellegri-recovery/figure-data.zip)
