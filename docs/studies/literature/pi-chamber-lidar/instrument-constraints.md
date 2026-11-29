# What liquid water and lidar each constrain in the Π Chamber

In the polluted background, the prescribed-flow model placed the droplet peak near the measured 5 µm yet gave about 465 mg/m³ of liquid water against 307 mg/m³ measured. The counter’s water estimate reveals an excess of large droplets that is easy to miss in a number distribution. A second comparison asks what the lidar can miss when the wet-droplet supply changes. Both use the inlet-only velocity field with the counter assumed on the beam axis. [Main spectrum and flow comparison](index.md#how-much-of-each-cloud-can-one-chamber-flow-describe)

## Liquid water constrains the large-droplet tail

A few large drops can carry considerable water because a droplet’s volume increases with the cube of its diameter. For the inlet-only flow with the counter assumed on the beam axis, a wet source with two lognormal modes fitted to spectrum and lidar alone left too much water in all four clouds. To isolate what the water measurements contribute, we also allowed the large-droplet tail to narrow in each cloud and compared fits with and without the four reported water values.

| Liquid water (mg/m³) | Reported in Fig. 1 | Lognormal tail, water omitted | Adjustable tail, water omitted | Adjustable tail, water included |
| --- | ---: | ---: | ---: | ---: |
| Clean background | 136.7 | 147.8 | 116.2 | 125.7 |
| Clean entrained | 85.3 | 107.6 | 86.5 | 84.8 |
| Polluted background | 306.9 | 464.6 | 448.5 | 330.5 |
| Polluted entrained | 207.1 | 256.7 | 248.3 | 218.0 |
| Relative RMS error across four states | — | 31.5% | 26.2% | 6.2% |

With the same adjustable tail, including water in calibration lowered the four-cloud water error from 26.2% to 6.2%. Most of the correction came in the polluted background, where estimated water fell from 449 to 331 mg/m³. At the reserved sizes and heights the effects were smaller and went in opposite directions. Spectrum error fell from 12.8% to 12.4%, while lidar error rose from 17.8% to 20.3%.

The water-constrained prescribed-flow model gives a 34.0% water loss in polluted air, close to the reported 32.5%. In clean air it gives a 32.5% loss against 37.6% reported. The two-layer seed-growth model closely matched polluted background water while placing the size peak near twice the observed diameter. Water and number constrain different features of the distribution even though both come from the same counter. [Four-state water comparison](https://github.com/uncscode/particula/blob/main/studies/pi-chamber-flow/results/liquid_water_comparison.csv) · [Matched instrument scores](https://github.com/uncscode/particula/blob/main/studies/pi-chamber-flow/results/water_constraint_scores.csv)

## Lidar can favor a model that loses droplets

The dotted curves in the main figure use the wet supply fitted to the background cloud. We opened the roof inlet and kept that supply fixed, then compared the resulting spectrum and lidar return with a fit that allows the entrained wet supply to change.

| Polluted case | Cloud count, background → entrained (cm⁻³) | Change (cm⁻³) | Entrained spectrum error | Entrained lidar error |
| --- | ---: | ---: | ---: | ---: |
| Counter measurement | 1,562 → 1,634 | +72 | — | — |
| Background wet supply held fixed | 1,582 → 1,315 | −267 | 30% | 19% |
| Wet supply fitted to each state | 1,582 → 1,687 | +105 | 9% | 22% |

The fixed supply gave a slightly closer absolute lidar profile under entrainment (19% error versus 22%). It did worse on the *change* from the background. The mean interior return fell only 6% with the fixed supply and 11% with the fitted supply, against 23% measured. The counter distinguishes the two cases even more directly. Only the fitted supply gave a gain in cloud droplets. [Fixed-supply scores](https://github.com/uncscode/particula/blob/main/studies/pi-chamber-flow/results/comparison_metrics.csv) · [Paired interior returns](https://github.com/uncscode/particula/blob/main/studies/pi-chamber-flow/results/interior_lidar_change.csv)

Both errors in the last two columns use data reserved from calibration. Spectrum error sums the absolute count differences and divides by the observed count in the reserved bins. Lidar error is the root-mean-square difference divided by the mean observed return at reserved heights. Within each cloud we reserved every third group of four size bins and alternating 0.15 m bands of lidar heights. Published class totals and water still constrain the population across sizes. The scores test interpolation within the four measured clouds. [Calibration and replay](https://github.com/uncscode/particula/tree/main/studies/pi-chamber-flow)
