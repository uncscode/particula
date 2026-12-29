---
theorySection: true
theorySymbols:
  S: local-cell-output@theory-24.2.1-p7
  T: local-shared-retained-factor@theory-24.2.1-p7
  f: local-last-noon-label@theory-24.2.1-p7
  b: local-shared-offset@theory-24.2.1-p9
  B: local-bare-cell-label@theory-24.2.1-p9
  C: local-covered-cell-label@theory-24.2.1-p9
description: Compare bare and glass-covered solar cells from Apollo 14 and 15, test whether one shared loss explains both, and choose the control that could tell dust from its rivals.
---

# 24.2 Apollo surface dust observations

<a id="theory-24.2"></a>
<a id="theory-24.2-fig1"></a>
![A lunar lander stands beside a small instrument. An enlarged cutaway shows dust resting on bare silicon and on the glass above a second solar cell.](../../images/apollo-dust/toc.svg)

<a id="theory-24.2-p1"></a>
Which solar cell would you use to measure dust on the Moon, the bare one or the one under glass? Look at where the grains land and [whether they stay](regolith-and-ballistic-motion.md#theory-24.1.2-p30). **Both cells can dim.** The glass shields the silicon from some of the charged particles that can damage it, but dust can still block sunlight at its outer face. A solar cell turns light into electric current, so we will compare the electrical signals sent back at the first and last lunar noons on record, when the Sun stood highest over the site. On Apollo 14 the bare cell gave the stronger signal at first. By the end the covered cell was ahead [[1]](#hollick "Hollick and O'Brien (2013) · Table 2, rows 1–2 · First and last noon readings of the Apollo 14 bare and covered cells."). Suppose the signal follows the light and each cell lost the same percentage of its own first noon reading. Could that alone have switched their order?

## Knowledge graph

<a id="theory-24.2-fig2"></a>
<img src="../../images/apollo-dust/map.svg" width="340" alt="A map in two columns asks what lowered the cell’s output. On the left, less light gets in, because dust absorbs or deflects it. On the right, silicon gives less, because charged particles damage it. Sunlight still reaches the damaged silicon. A glass cover spans both columns. Dust settles on it. Some charged particles stop in it and others pass through. If the cover is dusty, it blocks light too. All paths lead to one statement, the output falls either way. Below it, an invented example shows a dusty cell and a damaged cell with equal output bars. Sun angle, shade and heat also affect the output, so a fair comparison needs similar conditions. At the bottom, whole losses since the first noon on Apollo 14 are 35.5% for the bare cell and 9.0% for the covered cell. One shared fraction cannot fit both. The dust share is unknown. The readings were adjusted for Sun distance and angle, with no temperature correction.">

<a id="theory-24.2-p2"></a>
Follow the gold arrows of sunlight on the left. A grain can absorb light or scatter it away before it reaches the silicon. On the right, sunlight still arrives, and the dashed tracks are charged particles. They damage the silicon, which then gives less current for the same light. The glass stops some of them and lets others through, so a covered cell can lose output in both ways. The two equal bars in the middle are invented to show both causes ending at the same reading. Even clean, undamaged cells respond to a passing shadow or a change in temperature.

<a id="theory-24.2-p3"></a>
The gray bars at the bottom are Apollo 14 losses, drawn to scale. They include every cause, dust or otherwise. The bare cell lost about four times the percentage that the covered cell did, so one shared fraction cannot fit both. Each percentage depends on its starting value. What makes that value fair? Apollo 11 offers two candidates, a prediction made before launch and a reading taken just before the crew left.

<a id="theory-24.2.1"></a>
## 24.2.1 Apollo dust detectors and thermal signals

### Ten percent below what?

<a id="theory-24.2.1-p1"></a>
In July 1969 the Apollo 11 crew left three small silicon solar cells facing up from the top of an instrument package. One was bare. The others lay under fused silica covers 0.15 and 0.50 mm thick [[2]](#bates "Bates, Freden and O'Brien (1969) · p. 199, PDF p. 207, Fig. 10-1 · Three horizontal cells and their covers.").

<a id="theory-24.2.1-p2"></a>
At lunar noon the outputs were 10% below the prelaunch prediction. The authors allowed for dust, but also for errors in the cell calibration before launch or in the calibration data used at Mission Control [[2]](#bates "Bates, Freden and O'Brien (1969) · p. 199, PDF p. 207 · Noon shortfall and its possible causes.").

<a id="theory-24.2.1-p3"></a>
The second candidate needs no prelaunch prediction. Did the signal change when the lunar module lifted off? The first report saw no appreciable loss from the ascent, and called its analysis preliminary [[2]](#bates "Bates, Freden and O'Brien (1969) · p. 199, PDF p. 207 · Preliminary finding about ascent."). A year later the same authors reported that the outputs had fallen by about 18%, 7% and 0% at ascent [[3]](#ascent "O'Brien, Freden and Bates (1970) · abstract · Output decreases at ascent. The abstract does not say which cell had which loss."). If output follows the light, one shared dimming would have lowered all three by the same fraction. An uneven coat of dust would give unequal losses. So might other debris from the launch.

<a id="theory-24.2.1-p4"></a>
The Sun's position matters too. Shadows from the antenna, its aligning pole and the carrying handle crossed the detector just before noon [[2]](#bates "Bates, Freden and O'Brien (1969) · p. 199, PDF p. 207, and Fig. 10-3, PDF p. 208 · Shadows from day 205.5 to day 208."). The outputs dropped almost to zero, then recovered as the shadows moved on. A lasting deposit would not clear on that schedule. So a fair baseline is the cell's own earlier reading, with the Sun in the same position and no shadow on the package.

### Two cells change places

<a id="theory-24.2.1-p5"></a>
Apollo 14 and 15 let us compare lunar noons years apart. They carried a bare cell, a covered cell, and a covered cell already irradiated on Earth, so that later radiation would change it less. Both covers were 0.15 mm thick [[1]](#hollick "Hollick and O'Brien (2013) · Table 1 and Figs. 5–6 · Bare, covered and preirradiated covered cells."). Each reading below is in telemetry counts, the units in which the instrument reported its electrical signal. The readings were adjusted for the Sun's distance and angle, but temperature was left uncorrected. At Apollo 14 the first and last are 1,851 Earth days apart. Each loss is a percentage of that cell's first reading.

| Apollo 14 cell | First noon | Last noon | Loss |
| --- | ---: | ---: | ---: |
| Bare | 113.7 | 73.3 | 35.5% |
| Covered | 105.8 | 96.3 | 9.0% |
| Covered, preirradiated | 90.8 | 84.3 | 7.2% |

<a id="theory-24.2.1-p6"></a>
The percentages are our calculation from the printed counts [[1]](#hollick "Hollick and O'Brien (2013) · Table 2, rows 1–3, and ¶12 · First and last noon readings, span and astronomical normalization."). For the bare cell, $(113.7-73.3)/113.7=35.5\%$. The paper prints 7.1% for the preirradiated cell, a difference that rounding of the counts could explain.

<a id="theory-24.2.1-p7"></a>
Could one shared dimming explain the table? Suppose every cell keeps the same fraction $T$ of its light, and nothing else changes. A 10% loss means $T=0.90$. Suppose too that each cell's reading is proportional to the light reaching its silicon, that its sensitivity stays fixed, and that the Sun adjustment brings both noons to the same incoming sunlight. If $S_0$ is a cell's first noon reading and $S_f$ its last, then

<a id="theory-24.2.1-eq1"></a>
[Equation 24.2.1.1](#theory-24.2.1-eq1)

$$
S_f=T\,S_0,\qquad 0<T\le1.
$$

<a id="theory-24.2.1-p8"></a>
The covered cell gives $T=96.3/105.8=0.910$. The bare cell should then have ended at $113.7\times0.910=103.5$ counts. It read 73.3, a shortfall of 30.2 counts. That prediction assumes the electronics add no *offset*, a number of counts added to every reading at a given noon. The figure shows a second failure. The bare cell began *above* the covered cell and finished *below* it.

<a id="theory-24.2.1-fig1"></a>
<img src="../../images/apollo-dust/contrast.svg" width="340" alt="Noon output in counts for two Apollo 14 solar cells. At the first noon the bare cell reads 113.7 and the covered cell 105.8, a gap of +7.9. At the last noon the order is reversed, with the covered cell at 96.3 and the bare cell at 73.3, a gap of −23.0.">

[**Figure 24.2.1.1.**](#theory-24.2.1-fig1) The two cells change places. The number under each noon is the bare reading minus the covered reading, in counts. The path between the noons is not shown. Readings are not corrected for temperature, and the axis starts at 60 counts.

<a id="theory-24.2.1-p25"></a>
What if the bare cell had stayed ahead? Invent two cells that first read 120 and 100 counts, then 106 and 90. The order holds, yet the first kept 88.3% of its reading and the second 90%, so Equation 24.2.1.1 fails. Now let the electronics add 10 counts to both final readings. With $T=0.8$, the cells end at $0.8\times120+10=106$ and $0.8\times100+10=90$. A shared loss of light could fit after all.

<a id="theory-24.2.1-p26"></a>
To recover those two numbers, subtract the second cell from the first at each noon and call the signed result the *gap*. An offset the cells share drops out, even if it differs between noons. If the first gap is nonzero, divide the last gap by it. Here 20 counts became 16, which returns $T=0.8$. Next, multiply a cell's first reading by $T$ and subtract the result from its last reading. Both cells leave the same *net offset*, $106-0.8\times120=10$ and $90-0.8\times100=10$ counts. It combines the offsets at the two noons and reveals neither one. Offsets of 0 and then 10 counts give the same readings as 5 and then 14. A third cell can test the fit. If it first read 80, it should end at $0.8\times80+10=74$.

<a id="theory-24.2.1-p28"></a>
A shared loss needs a gap ratio above 0 and no greater than 1. The gap can keep its size or shrink. It cannot widen, vanish or change sign. End the same two cells at 109 and 85 counts. The order held, but the gap grew from 20 to 24. The ratio is 1.2, so no shared loss fits, whatever the shared offsets. Cells that start tied must stay tied, and they fix neither the factor nor the net offset.

<a id="theory-24.2.1-p29"></a>
Small gaps need care. Suppose each reading could be off by half a count, so a gap could be off by one. A change from +0.2 to −0.1 then settles nothing, and a displayed tie may hide a small gap. Reject a shared loss only if every plausible pair of gaps fails the test, ties included. At Apollo 14 the gap went from +7.9 to −23.0, far beyond that one-count margin.

<details class="theory-proof">
<summary>Show full derivation · A shared loss cannot reverse or widen the gap</summary>

<a id="theory-24.2.1-p9"></a>
Label the bare cell B and the ordinary covered cell C. Let the electronics add an offset, $b_0$ at the first noon and $b_f$ at the last. The ratio of a cell's two readings then no longer gives $T$, and the 103.5-count prediction fails. Assume that at each noon both cells have the same offset and the Sun adjustment multiplies both readings by the same factor, which keeps the offset shared. Subtract one cell from the other and the offsets cancel.

<a id="theory-24.2.1-eq2" tabindex="-1"></a>
[Equation 24.2.1.2](#theory-24.2.1-eq2) · The gap keeps its sign

$$
\begin{aligned}
S_{B,f}-b_f&=T\,(S_{B,0}-b_0),\\
S_{C,f}-b_f&=T\,(S_{C,0}-b_0),\\
S_{B,f}-S_{C,f}&=T\,(S_{B,0}-S_{C,0}).
\end{aligned}
$$

<a id="theory-24.2.1-p10"></a>
If the first gap is nonzero, $0<T\le1$ means the last gap must have the same sign and be no larger in size. The first is $113.7-105.8=+7.9$ counts and the last is $73.3-96.3=-23.0$. No positive $T$ connects them. The half-count shift tried above does not undo the reversal, though no published uncertainty stands behind that trial. When a pair with unequal first readings passes, it fixes $T$ and the net offset $b_f-T\,b_0$. Tied cells fix neither. If both go from 100 to 90 counts, $T=0.9$ with a net offset of 0 fits, and so does $T=0.8$ with +10.

</details>

<a id="theory-24.2.1-p11"></a>
The reversal rejects a shared loss, even with a shared offset, as the *sole* cause of both losses. Dust survives the test. The coats could be unequal, or something else could have cost the bare cell more. Unequal responses to warming and a separate electronic offset in each channel survive too.

<a id="theory-24.2.1-p12"></a>
**Try it on Apollo 15.** Over 1,676 Earth days the bare cell went from 96.7 to 67.5 counts, the ordinary covered cell from 90.3 to 82.4 and the preirradiated cell from 68.8 to 66.5 [[1]](#hollick "Hollick and O'Brien (2013) · Table 2, rows 1–3 · Apollo 15 readings and span."). Can a shared loss alone explain that? No. The gap between the bare and ordinary covered cells goes from +6.4 to −14.9 counts. The gap between the bare and preirradiated cells only shrinks, from +27.9 to +1.0. A loss shared by all three must pass for every pair, so one clear failure is enough. The pattern recurs at a second site, but its cause is still open.

### Was it one solar storm?

<a id="theory-24.2.1-p13"></a>
In August 1972 an intense burst of solar particles struck the Moon. By fitting ten lunar days on each side, the authors estimated that it cost the Apollo 14 bare cell 7.3 counts and the covered cell 1.1. They could not resolve a change in the preirradiated cell [[1]](#hollick "Hollick and O'Brien (2013) · Table 2, row 5 and footnote a, ¶¶17–18, Figs. 7–8 · Event steps and the treatment of unresolved changes."). Suppose those losses, in counts, lasted unchanged to the end of the record. Add them back and the last bare reading is 80.6, still below the covered cell at 97.4. For Apollo 15 the steps are 6.1 and 0.7 counts, giving 73.6 against 83.1. On that accounting, the storm alone did not reverse the order.

<a id="theory-24.2.1-p14"></a>
The fitted step is $7.3/40.4=18\%$ of the bare cell's whole *decline* at Apollo 14, and 21% at Apollo 15. The program below subtracts the step from each loss and divides what remains by the cell's *first reading*. For the two preirradiated cells it follows the paper and uses zero for an unresolved step. With the storm removed, could one shared fraction fit the cells at either site?

```python
# Hollick and O'Brien (2013), Table 2. All readings are counts.
# Apollo mission, cell, first noon, last noon, signed August 1972 step
readings = [
    (14, "bare", 113.7, 73.3, -7.3),
    (14, "covered", 105.8, 96.3, -1.1),
    (14, "preirradiated", 90.8, 84.3, +0.1),
    (15, "bare", 96.7, 67.5, -6.1),
    (15, "covered", 90.3, 82.4, -0.7),
    (15, "preirradiated", 68.8, 66.5, -0.2),
]

for mission, cell, first_noon, last_noon, event_step in readings:
    loss = first_noon - last_noon
    # Footnote a treats both unresolved steps as zero.
    event_loss = 0.0 if cell == "preirradiated" else -event_step
    residual = loss - event_loss
    print(
        f"Apollo {mission} {cell}: {first_noon} -> {last_noon} counts, "
        f"loss {loss:.1f} ({loss / first_noon:.1%}), "
        f"August {event_loss:.1f}, residual {residual:.1f} counts "
        f"({residual / first_noon:.1%})"
    )
```

```text
Apollo 14 bare: 113.7 -> 73.3 counts, loss 40.4 (35.5%), August 7.3, residual 33.1 counts (29.1%)
Apollo 14 covered: 105.8 -> 96.3 counts, loss 9.5 (9.0%), August 1.1, residual 8.4 counts (7.9%)
Apollo 14 preirradiated: 90.8 -> 84.3 counts, loss 6.5 (7.2%), August 0.0, residual 6.5 counts (7.2%)
Apollo 15 bare: 96.7 -> 67.5 counts, loss 29.2 (30.2%), August 6.1, residual 23.1 counts (23.9%)
Apollo 15 covered: 90.3 -> 82.4 counts, loss 7.9 (8.7%), August 0.7, residual 7.2 counts (8.0%)
Apollo 15 preirradiated: 68.8 -> 66.5 counts, loss 2.3 (3.3%), August 0.0, residual 2.3 counts (3.3%)
```

<a id="theory-24.2.1-p27"></a>
No. The bare cell still lost 29.1% of its first reading at Apollo 14 and 23.9% at Apollo 15, against about 8% for the ordinary covered cell at each site. The two cells under glass are close at Apollo 14, with residuals of 7.9% and 7.2%. At Apollo 15 they are 8.0% for the ordinary cell and 3.3% for the preirradiated one.

<a id="theory-24.2.1-p30"></a>
Could a shared offset explain that last difference? Add the storm step back, and the ordinary cell goes from 90.3 to 83.1 counts. The preirradiated cell goes from 68.8 to 66.5. Their gap shrinks from 21.5 to 16.6, so $T=16.6/21.5\approx0.772$. The net offset is $66.5-0.772\times68.8\approx+13.4$ counts. The bare cell tests the fit. From its first reading of 96.7, the unrounded factor and offset predict 88.0 counts. With its own step added back it stands at 73.6, so one loss and one offset cannot serve all three. For the covered pair alone, a shared offset, unequal coats, further radiation damage to the ordinary cell or different responses to heat all remain possible.

<a id="theory-24.2.1-p15"></a>
Dust, slower radiation damage, temperature and drift can all be in the residual. The authors judged the covered cells' loss consistent with mostly dust, and the bare cells' with mostly low-energy radiation [[1]](#hollick "Hollick and O'Brien (2013) · ¶¶19–23 · Contents of the residual and the authors' attribution."). Our test allows that interpretation without proving it.

### Did the cells just get warmer?

<a id="theory-24.2.1-p16"></a>
A cell's output also depends on its temperature. The instruments warmed by 6–14 °C over the years. The authors estimated that correcting for this warming would add 1–2 counts to the loss inferred for the most temperature-sensitive cells, the *preirradiated* ones [[1]](#hollick "Hollick and O'Brien (2013) · ¶16 · Long-term warming and its effect on the preirradiated cells. The outputs are not corrected for temperature."). Warming therefore masked part of the decline. That matters when the Apollo 15 preirradiated cell lost only 2.3 counts before correction. The bare cell may also respond differently. To ask whether warming explains its 30.2-count shortfall at Apollo 14, we need both cells' temperatures at both noons and the size and sign of each response.

<a id="theory-24.2.1-p23"></a>
A correction applied cell by cell can even change which one reads higher. One row of a NASA sample sheet from Apollo 15 lists two *covered* cells at the same instant [[4]](#sheet "NASA ALSEP Lunar Dust Detector sheet, frame 0351 · first row · Uncorrected and corrected outputs of the preirradiated (AX05) and ordinary (AX06) covered cells. The sheet prints no year."). Uncorrected, the preirradiated cell reads 29.83 mV and the ordinary one 31.36 mV. Corrected for temperature, they read 31.97 and 31.84 mV. The order flipped on paper, with no time passing on the Moon. The 0.13 mV gap need not mean anything, and these voltages cannot be compared with the noon counts.

<a id="theory-24.2.1-p24"></a>
Even a good correction leaves open *why* the cell was warm, since a dirty surface can also absorb and shed heat differently.

### Change the case

<a id="theory-24.2.1-p17"></a>
Now invent a different ending for Apollo 14. The three cells finish at 102.3, 95.2 and 81.7 counts, with sunlight and temperature as they were at the first noon and no shadow on the package. The gap between the bare and ordinary covered cells shrinks from 7.9 to 7.1 counts, which a shared loss allows. Each cell kept 90% of its own first reading, and one factor fits all three to the precision shown. Is it dust?

<a id="theory-24.2.1-p18"></a>
It could be an even coat that blocks a tenth of the light. It could be electronics whose gain has dropped by a tenth. Both predict the same numbers, as two different size distributions can [give the same readings](../climate/inverse-problems.md#theory-9.7.1-p4). To separate them, keep the light and temperature fixed. First make several passes that miss the glass, reading all three cells each time, to learn how far repeats scatter. Then rehearse the full cleaning, contact included, on a known-clean cover using the same mount and readout channel. Now clean the ordinary covered cell and read all three again. Clean the preirradiated cell's cover last. Assume that contact alone leaves the readings unchanged.

If dust alone caused the loss and each cleaning removes it completely, the readings in counts should follow this table. If the electronics alone caused the loss and their gain stays fixed, all three readings should stay at their starting values.

| Cell | Start | One cover clean | Both clean |
| --- | ---: | ---: | ---: |
| Bare | 102.3 | 102.3 | 102.3 |
| Ordinary | 95.2 | 105.8 | 105.8 |
| Preirradiated | 81.7 | 81.7 | 90.8 |

<a id="theory-24.2.1-p19"></a>
What if the electronics drift during cleaning? Suppose the cleaned cell goes from 95.2 to 110.8 counts while the untouched cells each rise by 5. Take away the shared 5 and the cleaned cell still gained 10.6. If the untouched cells rise by the same *percentage* instead, divide the cleaned reading by that shared factor before comparing. If they fit neither pattern, the run is unresolved.

<a id="theory-24.2.1-p31"></a>
Untouched cells cannot reveal a shift caused by touching the glass. Suppose pressing on a clean cover raises its own channel by 10.6 counts. That copies the first recovery in the table with no dust removed. So a gain points to removable material only if it exceeds both the scatter and any jump in the clean rehearsal. The predicted gains of 10.6 and 9.1 counts could both hide if repeated passes wander by 15. A null result counts against dust only if the expected gain was large enough to see and inspection confirmed a clean cover. A partial gain could mean clinging dust or a second cause.

<a id="theory-24.2.1-p20"></a>
Even a full recovery would not weigh the dust. In laboratory work with simulated lunar soil, the authors expected finer grains to block more light for the same mass. The measured dimming differed between a dusty glass slide under one lamp and a dusty cell under another [[5]](#katzan "Katzan, Brinker and Kress (1991) · printed pp. 5–6, PDF pp. 7–8, Fig. 5 · Grain size and two measures of dimming, taken under different lamps."). A mass needs a calibration for these cells and this dust.

<a id="theory-24.2.1-p21"></a>
> A falling output alone does not identify dust. A shared loss cannot reverse or widen the gap between two cells, even with a shared offset. At Apollo 14 and 15 the bare cell started ahead and finished behind, so something affected the two cells differently. Dust can be part of the loss, but these readings fix neither its share nor its mass.

<a id="theory-24.2.1-p22"></a>
Apollo 17 carried an instrument that listened for arrivals instead. Would counting events make dust any easier to recognize?

<a id="theory-24.2.2"></a>
## 24.2.2 LEAM events and competing interpretations

### What does one pulse say?

<a id="theory-24.2.2-p1"></a>
A pulse raises the same kind of question as a dim cell. Did a grain make it, or the instrument? Apollo 17's Lunar Ejecta and Meteorites experiment, LEAM, was built to catch fast cosmic dust and the debris it throws up. Its three sensors faced roughly east, straight up and roughly west. The east and up sensors each had two layers of thin film and wire grid, 5 cm apart, with a microphone plate behind [[6]](#leam-design "Berg, Richardson and Burton (1973) · pp. 16-3 to 16-4, 16-7, Fig. 16-6 · Sensor layout and pointing.") [[7]](#leam-counts "Berg, Wolf and Rhee (1976) · p. 233 · Directions of the three sensors.").

<a id="theory-24.2.2-p2"></a>
A fast grain makes a puff of charge at the front layer. If it reaches the second, the instrument times the delay between the two pulses. A slanting path is longer than one perpendicular to the films, so the delay alone does not give a speed. The film and grid strips that fire in each layer show where the grain crossed, and so its direction and path. The timing was designed for 2–72 km/s. The west sensor had no front film, so it could not time a grain [[6]](#leam-design "Berg, Richardson and Burton (1973) · pp. 16-4 to 16-5 · Time of flight, direction from the strips, design range and west sensor."). LEAM measured electrical and acoustic pulses. It never directly read a grain's charge or slow speed, or the mass that settled.

### What was recorded?

<a id="theory-24.2.2-p3"></a>
An *event* is one entry in LEAM's record, whereas the solar cells' telemetry counts measured signal strength. One event can hold several pulses, so events do not number the grains. The first long record covered 22 cycles of lunar day and night in 1973 and 1974, with the instrument on for 445 Earth days. It held 7,972 events. In 4,900 of them a film and its grid fired within a microsecond of each other. A timed flight needs *both* layers. In the east sensor, these paired events rose about tenfold as sunrise passed. The west sensor showed no significant rise, but it faced another way and lacked the front film, so it is no matched control. LEAM was off for about 8.3 Earth days of each lunar day to prevent overheating. Those hours tell us nothing about how often pulses arrived [[7]](#leam-counts "Berg, Wolf and Rhee (1976) · pp. 234–236, Fig. 2 · Exposure, event selection, sunrise pattern and daytime shutdown.").

### Two ways to make a pulse

<a id="theory-24.2.2-p4"></a>
From these observations, Berg and colleagues inferred that slow, highly charged surface dust caused essentially all of these events [[7]](#leam-counts "Berg, Wolf and Rhee (1976) · pp. 233, 237 · The authors' attribution to charged surface dust."). Later, a spare unit in the laboratory gave very large pulses, several to an event, for charged grains moving at about 30 m/s [[8]](#leam-spare "Berg, in Bates, Lauderdale and Kernaghan (1979) · p. 6-17 · Spare-unit response to slow charged grains."). LEAM *could* respond to slow dust. That does not show that lunar dust set it off.

<a id="theory-24.2.2-p5"></a>
O'Brien proposed another source, the instrument package itself. Some events came in bursts shorter than 0.6 s, and switching large currents had produced false signals in tests before flight. The station's heaters switched most often around sunrise and sunset [[9]](#leam-switching "O'Brien (2011) · Abstract · Bursts, preflight interference and heater timing."). Both explanations expect a busy sunrise, so timing alone cannot choose between them. A hot detector is a separate suspect, because it can make noise with nothing switching. It explains less well why the rise often began as much as 60 hours before sunrise, while LEAM held steady at 250 K, about −23 °C, until a few hours before sunrise [[7]](#leam-counts "Berg, Wolf and Rhee (1976) · p. 234 · Onset before sunrise and stable temperature."). The steady temperature does not tell us whether a heater was switching.

### Does the 1976 record settle it?

<a id="theory-24.2.2-p6"></a>
Grün and Horányi examined data from 1976. LEAM became very noisy when hot, so they kept 74.6 days at moderate temperature. One event had a time of flight. Another 19 were candidates for dust. Nine candidates fit random arrival, and ten fell in three bursts. The authors found no systematic link to the infrequent heater switches and no strong enhancement at sunrise or sunset [[10]](#leam-1976 "Grün and Horányi (2013) · Abstract and Tables 10–11 · Selected days, event classes, bursts and heater check.").

<a id="theory-24.2.2-p7"></a>
Do not divide each tally by its days and announce a decline. The two use different kinds of event and different parts of the lunar day. In the early record, events stayed frequent for 30 to 60 hours past sunrise [[7]](#leam-counts "Berg, Wolf and Rhee (1976) · p. 234 · Duration of the enhancement."). The later study defined sunrise by the instrument warming to −20 °C and kept only about 24 hours beyond it. The 1973–1974 data were no longer available to check with the same selection. The 1976 result weakens the heater explanation for 1976. It cannot tell us what made the earlier peak [[10]](#leam-1976 "Grün and Horányi (2013) · Abstract · Sunrise definition, unavailable earlier data and heater check.").

### Close the lid

<a id="theory-24.2.2-p8"></a>
How could a future detector separate outside dust from its own signals? Compare one sensor with its lid open and closed. Choose one type of event in advance, such as a film and grid firing together, and count only that. One *pair* is two dawns watched over the same interval around sunrise. Pick one of the two at random to run open and run the other closed. Match live time, detection threshold, temperature and heater switching. If the open run always came first, a detector that grew quieter with time would favor it with no dust at all. The closed runs serve as a [blank](../measurements/inlet-sampling.md#theory-10.1.2-p6), like filtered air in a particle counter.

<a id="theory-24.2.2-p13"></a>
Compare events per hour the detector was listening. Ten in two hours open and five in one hour closed both mean five per hour. Suppose events arrive independently at a constant average rate of one per hour, a Poisson process. A one-hour run still records none 37% of the time ($e^{-1}$). So one event open and none closed says little. Repeat with independent pairs. For each, record the live hours and event rate in both runs and whether open, closed or neither came out ahead. Report the ties. Two silent dawns favor neither lid position.

| Event rates | What to check |
| --- | --- |
| One short pair, one event open and none closed | Unresolved. Repeat with more pairs |
| No resolved difference across repeated pairs | Too little listening time, internal signals or interference that passes through the lid |
| Repeatable excess when open, none resolved when closed | A source the lid blocks |
| Repeatable excess when open, but a clear closed rate | Partial shielding or several sources |

<a id="theory-24.2.2-p9"></a>
Even a repeatable open excess is not proof of dust, because a lid can also block outside electric fields. LEAM did listen with its lids on. The mission report lists 60 hours of daylight and 60 hours of darkness, and the lids may have stayed shut until the second dawn [[6]](#leam-design "Berg, Richardson and Burton (1973) · pp. 16-7 to 16-9 · Background record and possible delay in opening the covers."). We found no closed-lid event total in the sources below, so that run cannot settle the question here.

### Put the controls together

<a id="theory-24.2.2-p10"></a>
So which solar cell would you use to measure dust? Neither one alone. Mount a bare cell beside two covered ones, one of them preirradiated. Match the Sun angle, avoid shadows and correct each output for that cell's temperature response. Then work in this order.

1. **Compare gaps.** Subtract the ordinary covered reading from the bare one at both noons, then divide the last gap by the first if it is clearly nonzero. Reject a shared loss if, beyond the measurement uncertainty, the ratio is zero, negative or above 1.
2. **Check all three cells.** Whatever step 1 shows, divide each last reading by that cell's own first. Equal fractions still leave both dust and electronics. If the fractions differ but the gap passes, find the factor and net offset from two cells with distinct first readings, then see whether they predict the third.
3. **Clean one cover.** Learn the scatter from passes that miss the glass, and the effect of contact from a rehearsal on a matched clean cover. Clean the ordinary cover and inspect it. Correct for shared drift only if the untouched cells agree on how it acts. A gain beyond the scatter and the rehearsal is your evidence for material on the glass.

<a id="theory-24.2.2-p14"></a>
Apollo's readings stop at the first two steps and lack the temperature correction, so they leave the dust share open. To report a mass, first calibrate the same kind of cell with weighed amounts of similar dust. To ask about grains still arriving, add a sensor whose lid can close. Run the paired dawns above, then test whether an outside electric field could produce the same open excess.

<a id="theory-24.2.2-p11"></a>
> A dim cell and a busy detector share a problem. Each signal has more than one possible cause. The case for dust grows when we change one thing, leave a matched control alone and see a response beyond any change they share.

<a id="theory-24.2.2-p12"></a>
What could a detector in orbit learn from grains that rise far above the surface? Follow a grain as it [strikes the detector aboard LADEE](ladee-impact-optical-limits.md#theory-24.3.1-p2).

[Part VII opening and symbols](../parts/part-v/index.md) · [Index for this part](../parts/part-v/subject-index.md)

## Sources

<a id="hollick"></a>
[1] M. Hollick and B. J. O'Brien (2013). Lunar weather measurements at three Apollo sites 1969–1976. *Space Weather* 11, 651–660. [doi:10.1002/2013SW000978](https://doi.org/10.1002/2013SW000978). Tables 1 and 2, Figs. 5–8 and ¶¶12, 16–23. The loss percentages, shared-loss test and readings with the fitted step added back are our calculations.
Return to [the opening](#theory-24.2-p1), [the cells](#theory-24.2.1-p5), [the Apollo 14 readings](#theory-24.2.1-p6), [Apollo 15](#theory-24.2.1-p12), [the August 1972 step](#theory-24.2.1-p13), [the residual](#theory-24.2.1-p15) or [the warming](#theory-24.2.1-p16).

<a id="bates"></a>
[2] J. R. Bates, S. C. Freden and B. J. O'Brien (1969). The Modified Dust Detector in the Early Apollo Scientific Experiments Package. In *Apollo 11 Preliminary Science Report*, NASA SP-214, chapter 10, pp. 199–201. [NASA scan](https://ntrs.nasa.gov/api/citations/19700000726/downloads/19700000726.pdf), PDF pp. 207–209. [Cells, noon shortfall and shadows, PDF p. 207](https://ntrs.nasa.gov/api/citations/19700000726/downloads/19700000726.pdf#page=207). [Output plot, PDF p. 208](https://ntrs.nasa.gov/api/citations/19700000726/downloads/19700000726.pdf#page=208).
Return to [the three cells](#theory-24.2.1-p1), [the noon shortfall](#theory-24.2.1-p2), [the preliminary ascent finding](#theory-24.2.1-p3) or [the shadows](#theory-24.2.1-p4).

<a id="ascent"></a>
[3] B. J. O'Brien, S. C. Freden and J. R. Bates (1970). Degradation of Apollo 11 Deployed Instruments because of Lunar Module Ascent Effects. *Journal of Applied Physics* 41, 4538–4541. [doi:10.1063/1.1658493](https://doi.org/10.1063/1.1658493). Abstract only.
Return to [the ascent losses](#theory-24.2.1-p3).

<a id="sheet"></a>
[4] NASA Space Science Data Coordinated Archive. *ALSEP Lunar Dust Detector*, digitized microfilm table, sample frame [a15_dust_71_mp11487_0351.jpg](https://nssdc.gsfc.nasa.gov/planetary/image/a15_dust_71_mp11487_0351.jpg), first row. From the Apollo 15 collection *Dust Detector Data Tables (Digitized)*, [PSPG-00926](https://nssdc.gsfc.nasa.gov/nmc/dataset/display.action?id=PSPG-00926), whose description lists the cells and the temperature correction. The sheet prints a day number but no year, and the 71 in the file name does not establish one.
Return to [the corrected row](#theory-24.2.1-p23).

<a id="katzan"></a>
[5] C. M. Katzan, D. J. Brinker and R. Kress (1991). The Effects of Lunar Dust Accumulation on the Performance of Photovoltaic Arrays. Space Photovoltaic Research and Technology Conference, NASA Lewis Research Center. [NASA record](https://ntrs.nasa.gov/citations/19910020924). Printed pp. 5–6, PDF pp. 7–8.
Return to [the calibration](#theory-24.2.1-p20).

<a id="leam-design"></a>
[6] O. E. Berg, F. F. Richardson and H. Burton (1973). Lunar Ejecta and Meteorites Experiment. In *Apollo 17 Preliminary Science Report*, NASA SP-330, chapter 16, pp. 16-1 to 16-9. [Archived scan](https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-a17leamcal/calibration/a17_psr_ch16_leam.pdf). [Sensor, p. 16-3](https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-a17leamcal/calibration/a17_psr_ch16_leam.pdf#page=4), [timing and direction, p. 16-4](https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-a17leamcal/calibration/a17_psr_ch16_leam.pdf#page=5), [design range, p. 16-5](https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-a17leamcal/calibration/a17_psr_ch16_leam.pdf#page=6) and [covers, p. 16-7](https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-a17leamcal/calibration/a17_psr_ch16_leam.pdf#page=8). See also [p. 16-8](https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-a17leamcal/calibration/a17_psr_ch16_leam.pdf#page=9) and [p. 16-9](https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-a17leamcal/calibration/a17_psr_ch16_leam.pdf#page=10) on the covers.
Return to [the sensors](#theory-24.2.2-p1), [the timing](#theory-24.2.2-p2) or [the closed lids](#theory-24.2.2-p9).

<a id="leam-counts"></a>
[7] O. E. Berg, H. Wolf and J. Rhee (1976). Lunar Soil Movement Registered by the Apollo 17 Cosmic Dust Experiment. *International Astronomical Union Colloquium* 31, 233–237. [doi:10.1017/S0252921100051757](https://doi.org/10.1017/S0252921100051757). Pages 233–237, Fig. 2.
Return to [the pointing directions](#theory-24.2.2-p1), [the early counts](#theory-24.2.2-p3), [the authors' conclusion](#theory-24.2.2-p4), [the onset before sunrise](#theory-24.2.2-p5) or [the duration](#theory-24.2.2-p7).

<a id="leam-spare"></a>
[8] O. E. Berg (1979). Lunar Ejecta and Meteorites. In J. R. Bates, W. W. Lauderdale and H. Kernaghan, *ALSEP Termination Report*, NASA RP-1036, pp. 6-16 to 6-17. [NASA record](https://ntrs.nasa.gov/citations/19790014808). [Spare-unit test, PDF p. 141](https://ntrs.nasa.gov/api/citations/19790014808/downloads/19790014808.pdf#page=141).
Return to [the laboratory response](#theory-24.2.2-p4).

<a id="leam-switching"></a>
[9] B. J. O'Brien (2011). Review of measurements of dust movements on the Moon during Apollo. *Planetary and Space Science* 59, 1708–1726. [doi:10.1016/j.pss.2011.04.016](https://doi.org/10.1016/j.pss.2011.04.016). Abstract only.
Return to [the switching explanation](#theory-24.2.2-p5).

<a id="leam-1976"></a>
[10] E. Grün and M. Horányi (2013). A new look at Apollo 17 LEAM data: Nighttime dust activity in 1976. *Planetary and Space Science* 89, 2–14. [doi:10.1016/j.pss.2013.10.005](https://doi.org/10.1016/j.pss.2013.10.005). Abstract and Tables 10–11.
Return to [the 1976 record](#theory-24.2.2-p6) or [the limits of comparing counts](#theory-24.2.2-p7).
