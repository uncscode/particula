---
description: Follow particles from fields, factories, rooms and vehicles to a measurement, and find the symbols and examples used in Part VI.
---

# VI · Aerosols and Human Activity

<a id="iv--aerosols-and-human-activity"></a>

*The Air We Shape*

**[Index for this part](subject-index.md)** · [Keywords](#keywords-by-question) · [Symbols](#symbols-in-context)

A counter samples a liter of cleanroom air and finds nothing. Could a particle
still land on the silicon wafer beside it? The counter samples a volume of air.
The wafer collects particles over an area for as long as it sits exposed.
Which of those observations would you need to explain a mark on the wafer?

Throughout this part, ask what a measurement can tell you about where particles
came from and where they went. Start with the difference between a stock
(how much is present) and a rate (how much moves per unit time). You will
also need to distinguish particle number from mass and a concentration from
the total amount in a volume. If you arrive from the measurement chapters,
start with the [counter and wafer](../../industry/cleanrooms-and-surface-contamination.md#theory-18.5-p1) and keep track of what each samples.

## Follow the air through a filter

For a single pass, first trace a particle through [a mat of fibers in Part I](../../clouds/particle-capture-filtration.md). Then start with the [room balance in VI.3.3](../../indoor/recirculation-connected-rooms.md#theory-19.3.1-p3). Trace one pass through
the loop. How much dust goes around the filter, and how much passes through
the medium? In the [cleanroom in VI.2.5](../../industry/cleanrooms-and-surface-contamination.md#theory-18.5.2-p10), one efficiency already
covers both paths. The cleanroom balance tracks particle number in seconds, while
the room balance tracks dust mass in hours. Follow the change in air concentration to the
[wafer during the exposure](../../industry/cleanrooms-and-surface-contamination.md#theory-18.5.2-p14). What else must change for more
particles to land in cleaner air?

Starting at the wafer? Read the [cleanroom balance](../../industry/cleanrooms-and-surface-contamination.md#theory-18.5.2-p11).
After the equation, follow the local filter loop back to the room. A [duct shared by two rooms](../../indoor/recirculation-connected-rooms.md#theory-19.3.1-p6)
raises a different question. How much dust did it deliver to the second room?

## Read in chapter order

In the Markdown sources, chapters 17, 18, 19 and 20 correspond to VI.1, VI.2, VI.3 and VI.4 respectively.

- **VI.1 · Agriculture.** Start [above a crop](../../agriculture/canopy-exchange.md#theory-17.1-p1). Rain can move a deposit
  between leaves and soil below the instrument. Follow the spray drops, look
  for evidence of later release and ask how gas from the field can supply
  particle mass.
- **VI.2 · Industry.** Follow [a wet drop into a dryer](../../industry/industrial-sprays-and-drying.md#theory-18.1-p1). Compare the
  powder with particles formed in hot gas or broken from rock. Trace what
  escapes a collector and what reaches a clean surface.
- **VI.3 · Indoor air.** Let [outdoor air enter a room](../../indoor/entry-air-exchange.md#theory-19.1-p1). A rise after
  airing could draw on a surface or another room. Once you know the size
  distribution, compare what a sampler selects with what deposits in airways.
- **VI.4 · Transportation.** Compare [two exhaust counts](../../transportation/exhaust-particles.md#theory-20.1-p1), then
  follow dust from the road into a street canyon. At the coast, ask how long
  the plume reached the monitor. Behind an aircraft, ask how long ice lasts.

## Keywords by question

- Where did the material go? [Leaf stock](../../agriculture/canopy-exchange.md#theory-17.1-p1), [spray drift](../../agriculture/spray-spectra.md#theory-17.2.2-p12),
  [resuspension of road dust](../../transportation/road-dust.md#theory-20.2.1-p1).
- Which sizes count? [Volume median diameter (VMD)](../../agriculture/spray-spectra.md#theory-17.2.1-p1),
  [inhalable fraction](../../indoor/inhalable-fractions-physical-deposition.md#theory-19.4.1-p5), [counter size limit](../../transportation/exhaust-particles.md#theory-20.1-p1).
- What cleared the air? [Collector efficiency](../../industry/industrial-collectors-and-emissions-accounting.md#theory-18.4.1-p2),
  [air exchange (ventilation)](../../indoor/entry-air-exchange.md#theory-19.1.1-p2), [filtered recirculation](../../indoor/recirculation-connected-rooms.md#theory-19.3.1-p3).
- What changed in the plume? [Carbon dioxide (CO₂) tracer](../../transportation/exhaust-particles.md#theory-20.1.1-p1),
  [marine background](../../transportation/ship-plumes.md#theory-20.4.2-p1), [contrail persistence](../../transportation/aircraft-contrails.md#theory-20.5.2-p15).

## Symbols in context

Read across to the section before carrying a symbol into another calculation.
Even the same unit can describe different quantities. For the collector bypass
fraction, expand the derivation of total escape in VI.2.4.

| Symbol | Local meaning | Unit | Definition |
| --- | --- | --- | --- |
| $b$ | Captured dust mass fraction bypassing the collector | dimensionless | [VI.2.4](../../industry/industrial-collectors-and-emissions-accounting.md#theory-18.4.2-p6) |
| $b$ | Vapor return rate coefficient | h⁻¹ | [VI.3.2](../../indoor/indoor-chemistry-surface-reservoirs.md#theory-19.2.1-p3) |
| $b$ | Airflow fraction bypassing the medium | dimensionless | [VI.3.3](../../indoor/recirculation-connected-rooms.md#theory-19.3.1-p3) |
| $B$ | Gross return of field residue on particles | mass units | [VI.1.3](../../agriculture/delayed-release.md#theory-17.3.2-p4) |
| $B$ | Nitrate family total | nmol/m³ | [VI.1.4](../../agriculture/agricultural-ammonia.md#theory-17.4.1-p6) |
| $B$ | Fraction of an ambient size class deposited in the trachea and bronchi | dimensionless | [VI.3.4](../../indoor/inhalable-fractions-physical-deposition.md#theory-19.4.2-p3) |
| $B$ | Marine background number concentration | cm⁻³ | [VI.4.4](../../transportation/ship-plumes.md#theory-20.4.2-p1) |
| $C$ | Cleanroom particle number per air volume | m⁻³ | [VI.2.5](../../industry/cleanrooms-and-surface-contamination.md#theory-18.5.1-p3) |
| $C$ | Indoor vapor mass per air volume | µg/m³ | [VI.3.2](../../indoor/indoor-chemistry-surface-reservoirs.md#theory-19.2.1-p2) |
| $C$ | Total dust mass per air volume | µg/m³ | [VI.3.3](../../indoor/recirculation-connected-rooms.md#theory-19.3.1-p1) |
| $D$ | Wet drop diameter | µm | [VI.2.1](../../industry/industrial-sprays-and-drying.md#theory-18.1.1-p2) |
| $D$ | Total deposition fit for a size class | dimensionless | [VI.3.4](../../indoor/inhalable-fractions-physical-deposition.md#theory-19.4.2-p3) |
| $f$ | Share of deposited mass landing first on leaves | dimensionless | [VI.1.1](../../agriculture/canopy-exchange.md#theory-17.1.2-p2) |
| $f$ | Original air volume fraction after mixing | dimensionless | [VI.1.4](../../agriculture/agricultural-ammonia.md#theory-17.4.1-p9) |
| $f$ | Multiplier of deposition speed at the wafer | dimensionless | [VI.2.5](../../industry/cleanrooms-and-surface-contamination.md#theory-18.5.2-p18) |
| $f$ | Local filter capture rate coefficient | h⁻¹ | [VI.3.3](../../indoor/recirculation-connected-rooms.md#theory-19.3.1-p3) |
| $f$ | Fraction of the hour in a plume | dimensionless | [VI.4.4](../../transportation/ship-plumes.md#theory-20.4.2-p1) |
| $J$ | Net downward flux above a crop | mg m⁻² day⁻¹ | [VI.1.1](../../agriculture/canopy-exchange.md#theory-17.1.1-p6) |
| $J$ | Net outward particulate transfer of field residue | mass units | [VI.1.3](../../agriculture/delayed-release.md#theory-17.3.2-p4) |
| $J$ | Net dust transfer rate between rooms | µg/h | [VI.3.3](../../indoor/recirculation-connected-rooms.md#theory-19.3.2-p3) |
| $J$ | Fraction of an ambient size class entering the nose or mouth | dimensionless | [VI.3.4](../../indoor/inhalable-fractions-physical-deposition.md#theory-19.4.2-p3) |
| $k$ | Local loss rate coefficient | h⁻¹ | [VI.3.3](../../indoor/recirculation-connected-rooms.md#theory-19.3.1-p5) |
| $K$ | Gas concentration product at dry salt equilibrium | (nmol m⁻³)² | [VI.1.4](../../agriculture/agricultural-ammonia.md#theory-17.4.2-p1) |
| $K$ | Collision kernel in hot gas | m³/s | [VI.2.2](../../industry/high-temperature-particle-synthesis.md#theory-18.2.1-p6) |
| $K$ | Total clean-air flow in the cleanroom | m³/s | [VI.2.5](../../industry/cleanrooms-and-surface-contamination.md#theory-18.5.2-p11) |
| $K$ | CO₂ mass per fuel mass | kg/kg | [VI.4.1](../../transportation/exhaust-particles.md#theory-20.1.1-p2) |
| $N_i$ | Number per air volume in size class $i$ | cm⁻³ | [VI.3.4](../../indoor/inhalable-fractions-physical-deposition.md#theory-19.4.1-p1) |
| $P$ | Particle penetration fraction at entry | dimensionless | [VI.3.1](../../indoor/entry-air-exchange.md#theory-19.1.1-p1) |
| $q$ | Airflow each way between rooms | m³/h | [VI.3.3](../../indoor/recirculation-connected-rooms.md#theory-19.3.2-p1) |
| $q$ | Sphere diameter divided by 1 µm | dimensionless | [VI.3.4](../../indoor/inhalable-fractions-physical-deposition.md#theory-19.4.1-p2) |
| $Q$ | Outdoor air supply | m³/h | [VI.3.1](../../indoor/entry-air-exchange.md#theory-19.1.1-p2) |
| $Q$ | Street exchange flow | m³/s | [VI.4.3](../../transportation/street-canyons.md#theory-20.3.2-p2) |
| $R$ | Released dust mass rate | dry mass per time (e.g. g/h) | [VI.2.4](../../industry/industrial-collectors-and-emissions-accounting.md#theory-18.4.2-p5) |
| $R$ | Cleanroom recirculation flow | m³/s | [VI.2.5](../../industry/cleanrooms-and-surface-contamination.md#theory-18.5.2-p10) |
| $R$ | Local room loop flow | m³/h | [VI.3.3](../../indoor/recirculation-connected-rooms.md#theory-19.3.1-p3) |
| $R$ | Respirable sampling target | dimensionless | [VI.3.4](../../indoor/inhalable-fractions-physical-deposition.md#theory-19.4.1-p5) |
| $S$ | Rate of dry mass accumulation in the collector | dry mass per time (e.g. g/h) | [VI.2.4](../../industry/industrial-collectors-and-emissions-accounting.md#theory-18.4.2-p5) |
| $S$ | Cleanroom particle source | particles/s | [VI.2.5](../../industry/cleanrooms-and-surface-contamination.md#theory-18.5.2-p10) |
| $v$ | Effective deposition speed at the wafer | mm/s | [VI.2.5](../../industry/cleanrooms-and-surface-contamination.md#theory-18.5.1-p4) |
| $\eta$ | Whole assembly efficiency by number | dimensionless | [VI.2.5](../../industry/cleanrooms-and-surface-contamination.md#theory-18.5.2-p10) |
| $\eta$ | Medium efficiency by dust mass | dimensionless | [VI.3.3](../../indoor/recirculation-connected-rooms.md#theory-19.3.1-p3) |
| $\lambda$ | Outdoor air exchange rate | h⁻¹ | [VI.3.1](../../indoor/entry-air-exchange.md#theory-19.1.1-p2) |
