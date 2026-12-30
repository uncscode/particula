---
theorySection: true
theorySymbols:
  e: local-vapor-pressure@theory-10.6.1-p3
  S: local-saturation-ratio@theory-10.6.1-p3
  T: local-temperature@theory-10.6.1-p5
  D: diameter@theory-10.6.1-p23
  r: local-kelvin-radius@theory-10.6.1-p4
  σ: local-surface-tension@theory-10.6.1-p5
  M: local-butanol-molar-mass@theory-10.6.1-p5
  R: local-molar-gas-constant@theory-10.6.1-p5
  ρ: local-liquid-density@theory-10.6.1-p5
  η: local-detection-efficiency@theory-10.6.1-p25
  N: number-concentration@theory-10.6.1-p18
  n: number-spectrum@theory-10.6.1-p23
  Q: local-counted-flow@theory-10.6.2-p1
  y: local-particle-count@theory-10.6.2-p1
  t: local-time@theory-10.6.2-p1
  λ: local-droplet-arrival-rate@theory-10.6.2-p2
  u: local-relative-uncertainty@theory-10.6.2-p13
  W: local-lambert-function@theory-10.6.2-p19
  δ: local-absolute-uncertainty@theory-10.6.2-p15
description: Grow particles of a few nanometers into droplets, learn why two counters report different totals for the same air, and correct a count for overlapping droplets, flow and chance.
---

# 10.6 Condensation particle counters and ultrafine counts

<a id="theory-10.6"></a>
<a id="theory-10.6-fig1"></a>
![Particles too small to see enter a warm stage that adds vapor and then a cold condenser. Vapor condenses on those that are large enough, and they grow into droplets that a laser beam counts one by one, each as a pulse. Smaller particles stay small and pass uncounted. Below, bars compare two counters in the same air, which holds 8,000 particles per cubic centimeter. The counter with a half size of 10 nm reports about 3,600, and the one with a half size of 3 nm about 7,400. The rest are missed.](../../images/condensation-counters/toc.svg)

<a id="theory-10.6-p1"></a>
When does a particle become a count? [Section 10.1](inlet-sampling.md#theory-10.1.4-p16) brought particles of a few nanometers through a tube and then invented the counter that met them. Particles that small scatter too little light to be seen one at a time, so a *condensation particle counter* grows them first. The sample picks up vapor in a warm stage and then cools. Vapor condenses on the particles that are large enough, and the droplets that form cross a laser beam. The *half size* of a counter is the diameter at which it counts half of the particles. Take air with 8,000 particles per cm³. Of these, 5,000 cluster around 6 nm in a group called the *nucleation mode*. In our calculated example, counter A, with a half size of 10 nm, should report about **3,600 cm⁻³**, and counter B, with a half size of 3 nm, about **7,400 cm⁻³**. Neither is broken. Their difference comes from every size that B counts better than A, so it is a clue to small particles and not a count of them. Each counter catches some particles below its half size and misses some above it, and the half size moves with the temperatures, the vapor and what the particles are made of. Before you compare two totals, find each half size and the material used to measure it, and check the flow that is actually counted. Raw pulse counts also need a correction for droplets that overlap in the beam, which a displayed concentration may already include.

## Knowledge graph

<a id="theory-10.6-fig2"></a>
![Concept map centered on the reported total, which is efficiency multiplied by the spectrum and added over all sizes. The example air holds 8,000 particles per cubic centimeter in a nucleation mode near 6 nm and a larger mode near 60 nm. Weighted areas give expected totals: 3,620 for counter A, with a half size of 10 nm, a further 3,750 as the excess of counter B, with 3 nm, and 630 missed by B. They compare totals, not single particles. Two boxes above set the half sizes. With the same warm stage, a colder cold stage raises the supersaturation, so vapor grows smaller particles and the half size falls. Seed material shifts it: 8.8 nm for silver and 10.0 nm for salt, each with a reported uncertainty of ±1 nm, in the same butanol counter. Water reverses the order. Supersaturation and the effect of the seed material both depend on the fluid. Two boxes below follow from the total. In one second the gap B minus A is 3,750 ± 760 with the nucleation mode and 20 ± 340 without it, mostly from flow error. Each B bar is drawn as a part as tall as A's total plus the excess. This compares totals and does not say which particles both counters detect. Interpreting the gap requires both efficiency curves, and a change of material can shift it. Two droplets in the beam at once read as one. Left uncorrected, this can widen the gap, as it does in this air. Bars proportional to the percentage lost show counter A losing 2% in this air and 19% at ten times the concentration. The larger loss is extrapolated past A's limit of 10,000 per cubic centimeter. At the bottom, count uncertainty has two parts. At 100 per cubic centimeter in one second, chance gives 2.5% for A at 1 L/min and 11% for B at 0.05 L/min, and it shrinks with longer averaging. Flow error, 5% for A and 10% for B, stays. More flow also means more overlap, and the uncertainty can hide a small gap. Temperature bars and particle sketches are schematic. The gap uncertainties treat the flow limits as one standard uncertainty each.](../../images/condensation-counters/graph.svg)

<a id="theory-10.6-p2"></a>
Start in the center. Each counter has an efficiency curve, the fraction it counts at each size. Multiply the number of particles at each size by that fraction, add over all sizes, and you have the counter’s total, about 3,620 cm⁻³ for A and 7,370 for B. The two panels above set the half sizes. A colder cold stage makes the vapor more *supersaturated*, meaning beyond what balances a flat liquid, so smaller particles can grow. The material of the particle, the *seed* of each droplet, shifts the half size too. Both effects depend on the fluid.

<a id="theory-10.6-p3"></a>
The lower panels ask what the two totals can tell us. Their gap is wide when our air holds its nucleation mode and nearly closed when it does not. Its ± is one standard uncertainty, if we count each flow limit as one. Droplets that overlap in the beam widen the gap in our air when left uncorrected, though not in every air. Counter A loses the larger share because it examines 1 L of air per minute and B only 0.05. At the bottom are two errors that can hide a small gap. Noise from too few counts shrinks with more flow or time, but an error in the flow itself stays however long we count. All of this starts with the vapor. How does it choose which particles to grow?

<a id="theory-10.6.1"></a>
## 10.6.1 Vapor activation and detection

<a id="theory-10.6.1-p1"></a>
Vapor favors larger particles, and two counters can set the cutoff differently. Let counters A and B sample the same air. In each, the sample passes a warm, wet stage, the *saturator*, where it fills with the vapor of butanol, an alcohol. The liquid that supplies the vapor is the *working fluid*. The sample then cools in a tube called the *condenser*. A nozzle sends it through a laser beam, and a light detector gives one electrical pulse per droplet [[1]](#cpc "Singh & Kuang (April 2024) · §8.0, p. 8, and §9.0, p. 9 · Saturator, condenser, nozzle, laser and detector of a butanol counter."). We assume a half size of 10 nm for counter A and 3 nm for B, an *ultrafine* counter. Their temperatures and flows come from two commercial instruments, the TSI 3772 [[2]](#m3772 "TSI (2007) · p. 6-2 and p. A-1 · Counted flow of 1.0 L/min, 16.67 cm³/s, with the saturator at 39 °C and the condenser at 22 °C.") and 3776 [[3]](#m3776 "TSI (2006) · p. 6-2 and p. A-1 · Aerosol flow of 0.05 L/min through the capillary, with the saturator at 39 °C and the condenser at 10 °C.").

<a id="theory-10.6.1-p23"></a>
The air is invented, a plausible case soon after new particles have formed. Its [spectrum](../properties/size-distributions.md#theory-3.1.1-p1) $n(D)$, in number per volume of air per unit of diameter $D$, is the sum of two [lognormal modes](../properties/modes-moments.md#theory-3.2.2-p1). $D$ is the [mobility diameter](../properties/equivalent-diameters.md#theory-3.4.2-p10). Both counters draw from one shared inlet and nothing is lost on the way, so the same spectrum enters both.

| | Value | Origin |
| --- | --- | --- |
| Nucleation mode | 5,000 cm⁻³, median 6 nm, geometric standard deviation 1.5 | Assumed |
| Aitken mode | 3,000 cm⁻³, median 60 nm, geometric standard deviation 1.8 | Assumed |
| Saturator, both counters | 39 °C | Manuals |
| Condenser | A 22 °C, B 10 °C | Manuals |
| Flow that is counted | A 1.0 L min⁻¹, B 0.05 L min⁻¹ | Manuals |

### Why grow the particle first?

<a id="theory-10.6.1-p2"></a>
Far below the wavelength of light, the power a sphere scatters falls as the [sixth power of its diameter](../optics/sphere-limits.md#theory-8.2.2-p1). A 10 nm particle scatters a million times less than a 100 nm particle of the same material. Growth removes that handicap. The droplets [grow](../thermodynamics/condensation-kinetics.md#theory-4.4.1-p2) to micrometers across, and to nearly the same size whatever they grew on [[2]](#m3772 "TSI (2007) · p. 6-1 and p. 8-12 · Droplets grow to several micrometers and to nearly one size, so pulse height carries no particle size."). So the pulse says that a particle was there, but not how large it was.

### How much vapor does a small drop need?

<a id="theory-10.6.1-p3"></a>
Compare the butanol vapor pressure in the air with the *saturation vapor pressure* $e_{\text{sat}}$, the value in balance with flat liquid butanol at the same temperature. Their ratio is the [saturation ratio](../thermodynamics/vapor-pressure.md#theory-4.1.1-p3) $S$, which Section 4.1 used for water. The cold wall takes both heat and vapor from the sample. With butanol the heat leaves faster, so $e_{\text{sat}}$ falls faster than the vapor is lost, $S$ climbs above 1 and the air is supersaturated [[3]](#m3776 "TSI (2006) · p. 5-5 · Butanol vapor becomes supersaturated as the flow cools in the condenser. P. 5-3 says water vapor diffuses faster than heat and needs a warm tube.") [[4]](#hering "Hering · slide 11 · Air’s thermal diffusivity is 0.215 cm²/s in this example, compared with 0.081 cm²/s for butanol vapor in air.").

<a id="theory-10.6.1-p4"></a>
A curved surface needs more vapor than a flat one, and a smaller drop needs more still. Section 4.1 measured this effect with a length, the [Kelvin radius](../thermodynamics/vapor-pressure.md#theory-4.1.3-eq1) $r_{\text{K}}$. Take a drop of pure butanol and ask at what diameter it balances the vapor around it. The answer is the *Kelvin diameter* $D_{\text{K}}$ [[5]](#sp "Seinfeld & Pandis (2016) · p. 421, Eqs. 10.84 and 10.86 · Critical radius of a pure drop, written per molecule, and the molar form of the Kelvin equation. We use molar quantities and double the radius.").

<a id="theory-10.6.1-eq1"></a>
[Equation 10.6.1.1](#theory-10.6.1-eq1) · Kelvin diameter of a pure drop, for $S>1$

$$
D_{\text{K}}=\frac{2r_{\text{K}}}{\ln S}=\frac{4\sigma M}{\rho RT\ln S}.
$$

<a id="theory-10.6.1-p5"></a>
For butanol, $\sigma$ is the surface tension in N m⁻¹, $M=0.07412$ kg mol⁻¹ the molar mass and $\rho$ the liquid density in kg m⁻³. $R$ is the gas constant and $T$ the temperature in K, shared by drop and vapor. The vapor is ideal, and the drop has the surface tension of bulk liquid, which is uncertain at a few nanometers. A smaller drop evaporates and a larger one grows, so $D_{\text{K}}$ is a threshold for pure drops. More vapor lowers it.

<details class="theory-proof">
<summary>Show full derivation · Why the balance is a threshold</summary>

<a id="theory-10.6.1-p6"></a>
Take [Equation 4.1.3.1](../thermodynamics/vapor-pressure.md#theory-4.1.3-eq1) for a pure liquid, so the activity is 1. Write $D_{\text{drop}}$ for the diameter of the drop, to keep it apart from the particle’s $D$, so its radius is $D_{\text{drop}}/2$. The drop balances vapor at a saturation ratio $S_{\text{eq}}(D_{\text{drop}})$. Compare that with the $S$ around it.

<a id="theory-10.6.1-eq2" tabindex="-1"></a>
[Equation 10.6.1.2](#theory-10.6.1-eq2) · Vapor needed and vapor present

$$
\begin{aligned}
\ln S_{\text{eq}}(D_{\text{drop}})&=\frac{2r_{\text{K}}}{D_{\text{drop}}},\\
\ln S-\ln S_{\text{eq}}(D_{\text{drop}})&=2r_{\text{K}}\left(\frac{1}{D_{\text{K}}}-\frac{1}{D_{\text{drop}}}\right).
\end{aligned}
$$

<a id="theory-10.6.1-p7"></a>
Setting $S_{\text{eq}}=S$ in the first line gives [Equation 10.6.1.1](#theory-10.6.1-eq1). The second line substitutes $\ln S=2r_{\text{K}}/D_{\text{K}}$. It is negative for $D_{\text{drop}}<D_{\text{K}}$, where the drop needs more vapor than is present and evaporates. It is positive for $D_{\text{drop}}>D_{\text{K}}$, where the drop grows, needs less vapor and keeps growing. A small push in either direction carries the drop away from $D_{\text{K}}$, so the balance is unstable.

</details>

<a id="theory-10.6.1-p8"></a>
How large can $S$ become when the sample passes from a warm stage to a cold one? It leaves the saturator, at temperature $T_{\text{hot}}$, with a vapor pressure of at most $e_{\text{sat}}(T_{\text{hot}})$. Nothing in the condenser is colder than its wall, at $T_{\text{cold}}$, so the saturation vapor pressure there is at least $e_{\text{sat}}(T_{\text{cold}})$. Divide the largest vapor pressure by the smallest saturation value. Counters that end in a warm tube, which we meet below, need a different limit.

<a id="theory-10.6.1-eq3"></a>
[Equation 10.6.1.3](#theory-10.6.1-eq3) · Ceiling on the saturation ratio, derived here

$$
S\le\frac{e_{\text{sat}}(T_{\text{hot}})}{e_{\text{sat}}(T_{\text{cold}})}.
$$

<a id="theory-10.6.1-p9"></a>
Particula supplies the Kelvin radius and evaluates a vapor-pressure fit, but we must provide the butanol constants. The fit is from NIST [[6]](#nist "NIST Chemistry WebBook · 1-Butanol, Antoine parameters · A = 4.54607, B = 1351.555, C = −93.34 in bar and K, for 295.8–391 K."). Its range starts at 22.65 °C, so the 22 °C value lies just outside it and the 10 °C value well outside. Surface tension follows a compiled table [[7]](#pubchem "PubChem, CID 263 · Surface tension 26.28 mN/m at 10 °C and 24.93 at 25 °C, credited to HSDB. We interpolate linearly for 22 °C."), and the two densities are assumed values near its 810 kg m⁻³. To reproduce the first diameter by hand, keep $R=8.31446$ J mol⁻¹ K⁻¹ and the unrounded ceiling ($S=3.31377279\ldots$). The result, 3.14499 nm, rounds to 3.14 nm. Rounding the ceiling to 3.31 first gives 3.15 nm.

```python
import numpy as np
import particula as par

BUTANOL_MOLAR_MASS = 0.07412  # kg/mol
PASCAL_TO_MMHG = 1 / 133.322387415


def butanol_vapor_pressure(temperature):
    """Return saturation vapor pressure in Pa from the NIST fit."""
    # Particula takes a for a fit in mmHg and returns Pa.
    return par.gas.get_antoine_vapor_pressure(
        a=4.54607 + np.log10(1e5 * PASCAL_TO_MMHG),  # bar to mmHg
        b=1351.555,
        c=93.34,  # Particula subtracts c, so NIST's -93.34 changes sign
        temperature=temperature,
    )


def kelvin_diameter(
    saturation_ratio, temperature, surface_tension, liquid_density
):
    """Return the equilibrium diameter in m of a pure butanol drop."""
    if saturation_ratio <= 1:
        raise ValueError("No drop is in balance unless saturation_ratio > 1.")
    kelvin_radius = par.particles.get_kelvin_radius(
        surface_tension, liquid_density, BUTANOL_MOLAR_MASS, temperature
    )
    return 2 * kelvin_radius / np.log(saturation_ratio)


hot = 39 + 273.15  # K
for cold_celsius, surface_tension, liquid_density in (
    (22, 0.0252, 808.0),  # °C, N/m, kg/m³
    (10, 0.0263, 817.0),
):
    cold = cold_celsius + 273.15
    ceiling = butanol_vapor_pressure(hot) / butanol_vapor_pressure(cold)
    diameter = kelvin_diameter(ceiling, cold, surface_tension, liquid_density)
    print(
        f"condenser {cold_celsius} °C: ceiling {ceiling:.2f}, "
        f"Kelvin diameter at ceiling and wall {diameter * 1e9:.2f} nm"
    )
```

```text
condenser 22 °C: ceiling 3.31, Kelvin diameter at ceiling and wall 3.14 nm
condenser 10 °C: ceiling 8.78, Kelvin diameter at ceiling and wall 1.87 nm
```

<a id="theory-10.6.1-p10"></a>
Counter B’s colder condenser allows more supersaturation and so smaller drops. Real air falls short of the ceiling, because vapor is also lost to the wall while the sample cools. A flow model puts the peak at 1.68 in the 3772 and 3.43 in the 3776 [[8]](#wlasits "Wlasits et al. (2020) · p. 3795, Table 4 · Calculated maximum saturation ratios. The text on that page gives 1.93 for the 3772. We use the table, which assigns 1.93 to another counter, the Airmodus A20, and lists the 3772 lowest, as the text also says. With 1.93, 7.3 nm would be 5.7 nm."). Work the first by hand. At 22 °C, $2r_{\text{K}}=4(0.0252)(0.07412)/[(808)(8.31446)(295.15)]=3.77\times10^{-9}$ m, or 3.77 nm. Then $D_{\text{K}}=3.77/\ln1.68=7.3$ nm. At 10 °C, $2r_{\text{K}}=4.05$ nm, and the 3776 gets $4.05/\ln3.43=3.3$ nm. We did not find the temperature at the peak, so both use the coldest possible one, and warmer liquid would give a smaller $D_{\text{K}}$. In the 3772 the modeled peak is half the ceiling, and the drop it can grow is more than twice as large.

<a id="theory-10.6.1-p24"></a>
Why not add vapor without limit? If $S$ is too high, butanol forms droplets with no particle inside, which is *homogeneous nucleation*. The counter then reports particles that do not exist. The best setting lies just below that point [[1]](#cpc "Singh & Kuang (April 2024) · §9.0, p. 9 · Too much supersaturation forms droplets without particles, and operation is best just below that limit.") [[3]](#m3776 "TSI (2006) · p. 5-1 · Droplets form without particles when the supersaturation is high enough."). To check, sample filtered air. The count should be zero [[1]](#cpc "Singh & Kuang (April 2024) · p. 11 · Check of the counter with filtered air.").

### Is that the size the counter sees?

<a id="theory-10.6.1-p11"></a>
Not exactly. The Kelvin diameter describes a drop of pure butanol, but a real drop starts on a seed. A seed that dissolves lowers the vapor pressure over the drop, as in [Section 4.1](../thermodynamics/vapor-pressure.md#theory-4.1.2-p1), so it can start to grow below the Kelvin diameter. A seed that does not dissolve must first be wetted, and one that the liquid wets poorly has to be larger. Shape and charge matter too [[8]](#wlasits "Wlasits et al. (2020) · p. 3788 · Soluble seeds follow Köhler theory and insoluble seeds heterogeneous nucleation theory. Size, shape, wettability and charge matter."). The flow model above, tied to measurements on silver, lets silver start to grow at 5.4 nm in the 3772 and 2.2 nm in the 3776 [[8]](#wlasits "Wlasits et al. (2020) · p. 3795, Table 4 · Calculated smallest neutral silver particles that activate."). Both lie below our cold-end estimates. The local temperature, the surface tension at this size and the liquid’s contact with silver are all uncertain, so we cannot say why. So keep three sizes apart. The Kelvin diameter describes a pure drop, the *activation onset* is the smallest particle that grows, and the half size is where the counter finds half. The two wall temperatures alone give neither of the last two.

<a id="theory-10.6.1-p25"></a>
The peak supersaturation is also found only on the axis of the condenser. Particles nearer the wall meet less vapor and must be larger [[9]](#tauber "Tauber et al. (2019) · p. 3667 · The maximum saturation ratio is confined to the centerline, so most particles meet a lower value."). A counter therefore has no sharp cutoff. It has a curve, the *detection efficiency* $\eta_{\text{det}}(D)$ of [Section 10.1](inlet-sampling.md#theory-10.1.2-p1), often called counting efficiency. It is the fraction that is counted, at each size, of the particles in the *counted stream*. That is the part of the sample sent on toward the beam, before any loss inside the counter. It can be less than the full inlet flow. Three things must happen before a particle is counted. It survives the passage inside the counter, it activates, and its droplet triggers the detector. The three factors below follow that order, each a fraction of the particles that passed the step before [[8]](#wlasits "Wlasits et al. (2020) · p. 3788, Eq. 1 · Total efficiency as sampling, activation and detection efficiencies, credited to Stolzenburg and McMurry (1991).").

<a id="theory-10.6.1-eq4"></a>
[Equation 10.6.1.4](#theory-10.6.1-eq4) · Three steps inside the counter

$$
\eta_{\text{det}}(D)=\eta_{\text{surv}}(D)\,\eta_{\text{act}}(D)\,\eta_{\text{opt}}(D).
$$

<a id="theory-10.6.1-p12"></a>
[Diffusion](../properties/brownian-motion.md#theory-3.5.1-eq1) to the inner walls causes most of the first loss, and a measured efficiency curve already includes it [[10]](#wied "Wiedensohler et al. (2012) · §3.3.4, p. 664 · Losses inside the counter are mainly diffusional and are contained in the measured counting efficiency."). Do not apply it a second time. The tube *ahead* of the counter is separate and brings its own [diffusion loss](inlet-sampling.md#theory-10.1.1-eq7). Unequal tubes would open a gap of their own between two counters. Counter B protects its smallest particles in two ways. A sheath of filtered, vapor-filled air holds the thin sample stream on the axis, where supersaturation is highest, and carries it through quickly [[11]](#ucpc "Singh & Kuang (August 2024) · §§8–9, pp. 8–9 · Sheathed capillary flow confines particles to the centerline and shortens their residence.").

### What moves the half size?

<a id="theory-10.6.1-p13"></a>
One laboratory sent four materials to several counters. The particles were dry and negatively charged. The table gives the half sizes for three of the materials, in nm. Here and in the map, ± on a half size is the uncertainty the paper states, not the width of the curve [[8]](#wlasits "Wlasits et al. (2020) · p. 3794, Table 3 · Half sizes by seed material for one unit of each model, with dry air and negatively charged particles. P. 3791 says uncertainties follow Gaussian error propagation. We found no stated confidence level."). The water counter replaces butanol with water, whose vapor diffuses faster than heat, so it supersaturates the air in a *warm* wet tube after a cool one [[8]](#wlasits "Wlasits et al. (2020) · p. 3790 · Conditioner and warm growth tube of water counters, needed because water vapor diffuses faster than heat."). Salt dissolves readily in water. Before reading the last row, guess which material the water counter counts best.

| Counter type | Silver | Table salt (NaCl) | Oxidized organic |
| --- | ---: | ---: | ---: |
| Butanol, 39 and 22 °C (TSI 3772, like A) | 8.8 ± 1.0 | 10.0 ± 1.0 | 6.7 ± 0.7 |
| Butanol, 39 and 10 °C (TSI 3776, like B) | 3.0 ± 0.3 | 4.0 ± 0.4 | 2.8 ± 0.3 |
| Water (TSI 3788) | 4.2 ± 0.2 | 2.1 ± 0.1 | 3.9 ± 0.2 |

<a id="theory-10.6.1-p14"></a>
In water, salt needs the smallest size, half that of silver, as its solubility suggests. In butanol the order turns around. Salt needs the largest size, clearly in the 3776, but in the 3772 the ranges for salt and silver overlap. So a half size belongs to a counter, a vapor *and* a material. The makers quote 10 and 2.5 nm for the two butanol models, measured with sucrose [[2]](#m3772 "TSI (2007) · p. A-1 · Half size of 10 nm for sucrose particles.") [[3]](#m3776 "TSI (2006) · p. A-1 · Half size of 2.5 nm for sucrose particles.").

<a id="theory-10.6.1-p26"></a>
Even one pairing is not settled. An earlier study found about 15 nm for salt in the 3772, read by eye from a reproduced figure [[1]](#cpc "Singh & Kuang (April 2024) · p. 11, Fig. 4 · Counting efficiency of the 3772 for silver and NaCl, reproduced from Hermann et al. (2007). We read the half size by eye."), against 10.0 nm in the table. The sources we read do not explain the gap. Moisture matters too. As the sample’s relative humidity rose from near 0 to 40%, the half size for neutral salt particles in a 3776 fell from about 3.7 to 2.0 nm [[9]](#tauber "Tauber et al. (2019) · p. 3665 · Half size for neutral NaCl in a TSI 3776 against sample relative humidity, with no such change for silver."). So quote a half size with its material, humidity and charge.

<a id="theory-10.6.1-p15"></a>
Temperature acts as expected. For silver, units run at a difference of 17 K had half sizes near 10–13 nm, and other units run at 25 K had about 7 nm [[10]](#wied "Wiedensohler et al. (2012) · p. 666, Fig. 3 · Counting efficiency of TSI 3010 and 3772 counters for silver at different temperature differences. We read the half sizes by eye, within about 0.5 nm. The average of the counters at 40 nm was defined as 100%."). These curves are relative, with the average of the counters at 40 nm set to 100%, so they do not give absolute efficiencies. The spread at 17 K came from different units, some of them of the same model. A calibration therefore belongs to one instrument, not to its model number. It has a hidden condition as well. The reference particles are counted by their electric current, which gives the right number only if each carries one charge [[10]](#wied "Wiedensohler et al. (2012) · p. 665 · Number from electrometer current requires singly charged particles.").

### What total does each counter report?

<a id="theory-10.6.1-p16"></a>
To turn half sizes into totals, we need the whole curve of each counter. Assume one simple rule for both. Up to a size $D_{\text{zero}}$, the *zero crossing*, nothing is counted. From there, each further step of $D_{50}-D_{\text{zero}}$ halves the fraction still missed, where $D_{50}$ is the half size. After one step half are missed, after two a quarter. A particle of size $D$ lies $(D-D_{\text{zero}})/(D_{50}-D_{\text{zero}})$ steps above the zero crossing, so the missed fraction is 2 to the minus that power. The counted fraction is the rest.

<a id="theory-10.6.1-eq5"></a>
[Equation 10.6.1.5](#theory-10.6.1-eq5) · Assumed efficiency curve

$$
\eta_{\text{det}}(D)=1-2^{-(D-D_{\text{zero}})/(D_{50}-D_{\text{zero}})}\qquad(D>D_{\text{zero}}).
$$

<a id="theory-10.6.1-p17"></a>
Counter A has $D_{\text{zero}}=7$ nm and $D_{50}=10$ nm, so it counts none at 7 nm, 1/2 at 10 and 3/4 at 13. Counter B has 2 and 3 nm. All four are chosen for the example, and neither curve is a measurement. A zero crossing is where an empirical curve for the whole counter meets zero, with survival, growth at every distance from the axis and detection folded in. It is not the activation onset, so the 5.4 nm for silver in the 3772 need not replace A’s 7 nm. Section 10.1 invented a different shape for its small-particle counter, which also had a half size of 10 nm. For real work, use the calibration of your own counter.

<a id="theory-10.6.1-p30"></a>
The shape does have a precedent. A 2026 preprint fits the same exponential to the measured efficiency of another counter, run on butanol and on a second liquid, and credits the form to earlier work [[12]](#kirchhoff "Kirchhoff et al. (2026), preprint · §3.4, p. 10, Eq. 3 · Fit A[1 − exp(ln 2 (B − D)/(C − B))] for a Sky-CPC 5411 with butanol and DMSO, credited to Wiedensohler et al. (2018), which we have not read. Their A is the plateau, B the zero crossing and C the size at half the plateau. The plateau of 0.8 is our example."). Only the shape is borrowed, so the preprint does not test our two curves. Its fit also has an adjustable plateau for large particles, and the fitted size marks *half the plateau*. Suppose A leveled off at 0.8 with the same 7 and 10 nm. It would count 40% at 10 nm and reach 50% only at 11.2 nm. For our example counters A and B, the half size is where half the particles are counted. Check how a published curve is scaled before interpreting its half size. We set the plateau to 1, where the two meanings agree, and the efficiency below the zero crossing to zero.

<a id="theory-10.6.1-p18"></a>
The counter cannot tell sizes apart, so it adds up everything it detects. Write $N_{\text{det}}$ for this *reported total*, the concentration we expect the counter to give if no two droplets overlap. A single reading scatters around it.

<a id="theory-10.6.1-eq6"></a>
[Equation 10.6.1.6](#theory-10.6.1-eq6) · Reported total

$$
N_{\text{det}}=\int_0^\infty\eta_{\text{det}}(D)\,n(D)\,dD.
$$

<a id="theory-10.6.1-p19"></a>
Estimate it first with a sharp cut at the half size. On a logarithmic scale 10 nm lies $\ln(10/6)/\ln1.5=1.26$ standard deviations above the median of the nucleation mode, so 10.4% of that mode, 520 cm⁻³, is larger. Nearly all of the Aitken mode is too, which makes 3,520 for A. The same step at 3 nm gives 7,780 for B. The gradual curves change this. At 6 nm A counts nothing, and B counts $1-2^{-4}=94\%$. Integrating them, with the code in [Section 10.6.2](#theory-10.6.2-p18), gives 3,622 for A and 7,369 for B, so B reads 3,747 higher.

<a id="theory-10.6.1-p27"></a>
The figure shows where that difference comes from. It needs a change of scale, because $n$ is a number per unit of $D$ and the axis is logarithmic. Let $N(D)$ be the number of particles smaller than $D$ per volume of air, which is not a counter’s total, so $dN=n\,dD$. Measure size against $D_0=1$ nm, so that each logarithm acts on a plain number. Then $dN=D\,n\,d\ln(D/D_0)=\ln10\;D\,n\,d\log_{10}(D/D_0)$. The figure plots $dN/d\log_{10}(D/\text{nm})=\ln10\;D\,n$, in cm⁻³ per decade. The code integrates $D\,n$ over the natural logarithm instead, which gives the same number of particles.

<a id="theory-10.6.1-fig1"></a>
![Number per decade of diameter, dN/dlog10(D/nm), against particle diameter from 1 to 1000 nm. A tall peak near 6 nm and a lower one near 60 nm are split into three efficiency-weighted areas, in particles per cubic centimeter. The A total is 3,622, nearly all of the larger mode and a little of the smaller one. The B excess over A is 3,747, most of the smaller mode. A thin strip of 631 along the small side is missed by B. The areas compare expected totals and do not say which counter detects a single particle. Curves of the fraction counted on a second axis pass one half at 3 nm for B and 10 nm for A.](../../images/condensation-counters/counted.svg)

[**Figure 10.6.1.1.**](#theory-10.6.1-fig1) Same air, two totals. Most of B’s excess over A lies in the nucleation mode, and B misses a strip at the small end. The areas are expected concentrations, and [equal areas hold equal numbers](../properties/size-distributions.md#theory-3.1.2-p2). They do not track single particles, since each counter draws its own sample. The solid curve is the assumed air. The dashed and dotted curves are the assumed efficiencies, and open circles mark the half sizes. All of it is calculated, with no measured points.

<a id="theory-10.6.1-p20"></a>
Is 3,747 the number of particles between 3 and 10 nm? The air holds 4,266 of them, so here the difference is 12% low. The difference adds up $(\eta_{\text{B}}-\eta_{\text{A}})\,n$ over *all* sizes, where the subscripts name the counters. Inside the band it collects only 3,492, because B misses some particles and A already counts others. Another 69 come from below 3 nm and 186 from above 10 nm, where B still counts better than A. To repeat these three, run the code with `diameter` limited to 3–10, 0.5–3 and 10–5000 nm. Different air can tip that balance the other way.

<a id="theory-10.6.1-p32"></a>
Now change the air or the material. Which changes move both totals while leaving their difference nearly unchanged?

| Case | Change to the code in Section 10.6.2 | A (cm⁻³) | B (cm⁻³) | B − A (cm⁻³) |
| --- | --- | ---: | ---: | ---: |
| Original | None | 3,622 | 7,369 | 3,747 |
| No nucleation mode | Modes `(aitken,)`, factor 1 | 2,980 | 3,000 | 20 |
| Other air, 9,500 cm⁻³ all at 11 nm | None. Multiply 9,500 by [Equation 10.6.1.5](#theory-10.6.1-eq5) at 11 nm | 5,730 | 9,481 | 3,752 |
| New material, half sizes 15 and 4 nm | A `half_size` 15, `zero_size` 10.5. B 4 and 8/3 | 3,027 | 6,714 | 3,687 |
| Only A shifts, half sizes 15 and 3 nm | A `half_size` 15, `zero_size` 10.5 | 3,027 | 7,369 | 4,342 |

Differences are taken before rounding. Each zero crossing moves in proportion to its half size.

<a id="theory-10.6.1-p21"></a>
Without the nucleation mode the counters nearly agree, so the difference looks like a sign of particles of a few nanometers. The third row spoils that reading. Its totals are higher, but its difference nearly matches the original, and no particle lies between 3 and 10 nm. B counts nearly everything at 11 nm, while A counts 60% and does not reach 95% until 20 nm. Compare the gap with B’s total. At 20 nm and above, A counts at least 95% and B at most 100%, so those sizes alone can explain an *expected* gap of at most 5% of B’s total. The original gap is 51% and the third row’s is 40%. Both require smaller particles under these assumed curves. A measured gap must also clear [its uncertainty](#theory-10.6.2-p24), which can be larger than that.

<a id="theory-10.6.1-p29"></a>
In the last two rows the air is the original, and only the counters’ response moves. We give A the older salt value of 15 nm, a deliberately large shift, and B the table’s 4 nm. Counter A drops by 16%, which could pass for cleaner air. When both counters shift, their losses nearly cancel in the difference. When only A shifts, the difference grows by 16%. So it can hold still or grow while the air stays the same.

<a id="theory-10.6.1-p22"></a>
Return to the original air and the original curves. B still misses 631 particles per cm³, and we know that number only because we invented the air. At 2 nm and below neither counter responds, so any number of particles could be there without changing either total. Just above, B sees a part. Adding 1,000 cm⁻³ at 2.5 nm would raise its total by 293 and leave A’s alone. When no efficiency exceeds 1, the expected total is a lower bound on the number in the air. A single reading is one only within its uncertainty, and only if no droplets form without particles. Neither says how many particles were missed. An upper bound needs an assumption about the spectrum where the counter is blind.

<a id="theory-10.6.1-p31"></a>
There is one more check. B’s curve lies nowhere below A’s, so A’s *expected* total cannot exceed B’s if both work as assumed. The U.S. Atmospheric Radiation Measurement (ARM) facility uses this comparison to test its counters [[1]](#cpc "Singh & Kuang (April 2024) · p. 6 · The 3772 concentration should be equal to or below that of the 3776."). Single readings can still reverse when the expected totals are close. [The next part](#theory-10.6.2-p23) shows why.

<a id="theory-10.6.1-p28"></a>
All of this supposes that we know how much air was counted and that each droplet gave its own pulse. When does that fail?

<a id="theory-10.6.2"></a>
## 10.6.2 Coincidence and counting uncertainty

<a id="theory-10.6.2-p1"></a>
A counter turns pulses into a concentration by dividing by the volume of air it examined. In a time $t$ it records $y$ pulses from a flow $Q_{\text{c}}$, so the raw reading is $N_{\text{raw}}=y/(Q_{\text{c}}t)$. Here $Q_{\text{c}}$ is the *counted flow*, the flow of the counted stream. For A it is the whole 1.0 L min⁻¹, or 16.67 cm³ s⁻¹. Counter B draws 0.3 or 1.5 L min⁻¹ at its inlet but counts only 0.05, or 0.833 cm³ s⁻¹ [[3]](#m3776 "TSI (2006) · p. 6-2 and p. A-1 · Inlet flows of 0.3 and 1.5 L/min and an aerosol flow of 0.05 L/min."). Divide by the inlet flow and the answer is at least six times too low.

### What if two droplets share the beam?

<a id="theory-10.6.2-p2"></a>
The detector sees one long pulse and counts one. This loss is *coincidence*, which [Section 10.1](inlet-sampling.md#theory-10.1.2-p1) set aside. Let droplets arrive independently at a steady average rate $\lambda=N_{\text{det}}Q_{\text{c}}$, in s⁻¹ (not a wavelength here), and let each stay in the beam for a *pulse time* $t_{\text{d}}$. A droplet starts a new pulse only if the beam is empty when it arrives, so each overlap also lengthens the pulse. The product $\lambda t_{\text{d}}$ is the *occupancy*, the average number of droplets in the beam. The chance that a droplet arrives to an empty beam is $\exp(-\lambda t_{\text{d}})$. A bar marks the average over many samples of equal length.

<a id="theory-10.6.2-eq1"></a>
[Equation 10.6.2.1](#theory-10.6.2-eq1) · Expected raw reading with overlapping droplets

$$
\bar N_{\text{raw}}=N_{\text{det}}\exp(-\lambda t_{\text{d}}),\qquad \lambda=N_{\text{det}}Q_{\text{c}}.
$$

<a id="theory-10.6.2-p3"></a>
The manual of the 3772 gives the same relation for its raw pulse output, with $t_{\text{d}}=0.35$ µs, up to 10,000 cm⁻³ [[2]](#m3772 "TSI (2007) · p. 6-3 · Actual concentration equals indicated concentration times exp(Na Q τp), with τp = 0.35 µs, for the pulse output up to 10⁴ cm⁻³."). We use that value for counter A. No source gave us one for B, so we assume 0.40 µs, the nominal width of its output pulse [[3]](#m3776 "TSI (2006) · p. 3-4 · Nominal output pulse width of 400 ns. Using it as the time a droplet occupies the beam is our assumption.").

<a id="theory-10.6.2-p6"></a>
There is a way around the pulse time. Both instruments measure their *live time* $t_{\text{live}}$, the part of $t$ during which the beam is empty, and divide by that instead of $t$ before they display a concentration [[2]](#m3772 "TSI (2007) · p. 6-2 · Live-time correction: total time minus the time the counter is blocked by one or more particles.") [[3]](#m3776 "TSI (2006) · p. 6-2 · The same live-time correction in the ultrafine counter."). A displayed concentration is therefore already corrected.

<a id="theory-10.6.2-eq2"></a>
[Equation 10.6.2.2](#theory-10.6.2-eq2) · Live-time estimate, for $t_{\text{live}}>0$

$$
\hat N_{\text{det}}=\frac{y}{Q_{\text{c}}\,t_{\text{live}}}.
$$

<a id="theory-10.6.2-p20"></a>
The hat marks an estimate from one record. It scatters around the expected $N_{\text{det}}$ and settles toward it as the counts build up. So ask of any number whether it is raw, displayed or expected. For A, an expected total of 10,000 cm⁻³ loses 5.7% and gives a raw reading of 9,433. A raw reading of 10,000 needs 6.4% added, which makes 10,640 and is past A’s stated range. A display of 10,000 needs nothing. Putting it through [Equation 10.6.2.1](#theory-10.6.2-eq1) would add a false 6.4%.

<details class="theory-proof">
<summary>Show full derivation · Overlap, live time and the way back from a raw reading</summary>

<a id="theory-10.6.2-p4"></a>
Independent arrivals at a steady rate follow a [Poisson distribution](inlet-sampling.md#theory-10.1.2-p5). The chance that none arrives during a time $t_{\text{d}}$ is $\exp(-\lambda t_{\text{d}})$. A droplet finds the beam empty exactly when none arrived in the $t_{\text{d}}$ before it. So of the $\lambda t$ droplets we expect, the fraction $\exp(-\lambda t_{\text{d}})$ start a pulse on average. Divide by $Q_{\text{c}}t$ to get [Equation 10.6.2.1](#theory-10.6.2-eq1). The beam is empty with the same probability at any moment, which gives the expected live time.

<a id="theory-10.6.2-eq3" tabindex="-1"></a>
[Equation 10.6.2.3](#theory-10.6.2-eq3) · Expected pulses and live time, the peak and the inverse

$$
\begin{aligned}
\bar y&=\lambda t\exp(-\lambda t_{\text{d}}),\\
\bar t_{\text{live}}&=t\exp(-\lambda t_{\text{d}}),\\
\frac{\bar y}{\bar t_{\text{live}}}&=\lambda=N_{\text{det}}Q_{\text{c}},\\
\frac{d}{d\lambda}\left[\lambda\exp(-\lambda t_{\text{d}})\right]&=(1-\lambda t_{\text{d}})\exp(-\lambda t_{\text{d}}),\\
N_{\text{det}}&=-\frac{W_0(-\bar N_{\text{raw}}Q_{\text{c}}t_{\text{d}})}{Q_{\text{c}}t_{\text{d}}}\qquad(\lambda t_{\text{d}}\le1).
\end{aligned}
$$

<a id="theory-10.6.2-p5"></a>
In the third line the exponentials cancel, so live time corrects the count without knowing $t_{\text{d}}$. This is a ratio of averages. One finite record has its own $y$ and $t_{\text{live}}$, and their ratio only estimates $\lambda$. The fourth line is zero at $\lambda t_{\text{d}}=1$. There the raw reading peaks at $\exp(-1)/(Q_{\text{c}}t_{\text{d}})$. For A that is 63,000 cm⁻³, reached when $N_{\text{det}}$ is 171,000.

<a id="theory-10.6.2-p19"></a>
The last line solves [Equation 10.6.2.1](#theory-10.6.2-eq1) for the concentration. Multiply that equation by $-Q_{\text{c}}t_{\text{d}}$ and write $x=\lambda t_{\text{d}}$ for the occupancy. Then $(-x)\exp(-x)=-\bar N_{\text{raw}}Q_{\text{c}}t_{\text{d}}$. The *Lambert function* $W$ is defined by $W(z)\exp[W(z)]=z$, so $-x=W(-\bar N_{\text{raw}}Q_{\text{c}}t_{\text{d}})$. Below the peak two real values fit. The branch $W_0$ is the one with $W\ge-1$, so $x\le1$ and we get the smaller concentration. At the peak, where $z=-\exp(-1)$, the branches meet at $x=1$. The curve is flat there, so a tiny change in the reading moves the answer a lot.

</details>

<a id="theory-10.6.2-p7"></a>
A raw pulse output has no live-time correction, so there we solve [Equation 10.6.2.1](#theory-10.6.2-eq1) for $N_{\text{det}}$. For A, $Q_{\text{c}}t_{\text{d}}=5.83\times10^{-6}$ cm³. In our air the equation turns the expected 3,622 cm⁻³ into a raw 3,546. Now pretend we know only the 3,546. As a first guess at the occupancy take $3{,}546\times5.83\times10^{-6}=0.0207$, and $3{,}546\exp(0.0207)=3{,}620$. Use 3,620 for the next guess and we are back at 3,622. The code does this in one step. SciPy’s `lambertw` solves equations in which an unknown multiplies its own exponential. For a single measured raw reading, the result is an estimate.

<a id="theory-10.6.2-p18"></a>
The code solves the equation for our air, for ten times the air, for that denser air without its nucleation mode, and for a burst of new particles alone. It stops where no answer exists. The formula for A is stated only up to 10,000 cm⁻³, so A’s values in the denser air are extrapolated. They show the trend and are not a usable correction.

```python
import numpy as np
from scipy.special import lambertw

counters = {  # nm, nm, cm³/s, s
    "A": {"half_size": 10, "zero_size": 7, "flow": 1000 / 60, "pulse": 0.35e-6},
    "B": {"half_size": 3, "zero_size": 2, "flow": 50 / 60, "pulse": 0.40e-6},
}
nucleation = (5000, 6, 1.5)  # cm⁻³, median nm, geometric standard deviation
aitken = (3000, 60, 1.8)


def detected_concentration(modes, half_size, zero_size):
    """Integrate the assumed efficiency over lognormal modes, in cm⁻³."""
    diameter = np.geomspace(0.5, 5000, 20001)  # nm
    spectrum = 0  # diameter * n(diameter), cm⁻³ per unit of ln(diameter)
    for number, median, geometric_deviation in modes:
        width = np.log(geometric_deviation)
        distance = np.log(diameter / median) / width
        spectrum += number * np.exp(-(distance**2) / 2) / width
    spectrum /= np.sqrt(2 * np.pi)
    steps = (diameter - zero_size) / (half_size - zero_size)
    efficiency = np.where(steps > 0, 1 - 2.0**-steps, 0)
    return np.trapezoid(spectrum * efficiency, np.log(diameter))


def pulses_per_volume(concentration, flow, pulse):
    """Return the uncorrected reading when droplets overlap."""
    occupancy = concentration * flow * pulse
    if not occupancy >= 0:
        raise ValueError("Occupancy cannot be negative.")
    return concentration * np.exp(-occupancy)


def correct_coincidence(reading, flow, pulse):
    """Return the smaller concentration that gives this raw reading."""
    scaled_reading = reading * flow * pulse
    peak = np.exp(-1)
    if np.isclose(scaled_reading, peak, rtol=1e-12, atol=0):
        return 1 / (flow * pulse)  # occupancy 1, where lambertw can fail
    if not 0 <= scaled_reading < peak:
        raise ValueError("No concentration gives this reading.")
    return -lambertw(-scaled_reading).real / (flow * pulse)


print("air               A       B     B-A | raw A   raw B     B-A | fixed B-A")
for label, modes, factor in (
    ("example", (nucleation, aitken), 1),
    ("example x10", (nucleation, aitken), 10),
    ("Aitken x10", (aitken,), 10),
    ("burst", ((50000, 6, 1.5),), 1),
):
    total, raw, fixed = [], [], []
    for counter in counters.values():
        flow, pulse = counter["flow"], counter["pulse"]
        concentration = factor * detected_concentration(
            modes, counter["half_size"], counter["zero_size"]
        )
        reading = pulses_per_volume(concentration, flow, pulse)
        total.append(concentration)
        raw.append(reading)
        fixed.append(correct_coincidence(reading, flow, pulse))
    print(
        f"{label:11s}{total[0]:8.0f}{total[1]:8.0f}"
        f"{total[1] - total[0]:8.0f} |"
        f"{raw[0]:6.0f}{raw[1]:8.0f}{raw[1] - raw[0]:8.0f} |"
        f"{fixed[1] - fixed[0]:8.0f}"
    )
```

```text
air               A       B     B-A | raw A   raw B     B-A | fixed B-A
example        3622    7369    3747 |  3546    7351    3805 |    3747
example x10   36216   73691   37475 | 29319   71903   42584 |   37475
Aitken x10    29804   29999     196 | 25048   29701    4653 |     196
burst          6413   43692   37279 |  6177   43060   36883 |   37279
```

<a id="theory-10.6.2-p8"></a>
In the example air, coincidence costs A 2.1% and B 0.25%. At ten times the concentration the formula gives 19% for A, extrapolated far past its limit, and 2.4% for B. Counter A loses the larger share because it sends twenty times as much air through the beam. The raw difference then reads 42,600 cm⁻³ instead of 37,500. The last column returns to the third only because one formula was applied and then undone, so it checks the arithmetic and not the instrument. The third row is worse. Only the mode centered at 60 nm remains, yet the raw readings differ by 4,650, where the reported totals differ by 196. Uncorrected coincidence can invent small particles.

<a id="theory-10.6.2-p9"></a>
The correction itself has an end. As the concentration rises, more droplets arrive but fewer of them find the beam empty. A’s raw reading climbs to a peak at an occupancy of 1 and then *falls*. Two concentrations then share one reading, and nothing in the reading says which. The code returns the smaller. Long before that point, trust the instrument’s stated limit. For A that is 10,000 cm⁻³. For B it is 300,000 cm⁻³ [[3]](#m3776 "TSI (2006) · pp. 6-1 and 6-3 · Single-particle counting to 3 × 10⁵ cm⁻³. Higher values are displayed but may miss the stated accuracy."), where our assumed pulse time gives a loss of 9.5%. A raw reading within the limit can still need its correction. Live time does not extend these limits. Above them, dilute the sample.

<a id="theory-10.6.2-p22"></a>
Does overlap always widen the gap? In our example A loses the larger *share*, but the gap depends on the *concentration* each counter misses. While the occupancy is small, the share lost is about $N_{\text{det}}Q_{\text{c}}t_{\text{d}}$, so the concentration missed is about $N_{\text{det}}^2Q_{\text{c}}t_{\text{d}}$. With our assumed pulse time for B, the product $Q_{\text{c}}t_{\text{d}}$ is 17.5 times larger for A. So B misses the higher concentration once its total exceeds $\sqrt{17.5}\approx4.2$ times A’s. In our air that ratio is 2.0, and the gap widens by 58 cm⁻³. Now take the burst in the last row, 50,000 cm⁻³ in the nucleation mode and no Aitken mode. The totals are 6,413 for A and 43,692 for B, both within the limits, and the ratio is 6.8. A loses 235 and B 632, so the raw gap *narrows*, from 37,279 to 36,883.

### How sure is the count?

<a id="theory-10.6.2-p10"></a>
At low concentration the problem is the opposite, too few counts. As [Section 10.1](inlet-sampling.md#theory-10.1.2-p5) showed, $y$ independent counts have a relative standard uncertainty of about $1/\sqrt y$. Counter B sees a twentieth of the air that A sees, so at the same concentration it needs twenty times as long for the same certainty. The table gives the expected number of arrivals, $N_{\text{det}}Q_{\text{c}}t$, and ignores overlap. The rule fails for a handful of counts. When we expect one droplet, 37% of samples receive none and report zero, though the air is not empty.

| Reported total (cm⁻³) | Time | A, counts | A, uncertainty | B, counts | B, uncertainty |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 1 s | 1,667 | 2.45% | 83 | 11% |
| 100 | 60 s | 100,000 | 0.32% | 5,000 | 1.4% |
| Example air | 1 s | 60,360 | 0.41% | 6,141 | 1.3% |

<a id="theory-10.6.2-p11"></a>
ARM’s handbooks print 2.5% and 10% for the first row, a close match [[1]](#cpc "Singh & Kuang (April 2024) · §7.3, p. 6 · Counting error of 2.5% at 100 cm⁻³ in 1 s for the 1 L/min counter.") [[11]](#ucpc "Singh & Kuang (August 2024) · §7.3, p. 7 · Counting error of 10% at 100 cm⁻³ in 1 s for a counted flow of 0.05 L/min."). Chance is not the only error, though. An error in the flow shifts every concentration by the same factor, however long we count.

<a id="theory-10.6.2-p13"></a>
Take the flow error as independent of the counting, and let the counts be many and the overlap small, so that $y$ is close to the number of arrivals. Write $u$ for a relative standard uncertainty (not the logarithm of size used in other sections), with $u_{\text{flow}}$ for the flow and $u_{\text{total}}$ for the two combined.

<a id="theory-10.6.2-eq4"></a>
[Equation 10.6.2.4](#theory-10.6.2-eq4) · Chance and flow together

$$
u_{\text{total}}=\sqrt{\frac1y+u_{\text{flow}}^2}.
$$

<a id="theory-10.6.2-p14"></a>
The two terms are equal at $y=1/u_{\text{flow}}^2$. For A the flow typically varies by up to 5% in the field [[1]](#cpc "Singh & Kuang (April 2024) · §7.3, p. 7 · Inlet flow is not measured online and typically varies by up to 5%."), and for B the manual allows 0.05 ± 0.005 L min⁻¹, or 10% [[3]](#m3776 "TSI (2006) · p. A-1 · Aerosol flow of 50 ± 5 cm³/min."). A limit is not a standard deviation, and we have no repeated flow measurements to give one. We take each limit as one standard uncertainty, which is cautious. Flow then dominates beyond 400 counts for A and 100 for B. At 100 cm⁻³ that takes 0.24 s and 1.2 s, and at 1 cm⁻³ a hundred times longer. Beyond that point, measuring the flow helps more than counting longer. Flow is not the whole error either. The makers state ±10% for the concentration from either counter within its limit [[2]](#m3772 "TSI (2007) · p. A-1 · Concentration accuracy of ±10% below 10⁴ cm⁻³.") [[3]](#m3776 "TSI (2006) · p. A-1 · Concentration accuracy of ±10% below 3 × 10⁵ cm⁻³.").

<a id="theory-10.6.2-p21"></a>
A measured flow lets us correct the reading. Suppose B reports 7,000 cm⁻³ for an assumed 0.05 L min⁻¹, and a flow meter finds 0.045. Less air was examined than we thought, so the concentration goes *up*, to $7{,}000\times0.05/0.045\approx7{,}780$ cm⁻³. This repairs only the volume. A flow far from its setting can also change the efficiency curve, and then the counter needs a new calibration.

<a id="theory-10.6.2-p15"></a>
Differences feel flow error most. To find the uncertainty of a gap, turn each relative uncertainty into an absolute one, in cm⁻³, and add the squares. Write $N_{\text{A}}$ and $N_{\text{B}}$ for the *expected* totals $N_{\text{det}}$ of the two counters, with the same subscripts on the counted flows. Let $\delta_{\text{gap}}$ be the absolute standard uncertainty of the *estimated* gap $\hat N_{\text{B}}-\hat N_{\text{A}}$. At low occupancy the exponential in [Equation 10.6.2.1](#theory-10.6.2-eq1) is nearly 1, so $\bar y\approx N_{\text{det}}Q_{\text{c}}t$ and the squared counting term $N_{\text{det}}^2/\bar y$ is about $N_{\text{det}}/(Q_{\text{c}}t)$.

<a id="theory-10.6.2-eq5"></a>
[Equation 10.6.2.5](#theory-10.6.2-eq5) · Uncertainty of the gap, with independent errors

$$
\begin{aligned}
\delta_{\text{gap}}^2\approx{}&\frac{N_{\text{A}}}{Q_{\text{A}}t}+(u_{\text{flow,A}}N_{\text{A}})^2\\
&+\frac{N_{\text{B}}}{Q_{\text{B}}t}+(u_{\text{flow,B}}N_{\text{B}})^2.
\end{aligned}
$$

<a id="theory-10.6.2-p24"></a>
In one second the example air gives 15 and 181 cm⁻³ for A’s counting and flow, and 94 and 737 for B’s. Together they make 765, so we expect to measure a gap of 3,747 ± 765 cm⁻³. A minute improves that only to ± 759, because most of it is B’s flow. Without the nucleation mode the gap is 20 ± 341 in one second and 20 ± 335 in a minute. In that air, with these flow errors, a measured gap of a few hundred is no evidence of small particles. These values cover counting and flow alone. Put the makers’ 10% in place of both flow terms and 765 becomes 827, while 341 becomes 427. The original gap still clears its uncertainty about 4.5 times over. The half sizes add an error of their own, which is not included.

<a id="theory-10.6.2-p23"></a>
Counting noise and flow errors can make A read above B even when both counters work properly. Imagine many pairs of counters with equal expected totals and independent, zero-mean normal errors in flow and counting. A reads above B in half of the pairs, and by more than one standard uncertainty of the gap in about 16%. Repeating a measurement on the same pair reduces the counting noise but leaves a fixed flow error in place. If a reversal persists, measure both flows, sample filtered air and check the calibrations.

### When should we trust the total?

<a id="theory-10.6.2-p16"></a>
Check the total against the range of each step. Pressure joins the conditions here, because the makers specify both instruments for inlet pressures of 75–105 kPa [[2]](#m3772 "TSI (2007) · p. A-1 · Inlet pressure range.") [[3]](#m3776 "TSI (2006) · p. A-2 · Inlet pressure range.").

| Step | Holds for | Outside that range |
| --- | --- | --- |
| [Kelvin diameter](#theory-10.6.1-eq1) | A drop of the pure working fluid, with $S$ above 1 | A guide to the trend only. Use a measured half size |
| [Ceiling on saturation ratio](#theory-10.6.1-eq3) | A saturator warmer than the condenser, with the sample passing from warm to cold | Does not describe water counters with a warm growth tube |
| Growth on particles only | $S$ below the limit where [drops form without particles](#theory-10.6.1-p24) | False counts. Filtered air no longer reads zero |
| Measured half size | One unit, temperature setting, inlet pressure, material, humidity and charge, with the plateau stated | Quote a range of half sizes and the totals they give |
| [Reported total](#theory-10.6.1-eq6) | Any spectrum, once the efficiency is known at every size it covers | If the curve is uncertain, quote a range. Particles at sizes with zero efficiency stay hidden |
| [Coincidence formula](#theory-10.6.2-eq1) | Raw pulses from steady, independent arrivals, with a known pulse time. A up to 10,000 cm⁻³. B’s pulse time is assumed | Leave a live-time display as it is. Above the instrument’s limit, dilute |
| Uncertainty of [a count](#theory-10.6.2-eq4) or [a gap](#theory-10.6.2-eq5) | Many independent counts, little overlap, independent flow errors, limits taken as standard uncertainties | Plumes scatter more than $1/\sqrt y$. A zero count does not mean zero concentration |

> A particle becomes a count when it survives the trip through the counter, the vapor grows it into a droplet, and that droplet reaches an empty beam and scatters enough light to trigger the detector. Suppose the same air enters two counters, coincidence is corrected and both flows are checked. Then a gap well beyond its uncertainty points to particles that one counter counts better than the other. It does not give their number or their exact sizes. Particles too small for either counter leave no trace in the gap or in the totals.

<a id="theory-10.6.2-p17"></a>
The total still hides the sizes. Counter A read lower in the new material, as it would in cleaner air. Sorting the particles by size before counting them shows *where* the loss falls, near the half size or at every size, though not by itself the cause. The next section asks [how an electric field sorts them](mobility-scans.md#theory-10.7-p1), and how a scan across voltages becomes a size distribution.

[Part III opening and symbols](../parts/part-ii/index.md) · [Index for Part III](../parts/part-ii/subject-index.md)

## Sources

<a id="cpc"></a>
[1] A. Singh and C. Kuang (April 2024). *Condensation Particle Counter (CPC) Instrument Handbook*. DOE/SC-ARM-TR-145. [ARM PDF](https://www.arm.gov/publications/tech_reports/handbooks/cpc_handbook.pdf). §7.3, pp. 6–7, §§8.0–9.0, pp. 8–9, and p. 11 with Fig. 4. The figure reproduces M. Hermann et al. (2007), *Journal of Aerosol Science* 38, 674–682, [doi:10.1016/j.jaerosci.2007.05.001](https://doi.org/10.1016/j.jaerosci.2007.05.001), which we cite as reproduced here and have not read. Return to [the two instruments](#theory-10.6.1-p1), [droplets without particles](#theory-10.6.1-p24), [calibrations that differ](#theory-10.6.1-p26), [the check between counters](#theory-10.6.1-p31), [counting error](#theory-10.6.2-p11) or [flow error](#theory-10.6.2-p14).

<a id="m3772"></a>
[2] TSI Incorporated (2007). *Model 3772/3771 Condensation Particle Counter Operation and Service Manual*. P/N 1980529, Revision C. [NOAA copy, two PDFs](https://downloads.psl.noaa.gov/psd3/cruises/CAPRICORN_2016/Investigator/CAPRICORN/CAPRICORN_Aerosols/Manuals/). Pp. 6-1 to 6-3, 8-12 and A-1. Return to [the two instruments](#theory-10.6.1-p1), [droplet size](#theory-10.6.1-p2), [the makers’ half sizes](#theory-10.6.1-p14), [the pulse time](#theory-10.6.2-p3), [live time](#theory-10.6.2-p6), [flow error](#theory-10.6.2-p14) or [the pressure range](#theory-10.6.2-p16).

<a id="m3776"></a>
[3] TSI Incorporated (2006). *Model 3776 Ultrafine Condensation Particle Counter Operation and Service Manual*. P/N 1980522, Revision B. [NOAA copy](https://downloads.psl.noaa.gov/psd3/cruises/CAPRICORN_2016/Investigator/CAPRICORN/CAPRICORN_Aerosols/Manuals/). Pp. 3-4, 5-1, 5-3, 5-5, 6-1 to 6-3, A-1 and A-2. Return to [the two instruments](#theory-10.6.1-p1), [supersaturated butanol](#theory-10.6.1-p3), [droplets without particles](#theory-10.6.1-p24), [the makers’ half sizes](#theory-10.6.1-p14), [the counted flow](#theory-10.6.2-p1), [the pulse time](#theory-10.6.2-p3), [live time](#theory-10.6.2-p6), [the concentration limit](#theory-10.6.2-p9), [flow error](#theory-10.6.2-p14) or [the pressure range](#theory-10.6.2-p16).

<a id="hering"></a>
[4] Susanne Hering. *Instrumentation for Ambient Ultrafine Particle Measurement*. Aerosol Dynamics Inc., [slide 11](https://www.aqmd.gov/docs/default-source/technology-research/ultrafine-particles-conference/session3_3_hering.pdf#page=11). Return to [heat and vapor transport](#theory-10.6.1-p3).

<a id="sp"></a>
[5] John H. Seinfeld and Spyros N. Pandis (2016). *Atmospheric Chemistry and Physics*, 3rd ed. [ISBN 9781118947401](https://books.google.com/books?vid=ISBN9781118947401). P. 421, Eqs. 10.84 and 10.86. Return to [the Kelvin diameter](#theory-10.6.1-p4).

<a id="nist"></a>
[6] National Institute of Standards and Technology. “1-Butanol.” *NIST Chemistry WebBook*, SRD 69. [Phase change data](https://webbook.nist.gov/cgi/cbook.cgi?ID=C71363&Mask=4). Antoine parameters for 295.8–391 K, credited to Kemme and Kreps (1969). Return to [the butanol constants](#theory-10.6.1-p9).

<a id="pubchem"></a>
[7] National Center for Biotechnology Information. “1-Butanol,” CID 263. *PubChem*. [Compound record](https://pubchem.ncbi.nlm.nih.gov/compound/263). Surface tension and density, credited to the Hazardous Substances Data Bank (HSDB). Return to [the butanol constants](#theory-10.6.1-p9).

<a id="wlasits"></a>
[8] P. J. Wlasits et al. (2020). “Counting on chemistry: laboratory evaluation of seed-material-dependent detection efficiencies of ultrafine condensation particle counters.” *Atmospheric Measurement Techniques* 13, 3787–3798. [doi:10.5194/amt-13-3787-2020](https://doi.org/10.5194/amt-13-3787-2020). Pp. 3788, 3790, 3791, 3794 and 3795, Eq. 1 and Tables 3–4. For the 3772’s peak saturation ratio we use Table 4 (1.68) and not the text of p. 3795 (1.93). Eq. 1 is credited to Stolzenburg and McMurry (1991), whom we cite as given here. Return to [the calculated peak](#theory-10.6.1-p10), [activation on real particles](#theory-10.6.1-p11), [the efficiency curve](#theory-10.6.1-p25) or [half sizes by material](#theory-10.6.1-p13).

<a id="tauber"></a>
[9] C. Tauber et al. (2019). “Humidity effects on the detection of soluble and insoluble nanoparticles in butanol operated condensation particle counters.” *Atmospheric Measurement Techniques* 12, 3659–3671. [doi:10.5194/amt-12-3659-2019](https://doi.org/10.5194/amt-12-3659-2019). Pp. 3665 and 3667. Return to [the efficiency curve](#theory-10.6.1-p25) or [calibrations that differ](#theory-10.6.1-p26).

<a id="wied"></a>
[10] Alfred Wiedensohler et al. (2012). “Mobility particle size spectrometers: harmonization of technical standards and data structure to facilitate high quality long-term observations of atmospheric particle number size distributions.” *Atmospheric Measurement Techniques* 5, 657–685. [doi:10.5194/amt-5-657-2012](https://doi.org/10.5194/amt-5-657-2012). §3.3.4, pp. 664–666, Fig. 3. Return to [losses inside the counter](#theory-10.6.1-p12) or [the temperature difference](#theory-10.6.1-p15).

<a id="ucpc"></a>
[11] A. Singh and C. Kuang (August 2024). *Ultrafine Condensation Particle Counter Instrument Handbook*. DOE/SC-ARM-TR-146. [OSTI record](https://www.osti.gov/biblio/1245986). §7.3, p. 7, and §§8–9, pp. 8–9. Return to [losses inside the counter](#theory-10.6.1-p12) or [counting error](#theory-10.6.2-p11).

<a id="kirchhoff"></a>
[12] Sarah Kirchhoff et al. (2026). “Evaluation of DMSO as Working Fluid in Condensation Particle Counters.” *EGUsphere*, preprint, discussion started 2 March 2026. [doi:10.5194/egusphere-2026-127](https://doi.org/10.5194/egusphere-2026-127). §3.4, p. 10, Eq. 3. DMSO is dimethyl sulfoxide. The equation is credited there to A. Wiedensohler et al. (2018), *Aerosol Science and Technology* 52, 146–164, [doi:10.1080/02786826.2017.1387229](https://doi.org/10.1080/02786826.2017.1387229), which we cite as given and have not read. Return to [the efficiency curve](#theory-10.6.1-p30).
