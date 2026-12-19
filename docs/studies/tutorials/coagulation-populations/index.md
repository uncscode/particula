# Coagulation across population representations

<a id="collisions-and-population-representation"></a>

Two size distributions can have different peak heights and still describe
the same number of particles. Before comparing collision losses, recover
the initial number density in m⁻³ from each population.

| What does the population store? | How to recover number density in one box |
| --- | --- |
| Count per size bin (discrete PMF) | Sum the counts and divide by the air volume in m³. |
| Number per metre of radius (continuous PDF) | Integrate over radius in metres and divide by the air volume. |
| Count per resolved slot | Sum the represented counts and divide by the air volume. Empty slots contribute zero. |

If you already have `particles.number_density`, read the value for your
box directly. Particula has applied the volume normalization.
[Population measures and units](../../../guide/processes/coagulation.md#native-kernel-and-rate-contract)

For a controlled comparison, start with the
[matched PMF and PDF calculation](coagulation_4_compared.py). The individual
bin and resolved tutorials use different initial populations. To isolate a
volume error, try the [two-volume replay](brownian_recipe.py). Doubling
both counts and volume leaves the density unchanged. After 10 s the two
boxes should show the same fractional number loss, about 72 parts per million.

## Choose a calculation

<!-- STUDY_LIST_START -->
- [Brownian coagulation in a PMF population](coagulation_1_pmf_pattern.py)
- [Brownian coagulation in a PDF population](coagulation_2_pdf_pattern.py)
- [Follow collisions through individual particles](coagulation_3_particle_resolved_pattern.py)
- [Compare coagulation after matching distribution units](coagulation_4_compared.py)
- [Does particle-number decay depend on representation?](coagulation_5_time_evolution.py)
- [Replay Brownian coagulation at two air volumes](brownian_recipe.py)
- [Check a Particula simulation on Google Colab](colab_brownian.py)
<!-- STUDY_LIST_END -->
