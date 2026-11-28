# Atmospheric chemistry mechanism comparisons

Can reactions selected from the released catalog reproduce the concentrations
predicted by their source models? The existing NO + O₃ test checks isolated
gas kinetics against an analytical solution. Start with a coupled gas box,
then investigate sulfur oxidation and organic aerosol formation as independent
studies. [Catalog usage](../docs/guide/processes/gas-chemistry.md) ·
[Catalog qualification](../docs/studies/validation/condensation/gas-chemistry.md#reaction-catalog-checks)

## First comparison — York methane/CO box against AtChem

1. Reproduce the York reference run. Pin its mechanism, rate definitions,
   photolysis inputs, initial concentrations, temperature, pressure, humidity
   and integration interval. Record which concentrations are held fixed.
   Save the retrieval steps, input digests and reference time series.
   [York methane/CO case](https://mcm.york.ac.uk/MCM/atchemonline/sec2)
2. Lock the matching catalog reactions and list dependencies that prevent a
   native run, such as a prescribed photolysis frequency or a radical-family
   sum. Check each newly supported rate against the source at a common state
   before comparing integrated trajectories. Compare molar tendencies in
   mol m⁻³ s⁻¹ and document conversion from native gas mass per volume of air.
3. Compare OH, HO₂, NO and NO₂ separately, then NOₓ and selected products
   over the full interval. Refine the reference timestep and solver tolerances
   to set species-specific error bounds before scoring Particula. Report peak
   and time-resolved errors, including absolute errors near zero. Identify the
   first species and time that exceed a bound and compare the contributing
   reactions there. Report the backend and tested conditions with the result.

## Follow-up comparisons

| Question | Matched inputs | Evidence to publish |
| --- | --- | --- |
| When does E3SM’s net sulfur oxidation reproduce WACCM’s explicit SO₃ formation and hydration? | Pin both host rate routines and match initial SO₂, OH exposure, temperature, pressure, humidity and background oxygen treatment. | Compare host and native reaction rates, SO₂ loss and H₂SO₄ production over time. Account for transient SO₃ in WACCM and close the sulfur budget before adding condensation. [E3SM mechanism](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/chem_mech.in#L265-L284) · [WACCM mechanism](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/chem_mech.in#L1131-L1132) · [CAM rate routines](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90) |
| How much does the PMCAMx-SR aging scheme change predicted organic aerosol mass? | Replay the base and alternative SOAP schemes with common initial bin populations, OH exposure, dilution, volatility-bin properties and gas–particle partitioning. | Reproduce the published source coefficients first. Compare gas and particle mass by volatility bin and total particle organic mass over time. Distinguish aging transfers, production yields and dilution in the inventory. [Archived schemes](https://doi.org/10.5281/zenodo.4071362) · [PMCAMx-SR study](https://gmd.copernicus.org/articles/14/2041/2021/) |
| Which reactions can be removed from the MCM α-pinene network while preserving condensable-product formation? | Pin the full precursor export and match forcing across the intended oxidant and NOₓ conditions. Document radical-family membership, photolysis and any prescribed reservoirs. | Compare precursor decay, radical concentrations and condensable-product formation with the full precursor reference. Specify product volatility and partitioning before interpreting particle mass. Record solver time and memory for the tested network size. [York α-pinene mechanism](https://mcm.york.ac.uk/MCM/species/APINENE) |

Each study should record its selection lock, forcing, reference convergence
and the numerical values behind its figures. Qualify new rate laws on each
backend used for a scientific claim. For extensions to CAMx, WRF-Chem or CMAQ,
keep the host aerosol treatment, gas-to-bin mapping and lumped species identities
with the specific configuration being compared.
