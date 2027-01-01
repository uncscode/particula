# particula.execution.cpu_configuration

*module*

Non-executable identity for supported native CPU configurations.

GPU plans intentionally impose GPU-specific support limits. CPU restart uses
an exact signature of known CPU physics objects instead. The signature is data
only: callers supply the actual strategy when resuming, and no type named in a
file is imported or instantiated. Unknown custom physics is rejected.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_configuration.py#L1-L1)

## particula.execution.cpu_configuration.NATIVE_PROCESSES

*attribute* · *module attribute*

```python
NATIVE_PROCESSES = (MassCondensation, Coagulation, WallLoss, Dilution, Nucleation)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_configuration.py#L50-L56)

## particula.execution.cpu_configuration._CONFIGURATION_TYPES

*attribute* · *module attribute*

```python
_CONFIGURATION_TYPES = (EnvironmentForcing, *NATIVE_PROCESSES, MassMobility, BrownianCoagulationStrategy, ChargedCoagulationStrategy, CombineCoagulationStrategy, SedimentationCoagulationStrategy, TurbulentDNSCoagulationStrategy, TurbulentShearCoagulationStrategy, VanDerWaalsCoagulationStrategy, HardSphereKernelStrategy, CoulombDyachkov2007KernelStrategy, CoulombGatti2008KernelStrategy, CoulombGopalakrishnan2012KernelStrategy, CoulumbChahl2019KernelStrategy, DilutionStrategy, wl.SphericalWallLossStrategy, wl.CylindricalWallLossStrategy, wl.RectangularWallLossStrategy, wl.CoupledCylindricalWallLossStrategy, wl.CoupledRectangularWallLossStrategy, wl.CoupledSphericalWallLossStrategy, wl.ChargedWallLossStrategy, NucleationSourceConfig, NucleationSpeciesMap, NucleationCommitConfig, ExhaustionControls, ns.ActivationNucleationStrategy, ns.KineticNucleationStrategy, ns.ClosedInterval, ns.NucleationValidityDomain, ns.InjectionComposition, ns.FormationMetadata, cs.CondensationIsothermal, cs.CondensationIsothermalStaggered, cs.CondensationLatentHeat, CondensationSpeciesMap, ac.ActivityIdealMass, ac.ActivityIdealMolar, ac.ActivityIdealVolume, ac.ActivityKappaParameter, ac.ActivityNonIdealBinary, ac.ActivityBAT, su.SurfaceStrategyMass, su.SurfaceStrategyMolar, su.SurfaceStrategyVolume, vp.ConstantVaporPressureStrategy, vp.AntoineVaporPressureStrategy, vp.ClausiusClapeyronStrategy, vp.WaterBuckStrategy, vp.TableVaporPressureStrategy, vp.ArblasterLiquidVaporPressureStrategy, vp.LiquidClausiusHybridStrategy, lh.ConstantLatentHeat, lh.LinearLatentHeat, lh.PowerLawLatentHeat)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_configuration.py#L58-L115)

## particula.execution.cpu_configuration._excluded_attributes

*function*

```python
def _excluded_attributes(value, particles=None)
```

Return transient or non-CPU attributes omitted from CPU identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_configuration.py#L132-L178)

## particula.execution.cpu_configuration._freeze

*function*

```python
def _freeze(value, *, particles=None, viscosity_override=False)
```

Represent configuration as data, without retaining live objects.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_configuration.py#L181-L240)

## particula.execution.cpu_configuration._spherical_settling

*function*

```python
def _spherical_settling(strategy, particles)
```

Validate bin alignment before eliding the spherical default.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_configuration.py#L118-L129)

## particula.execution.cpu_configuration.condensation_identity

*function*

```python
def condensation_identity(strategy, *, dynamic_viscosity=None)
```

Retain all declared CPU transport, mapping and thermodynamic inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_configuration.py#L243-L245)

## particula.execution.cpu_configuration.cpu_process_identity

*function*

```python
def cpu_process_identity(process, *, particles=None)
```

Retain native configuration without imposing GPU capability limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_configuration.py#L248-L271)
