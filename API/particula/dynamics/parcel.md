# particula.dynamics.parcel

*module*

Closed, warm-cloud parcel with one soluble, size-resolved aerosol mode.

Mixing ratios use kg per kg dry air. Hydrostatic balance includes suspended
liquid loading. The dilute first law uses constant dry-air heat capacity and
latent heat, and neglects condensate volume, dry aerosol loading, sensible
heat of water, fallout and entrainment. Diffusion and thermal resistances act
in series with unit ventilation. Growth defaults to continuum transport.
Single-water CPU Radau can include interfacial resistances for vapor and
heat independently. See Rothenberg & Wang
(2016), doi:10.1175/JAS-D-15-0223.1, and Petters & Kreidenweis (2007),
doi:10.5194/acp-7-1961-2007. The concrete runner operates on parcel counts
and physical volume. Its binned number densities are counts divided by volume.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L1-L1)

## particula.dynamics.parcel.CP

*attribute* · *module attribute*

```python
CP = 1005.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L45-L45)

## particula.dynamics.parcel.FloatArray

*attribute* · *module attribute*

```python
FloatArray = NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L51-L51)

## particula.dynamics.parcel.LATENT

*attribute* · *module attribute*

```python
LATENT = 2500000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L46-L46)

## particula.dynamics.parcel.RD

*attribute* · *module attribute*

```python
RD = GAS_CONSTANT / MOLECULAR_WEIGHT_AIR
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L43-L43)

## particula.dynamics.parcel.RHO_W

*attribute* · *module attribute*

```python
RHO_W = 1000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L47-L47)

## particula.dynamics.parcel.RV

*attribute* · *module attribute*

```python
RV = GAS_CONSTANT / 0.01801528
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L44-L44)

## particula.dynamics.parcel.SIGMA

*attribute* · *module attribute*

```python
SIGMA = 0.072
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L48-L48)

## particula.dynamics.parcel.WATER_FACTOR

*attribute* · *module attribute*

```python
WATER_FACTOR = 4 * np.pi / 3 * RHO_W
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L49-L49)

## particula.dynamics.parcel._CONDUCTIVITY

*attribute* · *module attribute*

```python
_CONDUCTIVITY = get_thermal_conductivity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L395-L395)

## particula.dynamics.parcel._EQUILIBRIUM

*attribute* · *module attribute*

```python
_EQUILIBRIUM = _equilibrium
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L397-L397)

## particula.dynamics.parcel._FACTORS

*attribute* · *module attribute*

```python
_FACTORS = _equilibrium_factors
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L396-L396)

## particula.dynamics.parcel._GROWTH

*attribute* · *module attribute*

```python
_GROWTH = _water_growth
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L393-L393)

## particula.dynamics.parcel._INITIAL

*attribute* · *module attribute*

```python
_INITIAL = _initial_radii
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L398-L398)

## particula.dynamics.parcel._REFERENCE_RTOL

*attribute* · *module attribute*

```python
_REFERENCE_RTOL = 2e-10
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L50-L50)

## particula.dynamics.parcel._ROOT

*attribute* · *module attribute*

```python
_ROOT = brentq
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L399-L399)

## particula.dynamics.parcel._SATURATION

*attribute* · *module attribute*

```python
_SATURATION = _saturation_pressure
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L400-L400)

## particula.dynamics.parcel._TRANSPORT

*attribute* · *module attribute*

```python
_TRANSPORT = _water_transport
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L394-L394)

## particula.dynamics.parcel.ParcelInitialState

*class* · *dataclass*

```python
class ParcelInitialState
```

Initial physical state before equilibration at subsaturated humidity.

**Attributes**

- `dry_radius` (`FloatArray`) — Positive dry radius of each class (m).
- `number` (`FloatArray`) — Nonnegative represented particle count per class in the parcel.
- `kappa` (`float`) — Positive dimensionless hygroscopicity shared by the classes.
- `pressure` (`float`) — Initial pressure (Pa).
- `temperature` (`float`) — Initial temperature (K).
- `vapor` (`float`) — Initial vapor mixing ratio (kg/kg dry air).
- `dry_air_mass` (`float`) — Fixed dry air inventory (kg).
- `height` (`float`) — Initial altitude (m).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L54-L76)

### particula.dynamics.parcel.ParcelInitialState.dry_air_mass

*attribute* · *class attribute* · *instance attribute*

```python
dry_air_mass: float = 1.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L75-L75)

### particula.dynamics.parcel.ParcelInitialState.dry_radius

*attribute* · *instance attribute*

```python
dry_radius: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L69-L69)

### particula.dynamics.parcel.ParcelInitialState.height

*attribute* · *class attribute* · *instance attribute*

```python
height: float = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L76-L76)

### particula.dynamics.parcel.ParcelInitialState.kappa

*attribute* · *instance attribute*

```python
kappa: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L71-L71)

### particula.dynamics.parcel.ParcelInitialState.number

*attribute* · *instance attribute*

```python
number: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L70-L70)

### particula.dynamics.parcel.ParcelInitialState.pressure

*attribute* · *instance attribute*

```python
pressure: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L72-L72)

### particula.dynamics.parcel.ParcelInitialState.temperature

*attribute* · *instance attribute*

```python
temperature: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L73-L73)

### particula.dynamics.parcel.ParcelInitialState.vapor

*attribute* · *instance attribute*

```python
vapor: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L74-L74)

### particula.dynamics.parcel.ParcelInitialState.__init__

*method*

```python
def __init__(dry_radius: FloatArray, number: FloatArray, kappa: float, pressure: float, temperature: float, vapor: float, dry_air_mass: float = 1.0, height: float = 0.0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L0-L0)

## particula.dynamics.parcel.ParcelRK23

*class* · *dataclass*

```python
class ParcelRK23(_ParcelAdaptiveControls)
```

Bases: `particula.dynamics.parcel._ParcelAdaptiveControls`

Adaptive Warp controls for the embedded Bogacki–Shampine 3(2) pair.

rtol controls pressure, each class's liquid volume, vapor and temperature.
The relative scales include floors of 1e-8 in normalized pressure and
liquid/dry class volume, and 1e-12 kg/kg dry air for vapor.
min_step is the smallest permitted retry in seconds. max_trials bounds
all evaluated trials, including unused speculative Warp trials. A linearized
droplet relaxation limit also protects sensitivities near equilibrium.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L101-L111)

### particula.dynamics.parcel.ParcelRK23.max_trials

*attribute* · *class attribute* · *instance attribute*

```python
max_trials: int = 100000
```

Inherited from: `particula.dynamics.parcel._ParcelAdaptiveControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L85-L85)

### particula.dynamics.parcel.ParcelRK23.min_step

*attribute* · *class attribute* · *instance attribute*

```python
min_step: float = 1e-09
```

Inherited from: `particula.dynamics.parcel._ParcelAdaptiveControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L84-L84)

### particula.dynamics.parcel.ParcelRK23.rtol

*attribute* · *class attribute* · *instance attribute*

```python
rtol: float = 1e-05
```

Inherited from: `particula.dynamics.parcel._ParcelAdaptiveControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L83-L83)

### particula.dynamics.parcel.ParcelRK23.__init__

*method*

```python
def __init__(rtol: float = 1e-05, min_step: float = 1e-09, max_trials: int = 100000) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L0-L0)

### particula.dynamics.parcel.ParcelRK23.__post_init__

*method*

```python
def __post_init__()
```

Inherited from: `particula.dynamics.parcel._ParcelAdaptiveControls`

Reject invalid controller settings before device allocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L87-L98)

## particula.dynamics.parcel.ParcelROS3

*class* · *dataclass*

```python
class ParcelROS3(_ParcelAdaptiveControls)
```

Bases: `particula.dynamics.parcel._ParcelAdaptiveControls`

Adaptive third-order Rosenbrock solver with a second-order estimator.

Uses the coupled parcel Jacobian and explicit time derivative at each
trial. rtol, min_step (s) and max_trials use the ParcelRK23 scales.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L114-L120)

### particula.dynamics.parcel.ParcelROS3.max_trials

*attribute* · *class attribute* · *instance attribute*

```python
max_trials: int = 100000
```

Inherited from: `particula.dynamics.parcel._ParcelAdaptiveControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L85-L85)

### particula.dynamics.parcel.ParcelROS3.min_step

*attribute* · *class attribute* · *instance attribute*

```python
min_step: float = 1e-09
```

Inherited from: `particula.dynamics.parcel._ParcelAdaptiveControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L84-L84)

### particula.dynamics.parcel.ParcelROS3.rtol

*attribute* · *class attribute* · *instance attribute*

```python
rtol: float = 1e-05
```

Inherited from: `particula.dynamics.parcel._ParcelAdaptiveControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L83-L83)

### particula.dynamics.parcel.ParcelROS3.__init__

*method*

```python
def __init__(rtol: float = 1e-05, min_step: float = 1e-09, max_trials: int = 100000) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L0-L0)

### particula.dynamics.parcel.ParcelROS3.__post_init__

*method*

```python
def __post_init__()
```

Inherited from: `particula.dynamics.parcel._ParcelAdaptiveControls`

Reject invalid controller settings before device allocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L87-L98)

## particula.dynamics.parcel.ParcelStepStatistics

*class* · *dataclass*

```python
class ParcelStepStatistics
```

Controller counts and smallest/largest accepted timestep (s).

evaluated_trials includes speculative candidates discarded after the
controller changes step size. rejected_steps counts controller rejections.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L123-L135)

### particula.dynamics.parcel.ParcelStepStatistics.accepted_steps

*attribute* · *instance attribute*

```python
accepted_steps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L131-L131)

### particula.dynamics.parcel.ParcelStepStatistics.evaluated_trials

*attribute* · *instance attribute*

```python
evaluated_trials: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L135-L135)

### particula.dynamics.parcel.ParcelStepStatistics.maximum_step

*attribute* · *instance attribute*

```python
maximum_step: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L134-L134)

### particula.dynamics.parcel.ParcelStepStatistics.minimum_step

*attribute* · *instance attribute*

```python
minimum_step: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L133-L133)

### particula.dynamics.parcel.ParcelStepStatistics.rejected_steps

*attribute* · *instance attribute*

```python
rejected_steps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L132-L132)

### particula.dynamics.parcel.ParcelStepStatistics.__init__

*method*

```python
def __init__(accepted_steps: int, rejected_steps: int, minimum_step: float, maximum_step: float, evaluated_trials: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L0-L0)

## particula.dynamics.parcel.ParcelTrajectory

*class* · *dataclass*

```python
class ParcelTrajectory
```

Float64 samples, including the initial state, on the requested cadence.

time (s), height (m), pressure (Pa), temperature (K), volume (m³),
vapor and liquid (kg/kg dry air), and supersaturation (fraction above
saturation) each have one entry per time. wet_radius (m) has axes time
and class. updraft_gradient is the terminal liquid mixing ratio derivative
per m/s at fixed elapsed time, or None when unrequested. statistics
contains work counts and step extrema for adaptive Warp execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L138-L199)

### particula.dynamics.parcel.ParcelTrajectory.height

*attribute* · *instance attribute*

```python
height: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L151-L151)

### particula.dynamics.parcel.ParcelTrajectory.initial

*attribute* · *instance attribute*

```python
initial: ParcelInitialState
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L160-L160)

### particula.dynamics.parcel.ParcelTrajectory.liquid

*attribute* · *instance attribute*

```python
liquid: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L156-L156)

### particula.dynamics.parcel.ParcelTrajectory.pressure

*attribute* · *instance attribute*

```python
pressure: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L152-L152)

### particula.dynamics.parcel.ParcelTrajectory.statistics

*attribute* · *class attribute* · *instance attribute*

```python
statistics: ParcelStepStatistics | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L161-L161)

### particula.dynamics.parcel.ParcelTrajectory.supersaturation

*attribute* · *instance attribute*

```python
supersaturation: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L157-L157)

### particula.dynamics.parcel.ParcelTrajectory.temperature

*attribute* · *instance attribute*

```python
temperature: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L153-L153)

### particula.dynamics.parcel.ParcelTrajectory.time

*attribute* · *instance attribute*

```python
time: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L150-L150)

### particula.dynamics.parcel.ParcelTrajectory.updraft_gradient

*attribute* · *instance attribute*

```python
updraft_gradient: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L159-L159)

### particula.dynamics.parcel.ParcelTrajectory.vapor

*attribute* · *instance attribute*

```python
vapor: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L155-L155)

### particula.dynamics.parcel.ParcelTrajectory.volume

*attribute* · *instance attribute*

```python
volume: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L154-L154)

### particula.dynamics.parcel.ParcelTrajectory.wet_radius

*attribute* · *instance attribute*

```python
wet_radius: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L158-L158)

### particula.dynamics.parcel.ParcelTrajectory.__init__

*method*

```python
def __init__(time: FloatArray, height: FloatArray, pressure: FloatArray, temperature: FloatArray, volume: FloatArray, vapor: FloatArray, liquid: FloatArray, supersaturation: FloatArray, wet_radius: FloatArray, updraft_gradient: float | None, initial: ParcelInitialState, statistics: ParcelStepStatistics | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L0-L0)

### particula.dynamics.parcel.ParcelTrajectory.aerosol_at

*method*

```python
def aerosol_at(sample: int, *, dry_density: float) -> Aerosol
```

Return an independent native one-box snapshot at a time index.

The discrete particle lanes are dry material and water, respectively.
Supply dry material density (kg/m³) to convert the fixed dry volumes
to mass. Gas holds water vapor in kg/m³. The native box retains its
physical parcel volume and bin counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L163-L199)

## particula.dynamics.parcel._ParcelAdaptiveControls

*class* · *dataclass*

```python
class _ParcelAdaptiveControls
```

Shared local error tolerance and adaptive trial limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L79-L98)

### particula.dynamics.parcel._ParcelAdaptiveControls.max_trials

*attribute* · *class attribute* · *instance attribute*

```python
max_trials: int = 100000
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L85-L85)

### particula.dynamics.parcel._ParcelAdaptiveControls.min_step

*attribute* · *class attribute* · *instance attribute*

```python
min_step: float = 1e-09
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L84-L84)

### particula.dynamics.parcel._ParcelAdaptiveControls.rtol

*attribute* · *class attribute* · *instance attribute*

```python
rtol: float = 1e-05
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L83-L83)

### particula.dynamics.parcel._ParcelAdaptiveControls.__init__

*method*

```python
def __init__(rtol: float = 1e-05, min_step: float = 1e-09, max_trials: int = 100000) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L0-L0)

### particula.dynamics.parcel._ParcelAdaptiveControls.__post_init__

*method*

```python
def __post_init__()
```

Reject invalid controller settings before device allocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L87-L98)

## particula.dynamics.parcel._WaterGrowth

*class* · *dataclass*

```python
class _WaterGrowth
```

Raw class rates (m²/s) and the factors used to compute them.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L294-L304)

### particula.dynamics.parcel._WaterGrowth.activity

*attribute* · *instance attribute*

```python
activity: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L303-L303)

### particula.dynamics.parcel._WaterGrowth.conductivity

*attribute* · *instance attribute*

```python
conductivity: float | FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L302-L302)

### particula.dynamics.parcel._WaterGrowth.diffusion

*attribute* · *instance attribute*

```python
diffusion: float | FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L300-L300)

### particula.dynamics.parcel._WaterGrowth.dr2

*attribute* · *instance attribute*

```python
dr2: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L298-L298)

### particula.dynamics.parcel._WaterGrowth.equilibrium

*attribute* · *instance attribute*

```python
equilibrium: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L299-L299)

### particula.dynamics.parcel._WaterGrowth.kelvin

*attribute* · *instance attribute*

```python
kelvin: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L304-L304)

### particula.dynamics.parcel._WaterGrowth.resistance

*attribute* · *instance attribute*

```python
resistance: float | FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L301-L301)

### particula.dynamics.parcel._WaterGrowth.__init__

*method*

```python
def __init__(dr2: FloatArray, equilibrium: FloatArray, diffusion: float | FloatArray, resistance: float | FloatArray, conductivity: float | FloatArray, activity: FloatArray, kelvin: FloatArray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L0-L0)

## particula.dynamics.parcel._accommodation

*function*

```python
def _accommodation(value, name)
```

Require one dimensionless coefficient representable in float64.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L632-L643)

## particula.dynamics.parcel._check_history

*function*

```python
def _check_history(updraft, stop, initial, adaptive, gradient)
```

Validate coverage and the available forward integrations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L585-L596)

## particula.dynamics.parcel._cpu_reference

*function*

```python
def _cpu_reference(initial, wet, time, updraft, phase_exchange, *, heating_rate=0.0, rtol=_REFERENCE_RTOL, mass_accommodation=None, thermal_accommodation=None)
```

Integrate pressure, temperature, vapor and squared radii.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L415-L535)

## particula.dynamics.parcel._equilibrium

*function*

```python
def _equilibrium(radius, dry_radius, temperature, kappa, *, water_r3=None)
```

Evaluate the full κ-Köhler equilibrium saturation ratio.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L226-L231)

## particula.dynamics.parcel._equilibrium_factors

*function*

```python
def _equilibrium_factors(radius, dry_radius, temperature, kappa, *, water_r3: FloatArray | None = None)
```

Use carried liquid volume divided by 4π/3 (m³) when available.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L207-L223)

## particula.dynamics.parcel._initial_radii

*function*

```python
def _initial_radii(initial, *, observe=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L234-L291)

## particula.dynamics.parcel._parcel_heating_rate

*function*

```python
def _parcel_heating_rate(heating_rate, steps, initial, device)
```

Validate signed dry-air-specific power before dispatch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L612-L629)

## particula.dynamics.parcel._parcel_output_times

*function*

```python
def _parcel_output_times(steps, timestep, updraft)
```

Validate common parcel forcing and construct the output time grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L538-L557)

## particula.dynamics.parcel._radau_rtol

*function*

```python
def _radau_rtol(initial, device, cpu_rtol)
```

Limit relaxation to the single-water reference before dispatch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L599-L609)

## particula.dynamics.parcel._record_initial

*function*

```python
def _record_initial()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L403-L412)

## particula.dynamics.parcel._run_multivapor

*function*

```python
def _run_multivapor(initial, time, updraft, device, adaptive, phase_exchange, gradient)
```

Dispatch the explicit wet-state parcel after validating its controls.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L560-L582)

## particula.dynamics.parcel._saturation_pressure

*function*

```python
def _saturation_pressure(temperature)
```

Liquid-water saturation pressure (Pa), constant-L Clausius-Clapeyron.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L202-L204)

## particula.dynamics.parcel._water_growth

*function*

```python
def _water_growth(radius: FloatArray, dry: FloatArray, kappa: float, temperature: float | FloatArray, pressure: float | FloatArray, rh: float | FloatArray, saturation: float | FloatArray, *, water_r3: FloatArray | None = None, mass_accommodation: float | None = None, thermal_accommodation: float | None = None) -> _WaterGrowth
```

Evaluate squared-radius growth before phase switching or scaling.

Wet and dry radii (m) share a class axis and a dimensionless κ. Air
temperature (K), pressure (Pa), relative humidity RH and saturation vapor
pressure (Pa) may be scalar or aligned by class. Positive means growth.
Optional per-class water_r3 (liquid volume divided by 4π/3, m³) preserves
thin films when the wet radius rounds to the dry radius.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L341-L390)

## particula.dynamics.parcel._water_transport

*function*

```python
def _water_transport(radius, temperature, pressure, saturation, mass_accommodation, thermal_accommodation)
```

Return vapor diffusivity, heat conductivity and resistance (s/m²).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L307-L338)

## particula.dynamics.parcel.run_parcel

*function*

```python
def run_parcel(initial: ParcelInitialState | MultiVaporParcelInitialState, *, updraft: float | TabulatedUpdraft | CirrusWave, timestep: float, steps: int, device: str = 'cpu', gradient: bool = False, phase_exchange: bool = True, adaptive: ParcelRK23 | ParcelROS3 | None = None, cpu_rtol: float | None = None, heating_rate: float | FloatArray = 0.0, mass_accommodation: float | None = None, thermal_accommodation: float | None = None) -> ParcelTrajectory | MultiVaporParcelTrajectory
```

Advance a parcel under prescribed vertical velocity and external heat.

The default high-accuracy CPU Radau reference can take many internal
steps on slow lifts with many particles per kilogram of dry air. For
single-water parcels with a constant updraft, try device="warp:cpu",
adaptive=ParcelROS3().
Wind histories support CPU Radau and forward fixed-step Warp only.

Single-water CPU Radau optionally uses the zero-jump-length corrections
in the pyrcel model (Rothenberg & Wang, 2016, doi:10.1175/JAS-D-15-0223.1).
See https://pyrcel.readthedocs.io/en/latest/user_guide/sci_descr/.
For wet radius r (m), temperature T (K) and pressure p (Pa), replace
vapor diffusivity D (m²/s) and air conductivity K (W/(m K)) by
D / (1 + D sqrt(2π/(Rv T)) / (αm r)) and
K / (1 + K sqrt(2π/(Rd T)) / (αt r ρ cp)), respectively.
Use dilute air density ρ = p/(Rd T) (kg/m³), vapor and dry-air gas
constants Rv and Rd, and dry-air heat capacity cp (all J/(kg K)).
Each None keeps its bulk coefficient. A value of 1 still adds resistance.

**Parameters**

- `initial` (`ParcelInitialState | MultiVaporParcelInitialState`) — A subsaturated κ parcel or explicit multi-vapor wet classes. Multi-vapor input specifies each initial material and gas inventory.
- `updraft` (`float | TabulatedUpdraft | CirrusWave`) — Constant vertical velocity (m/s, positive upward), or a time-dependent wind for the single-water-species parcel. Histories cover all output times and support CPU Radau and fixed-step Warp. Each forcing knot splits a step; reported times retain their requested spacing.
- `timestep` (`float`) — Output spacing (s). Also the fixed Warp step by default.
- `steps` (`int`) — Positive number of intervals.
- `device` (`str`) (default: `'cpu'`) — 'cpu' selects the independent SciPy Radau reference. 'warp:cpu' or a CUDA device selects Warp execution.
- `gradient` (`bool`) (default: `False`) — Use Warp reverse mode for terminal liquid versus updraft.
- `phase_exchange` (`bool`) (default: `True`) — Enable signed condensation and latent feedback. A passive run retains the initial equilibrium water on each class.
- `adaptive` (`ParcelRK23 | ParcelROS3 | None`) (default: `None`) — Optional Warp RK23 or ROS3 controls. Internal steps end at the requested output times. The gradient follows the accepted discrete schedule.
- `cpu_rtol` (`float | None`) (default: `None`) — Relative local error tolerance for single-water CPU Radau, including wind histories. None retains 2e-10. The value after conversion to float64 must lie in [2e-10, 1e-7]. Component absolute tolerances scale in proportion to this value. Check the trajectory and water budget against the default.
- `heating_rate` (`float | FloatArray`) (default: `0.0`) — External power (W per kg dry air), positive for heating and negative for cooling. A finite scalar applies throughout. For a vector of shape (steps,), entry i applies from i * timestep to (i + 1) * timestep in elapsed seconds. Nonzero rates require single-water CPU Radau. External heat adds to pressure work and latent heating. Disabling phase exchange removes only the latent term. Use zero updraft for fixed pressure.
- `mass_accommodation` (`float | None`) (default: `None`) — Vapor sticking coefficient αm, dimensionless in (0, 1], or None for continuum vapor diffusion.
- `thermal_accommodation` (`float | None`) (default: `None`) — Heat exchange coefficient αt, dimensionless in (0, 1], or None for continuum heat conduction.

**Returns**

- (`ParcelTrajectory | MultiVaporParcelTrajectory`) — State histories and the requested Warp derivative.

**Raises**

- `ValueError` — Invalid state, backend, integration interval or trajectory.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel.py#L646-L842)
