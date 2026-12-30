# particula.instruments

*module*

Read and interpret instrument measurements.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/__init__.py#L1-L1)

## particula.instruments.ARM_AEROSOL_INSTRUMENTS

*attribute* · *module attribute*

```python
ARM_AEROSOL_INSTRUMENTS = (ArmAerosolInstrument('aossmps.b1', 'Scanning mobility particle sizer', '3.0', (_SPECTRUM, _TOTAL), 'diameter_mobility', 'electrical_mobility'), ArmAerosolInstrument('aosnanosmps.b1', 'Nano scanning mobility particle sizer', '1.0', (_SPECTRUM, _TOTAL), 'diameter_mobility', 'electrical_mobility'), ArmAerosolInstrument('aosaps.b1', 'Aerodynamic particle sizer', '1.3', (_SPECTRUM, _TOTAL), 'diameter_aerodynamic', 'aerodynamic'), ArmAerosolInstrument('aosuhsas.b1', 'Ultra-high sensitivity aerosol spectrometer', '1.3', (_SPECTRUM, _TOTAL), 'diameter_optical', 'optical'), ArmAerosolInstrument('microaospops1m.b1', 'Portable optical particle spectrometer (micro-AOS)', '1.0', (Channel('dN_dlogDp', 'number_per_log10_diameter', '1/cm^3', False), _TOTAL), 'diameter_optical', 'optical'), ArmAerosolInstrument('aafpcasp.b1', 'Passive cavity aerosol spectrometer probe', '1.0', (Channel('size_distribution', 'number_per_bin', '1/cm^3'), Channel('total_number_concentration', 'number_concentration', '1/cm^3')), 'optical_diameter', 'optical'), ArmAerosolInstrument('aosopc.b1', 'Optical particle counter', '1.1', (Channel('total_N_conc', 'number_concentration', '1/cm^3', False))), ArmAerosolInstrument('aoscpcf.b1', 'Fine condensation particle counter', '4.0', (_CPC)), ArmAerosolInstrument('aoscpcuf.b1', 'Ultrafine condensation particle counter', '5.2', (_CPC)), ArmAerosolInstrument('aosccn1col.b1', 'Single-column cloud condensation nuclei counter', '3.9', _CCN), ArmAerosolInstrument('aosacsm.b1', 'Quadrupole aerosol chemical speciation monitor', '3.5', _SPECIES), ArmAerosolInstrument('aosacsmtofspec.b1', 'Time-of-flight aerosol chemical speciation monitor', '1.1', _SPECIES), ArmAerosolInstrument('aossp2bc60s.b1', 'Single-particle soot photometer', '1.2', (Channel('sp2_rbc_conc', 'refractory_black_carbon_mass_concentration', 'ng m-3'), Channel('sp2_cnts', 'number_per_bin', 'm-3')), 'bin'), ArmAerosolInstrument('aosaeth2spot.b1', 'Dual-spot aethalometer', '4.1', (Channel('equivalent_black_carbon', 'equivalent_black_carbon_mass_concentration', 'ng/m^3'))), ArmAerosolInstrument('aosnephdry.b1', 'Dry nephelometer', '3.5', _neph('Dry')), ArmAerosolInstrument('aosnephwet.b1', 'RH-scanning nephelometer', '3.4', _neph('Wet')), ArmAerosolInstrument('aoscaps3w.b1', 'Three-wavelength cavity attenuated phase shift monitor', '1.2', (*(Channel(Bext_{color}, 'extinction_coefficient', 'Mm-1') for color in ('B', 'G', 'R')), Channel('internal_pressure', 'pressure', 'torr', qc=False, optional=True), _CAPS_TEMPERATURE)), ArmAerosolInstrument('aosclap3w.c1', 'Continuous light absorption photometer', '1.3', tuple((Channel(Ba_{color}_CLAP3W_1, 'absorption_coefficient', '1/Mm') for color in ('B', 'G', 'R')))), ArmAerosolInstrument('aospsap3w.b1', 'Particle soot absorption photometer', '3.6', (*_PHOTOMETER, Channel('sample_flow_rate', 'volumetric_flow', 'L/min', optional=True), Channel('dilution_correction_factor', 'dilution_correction_factor', 'unitless', qc=False, optional=True))), ArmAerosolInstrument('aostaprgb.b1', 'Tricolor absorption photometer', '1.1', (*_PHOTOMETER, Channel('sample_flow_rate', 'volumetric_flow', 'liter/min', optional=True), Channel('active_spot_number', 'active_spot_number', 'count', qc=False, optional=True))), *(ArmAerosolInstrument(aosccn2col{column}.b1, Dual-column CCN counter, column {column.upper()}, '2.13', (*_CCN, Channel('temp_unstable', 'temperature_instability_flag', '1', False), Channel('seconds_after_transition', 'elapsed_time', 's', False))) for column in ('a', 'b')), ArmAerosolInstrument('aoshtdmakappa.c1', 'Humidified tandem differential mobility analyzer', '1.0', (Channel('dry_diameter_setting', 'dry_mobility_diameter', 'nm', False), Channel('dma_rh_avg', 'relative_humidity', '%'), Channel('growth_factor_calculated', 'peak_growth_factor', '1'), Channel('kappa_calculated', 'hygroscopicity_parameter', '1'))), ArmAerosolInstrument('csphotaodfiltqav3.a1', 'Cimel sun photometer, AERONET V3 Level 2.0', '1.1', tuple((channel for band in _CIMEL_BANDS_NM for channel in (Channel(aod_{band}, 'aerosol_optical_depth', '1', False), Channel(wavelength_{band}, 'wavelength', 'nm', False))))), ArmAerosolInstrument('aoscaps.b1', 'Single-wavelength CAPS extinction monitor', '1.1', (Channel('Bext_R', 'extinction_coefficient', 'Mm-1'), Channel('impactor_state', 'impactor_state', '1'), Channel('caps_pressure', 'pressure', 'Pa', qc=False, optional=True), _CAPS_TEMPERATURE)), ArmAerosolInstrument('aaffims.b1', 'Airborne fast integrated mobility spectrometer', '1.0', (Channel('number_concentration', 'reported_size_resolved_number_concentration', '1/cm^3', False), Channel('heated_flag', 'heated_sample_flag', '1', False)), 'geometric_diameter', 'geometric'))
```

Re-exported from: `particula.instruments.arm_aerosol_catalog`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol_catalog.py#L136-L386)

## particula.instruments.ArmAerosolInstrument

*class* · *dataclass*

```python
class ArmAerosolInstrument
```

Re-exported from: `particula.instruments.arm_aerosol_catalog`

One instrument configuration with its local measurement processing.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol_catalog.py#L31-L63)

### particula.instruments.ArmAerosolInstrument.axis

*attribute* · *class attribute* · *instance attribute*

```python
axis: str = ''
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol_catalog.py#L39-L39)

### particula.instruments.ArmAerosolInstrument.basis

*attribute* · *class attribute* · *instance attribute*

```python
basis: str = ''
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol_catalog.py#L40-L40)

### particula.instruments.ArmAerosolInstrument.channels

*attribute* · *instance attribute*

```python
channels: tuple[Channel, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol_catalog.py#L38-L38)

### particula.instruments.ArmAerosolInstrument.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol_catalog.py#L36-L36)

### particula.instruments.ArmAerosolInstrument.revision

*attribute* · *instance attribute*

```python
revision: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol_catalog.py#L37-L37)

### particula.instruments.ArmAerosolInstrument.stream

*attribute* · *instance attribute*

```python
stream: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol_catalog.py#L35-L35)

### particula.instruments.ArmAerosolInstrument.__init__

*method*

```python
def __init__(stream: str, name: str, revision: str, channels: tuple[Channel, ...], axis: str = '', basis: str = '') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol_catalog.py#L0-L0)

### particula.instruments.ArmAerosolInstrument.read

*method*

```python
def read(path: str | Path, *, keep_indeterminate: bool = False, pops_calibration: str | None = None) -> Measurement
```

Read the matching file with ACSM screening or POPS calibration.

Set keep_indeterminate=True for ACSM to retain flagged readings
when every set QC bit is assessed as Indeterminate.
For POPS, select "psl" (default) or "ammonium_sulfate" with
pops_calibration.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol_catalog.py#L42-L63)

## particula.instruments.ImmersionActivity

*class* · *dataclass*

```python
class ImmersionActivity
```

Re-exported from: `particula.instruments.frozen_wells`

Signed result at one temperature, with air at 0 °C and 101.32 kPa.

**Attributes**

- `sample_status` (`_Status`) — "missing", "censored", "zero", "partial" or "saturated".
- `blank_status` (`_Status`) — Same flags for the independent matched blank. A saturated blank leaves the comparison unresolved.
- `gross_mean_per_well` (`float | None`) — Sample equivalents per well, including background.
- `blank_mean_per_well` (`float | None`) — Background equivalents per well.
- `standard_l_per_well` (`float`) — Sampled standard liters represented by one well.
- `equivalents_per_standard_l` (`float | None`) — Signed excess per standard liter.
- `lower_per_standard_l` (`float | None`) — Lower pointwise count limit in the same units.
- `upper_per_standard_l` (`float | None`) — Upper limit, infinite for a saturated sample with an unsaturated measured blank.
- `compatible_with_zero` (`bool | None`) — Whether the signed interval contains zero.

Unavailable values are None, including means at saturation. A missing or
censored report on either side, or a saturated blank, leaves both limits
and compatibility unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L21-L51)

### particula.instruments.ImmersionActivity.blank_mean_per_well

*attribute* · *instance attribute*

```python
blank_mean_per_well: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L46-L46)

### particula.instruments.ImmersionActivity.blank_status

*attribute* · *instance attribute*

```python
blank_status: _Status
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L44-L44)

### particula.instruments.ImmersionActivity.compatible_with_zero

*attribute* · *instance attribute*

```python
compatible_with_zero: bool | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L51-L51)

### particula.instruments.ImmersionActivity.equivalents_per_standard_l

*attribute* · *instance attribute*

```python
equivalents_per_standard_l: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L48-L48)

### particula.instruments.ImmersionActivity.gross_mean_per_well

*attribute* · *instance attribute*

```python
gross_mean_per_well: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L45-L45)

### particula.instruments.ImmersionActivity.lower_per_standard_l

*attribute* · *instance attribute*

```python
lower_per_standard_l: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L49-L49)

### particula.instruments.ImmersionActivity.sample_status

*attribute* · *instance attribute*

```python
sample_status: _Status
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L43-L43)

### particula.instruments.ImmersionActivity.standard_l_per_well

*attribute* · *instance attribute*

```python
standard_l_per_well: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L47-L47)

### particula.instruments.ImmersionActivity.upper_per_standard_l

*attribute* · *instance attribute*

```python
upper_per_standard_l: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L50-L50)

### particula.instruments.ImmersionActivity.__init__

*method*

```python
def __init__(sample_status: _Status, blank_status: _Status, gross_mean_per_well: float | None, blank_mean_per_well: float | None, standard_l_per_well: float, equivalents_per_standard_l: float | None, lower_per_standard_l: float | None, upper_per_standard_l: float | None, compatible_with_zero: bool | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L0-L0)

## particula.instruments.Instrument

*class* · *dataclass*

```python
class Instrument
```

Re-exported from: `particula.instruments.instrument`

Read delimited exports that share one profile.

**Parameters**

- `profile` (`ProfileSource`) — Built-in profile ID, JSON or YAML file path, or profile mapping. Construction validates and stores a copy of the profile.
- `deployment` (`Deployment | None`) (default: `None`) — Instance, inlet, volume basis and calibration records.
- `registry` (`OperationRegistry`) (default: `OperationRegistry()`) — Trusted operations and reader implementations.
- `reader` (`str`) (default: `'delimited'`) — Registered reader name, defaulting to delimited text.

**Raises**

- `ProfileError` — The profile cannot be loaded or fails validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L29-L148)

### particula.instruments.Instrument._products

*attribute* · *class attribute* · *instance attribute*

```python
_products: dict[str, Measurement] = field(default_factory=dict, init=False, repr=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L51-L53)

### particula.instruments.Instrument.deployment

*attribute* · *class attribute* · *instance attribute*

```python
deployment: Deployment | None = field(default=None, kw_only=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L46-L46)

### particula.instruments.Instrument.profile

*attribute* · *instance attribute*

```python
profile: ProfileSource
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L44-L44)

### particula.instruments.Instrument.reader

*attribute* · *class attribute* · *instance attribute*

```python
reader: str = field(default='delimited', kw_only=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L50-L50)

### particula.instruments.Instrument.registry

*attribute* · *class attribute* · *instance attribute*

```python
registry: OperationRegistry = field(default_factory=OperationRegistry, kw_only=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L47-L49)

### particula.instruments.Instrument.__init__

*method*

```python
def __init__(profile: ProfileSource, *, deployment: Deployment | None = None, registry: OperationRegistry = OperationRegistry(), reader: str = 'delimited') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L0-L0)

### particula.instruments.Instrument.__post_init__

*method*

```python
def __post_init__() -> None
```

Resolve the supplied profile before reading any sources.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L55-L60)

### particula.instruments.Instrument.available_operations

*method*

```python
def available_operations(as_product: str) -> dict[str, dict]
```

Describe registered operations compatible with a bound product.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L138-L140)

### particula.instruments.Instrument.compatible_product

*method*

```python
def compatible_product(contract: FieldContract) -> Measurement
```

Choose a unique product that can fill a physical input role.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L121-L136)

### particula.instruments.Instrument.process

*method*

```python
def process(operation: str, version: str) -> MeasurementProcess
```

Look up a named measurement operation for explicit execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L146-L148)

### particula.instruments.Instrument.product

*method*

```python
def product(name: str) -> Measurement
```

Return the named product previously read for this instrument.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L117-L119)

### particula.instruments.Instrument.read

*method*

```python
def read(source: str | PathLike[str], *, as_product: str | None = None, **limits: int) -> Measurement
```

Read one export into memory using this instrument's profile.

**Parameters**

- `source` (`str | PathLike[str]`) — Path to the delimited instrument export.
- `as_product` (`str | None`) (default: `None`) — Optional unique name for later role binding.
- `**limits` (`int`) (default: `{}`) — Optional chunk, record and batch limits accepted by MeasurementReader.

**Returns**

- (`Measurement`) — Measurement with scans in the profile's output units, source
- (`Measurement`) — diagnostics and the import manifest.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L62-L115)

### particula.instruments.Instrument.register_process

*method*

```python
def register_process(process: MeasurementProcess) -> None
```

Expose a trusted versioned process on this instrument's registry.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L142-L144)

## particula.instruments.MobilitySizer

*class* · *dataclass*

```python
class MobilitySizer(Instrument)
```

Bases: `particula.instruments.instrument.Instrument`

Re-exported from: `particula.instruments.mobility_sizer`

Read an electrical-mobility sizer export with a configurable profile.

**Parameters**

- `profile` (`ProfileSource`) (default: `'smps-aim'`) — Import profile accepted by Instrument. The default AIM number export uses mobility diameter in metres and number concentration per decade of diameter in particles per cubic metre.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/mobility_sizer.py#L12-L22)

### particula.instruments.MobilitySizer.profile

*attribute* · *class attribute* · *instance attribute*

```python
profile: ProfileSource = 'smps-aim'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/mobility_sizer.py#L22-L22)

### particula.instruments.MobilitySizer._products

*attribute* · *class attribute* · *instance attribute*

```python
_products: dict[str, Measurement] = field(default_factory=dict, init=False, repr=False)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L51-L53)

### particula.instruments.MobilitySizer.deployment

*attribute* · *class attribute* · *instance attribute*

```python
deployment: Deployment | None = field(default=None, kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L46-L46)

### particula.instruments.MobilitySizer.reader

*attribute* · *class attribute* · *instance attribute*

```python
reader: str = field(default='delimited', kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L50-L50)

### particula.instruments.MobilitySizer.registry

*attribute* · *class attribute* · *instance attribute*

```python
registry: OperationRegistry = field(default_factory=OperationRegistry, kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L47-L49)

### particula.instruments.MobilitySizer.__init__

*method*

```python
def __init__(profile: ProfileSource = 'smps-aim', *, deployment: Deployment | None = None, registry: OperationRegistry = OperationRegistry(), reader: str = 'delimited') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/mobility_sizer.py#L0-L0)

### particula.instruments.MobilitySizer.__post_init__

*method*

```python
def __post_init__() -> None
```

Inherited from: `particula.instruments.instrument.Instrument`

Resolve the supplied profile before reading any sources.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L55-L60)

### particula.instruments.MobilitySizer.available_operations

*method*

```python
def available_operations(as_product: str) -> dict[str, dict]
```

Inherited from: `particula.instruments.instrument.Instrument`

Describe registered operations compatible with a bound product.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L138-L140)

### particula.instruments.MobilitySizer.compatible_product

*method*

```python
def compatible_product(contract: FieldContract) -> Measurement
```

Inherited from: `particula.instruments.instrument.Instrument`

Choose a unique product that can fill a physical input role.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L121-L136)

### particula.instruments.MobilitySizer.process

*method*

```python
def process(operation: str, version: str) -> MeasurementProcess
```

Inherited from: `particula.instruments.instrument.Instrument`

Look up a named measurement operation for explicit execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L146-L148)

### particula.instruments.MobilitySizer.product

*method*

```python
def product(name: str) -> Measurement
```

Inherited from: `particula.instruments.instrument.Instrument`

Return the named product previously read for this instrument.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L117-L119)

### particula.instruments.MobilitySizer.read

*method*

```python
def read(source: str | PathLike[str], *, as_product: str | None = None, **limits: int) -> Measurement
```

Inherited from: `particula.instruments.instrument.Instrument`

Read one export into memory using this instrument's profile.

**Parameters**

- `source` (`str | PathLike[str]`) — Path to the delimited instrument export.
- `as_product` (`str | None`) (default: `None`) — Optional unique name for later role binding.
- `**limits` (`int`) (default: `{}`) — Optional chunk, record and batch limits accepted by MeasurementReader.

**Returns**

- (`Measurement`) — Measurement with scans in the profile's output units, source
- (`Measurement`) — diagnostics and the import manifest.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L62-L115)

### particula.instruments.MobilitySizer.register_process

*method*

```python
def register_process(process: MeasurementProcess) -> None
```

Inherited from: `particula.instruments.instrument.Instrument`

Expose a trusted versioned process on this instrument's registry.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L142-L144)

## particula.instruments.ParticleCounter

*class* · *dataclass*

```python
class ParticleCounter(Instrument)
```

Bases: `particula.instruments.instrument.Instrument`

Re-exported from: `particula.instruments.particle_counter`

Read a particle counter export with a configurable profile.

**Parameters**

- `profile` (`ProfileSource`) (default: `'cpc-3010'`) — Import profile accepted by Instrument. The default 3010 logger profile reports detector count rate in counts per second and logger temperature in kelvin.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/particle_counter.py#L12-L22)

### particula.instruments.ParticleCounter.profile

*attribute* · *class attribute* · *instance attribute*

```python
profile: ProfileSource = 'cpc-3010'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/particle_counter.py#L22-L22)

### particula.instruments.ParticleCounter._products

*attribute* · *class attribute* · *instance attribute*

```python
_products: dict[str, Measurement] = field(default_factory=dict, init=False, repr=False)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L51-L53)

### particula.instruments.ParticleCounter.deployment

*attribute* · *class attribute* · *instance attribute*

```python
deployment: Deployment | None = field(default=None, kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L46-L46)

### particula.instruments.ParticleCounter.reader

*attribute* · *class attribute* · *instance attribute*

```python
reader: str = field(default='delimited', kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L50-L50)

### particula.instruments.ParticleCounter.registry

*attribute* · *class attribute* · *instance attribute*

```python
registry: OperationRegistry = field(default_factory=OperationRegistry, kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L47-L49)

### particula.instruments.ParticleCounter.__init__

*method*

```python
def __init__(profile: ProfileSource = 'cpc-3010', *, deployment: Deployment | None = None, registry: OperationRegistry = OperationRegistry(), reader: str = 'delimited') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/particle_counter.py#L0-L0)

### particula.instruments.ParticleCounter.__post_init__

*method*

```python
def __post_init__() -> None
```

Inherited from: `particula.instruments.instrument.Instrument`

Resolve the supplied profile before reading any sources.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L55-L60)

### particula.instruments.ParticleCounter.available_operations

*method*

```python
def available_operations(as_product: str) -> dict[str, dict]
```

Inherited from: `particula.instruments.instrument.Instrument`

Describe registered operations compatible with a bound product.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L138-L140)

### particula.instruments.ParticleCounter.compatible_product

*method*

```python
def compatible_product(contract: FieldContract) -> Measurement
```

Inherited from: `particula.instruments.instrument.Instrument`

Choose a unique product that can fill a physical input role.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L121-L136)

### particula.instruments.ParticleCounter.process

*method*

```python
def process(operation: str, version: str) -> MeasurementProcess
```

Inherited from: `particula.instruments.instrument.Instrument`

Look up a named measurement operation for explicit execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L146-L148)

### particula.instruments.ParticleCounter.product

*method*

```python
def product(name: str) -> Measurement
```

Inherited from: `particula.instruments.instrument.Instrument`

Return the named product previously read for this instrument.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L117-L119)

### particula.instruments.ParticleCounter.read

*method*

```python
def read(source: str | PathLike[str], *, as_product: str | None = None, **limits: int) -> Measurement
```

Inherited from: `particula.instruments.instrument.Instrument`

Read one export into memory using this instrument's profile.

**Parameters**

- `source` (`str | PathLike[str]`) — Path to the delimited instrument export.
- `as_product` (`str | None`) (default: `None`) — Optional unique name for later role binding.
- `**limits` (`int`) (default: `{}`) — Optional chunk, record and batch limits accepted by MeasurementReader.

**Returns**

- (`Measurement`) — Measurement with scans in the profile's output units, source
- (`Measurement`) — diagnostics and the import manifest.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L62-L115)

### particula.instruments.ParticleCounter.register_process

*method*

```python
def register_process(process: MeasurementProcess) -> None
```

Inherited from: `particula.instruments.instrument.Instrument`

Expose a trusted versioned process on this instrument's registry.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L142-L144)

## particula.instruments.arm_environment_from_fields

*function*

```python
def arm_environment_from_fields(times_utc: ArrayLike, fields: Mapping[str, ArrayLike], units: Mapping[str, str], when: datetime, *, missing_values: Mapping[str, Sequence[float]] | None = None, other_saturation_ratios: Sequence[float] = (), water_index: int | None = None) -> EnvironmentData
```

Re-exported from: `particula.instruments.arm_met`

Construct one box at an exact timezone-aware observation time.

times_utc is a 1-D datetime64 array interpreted as UTC. Supply temp_mean
(degC), atmos_pressure (kPa), rh_mean (%) and their three qc_ fields on
the same axis. Mask or declare raw missing values before conversion.
Other species' saturation ratios follow model order with water removed.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_met.py#L37-L78)

## particula.instruments.infer_immersion_activity

*function*

```python
def infer_immersion_activity(sample_frozen: _Count, sample_wells: int | np.integer | None, blank_frozen: _Count, blank_wells: int | np.integer | None, well_volume_ul: float, suspension_volume_ml: float, air_volume_standard_l: float, dilution_factor: float = 1.0) -> ImmersionActivity
```

Re-exported from: `particula.instruments.frozen_wells`

Infer cumulative immersion-active equivalents at one temperature.

Use independent, equal-volume wells with Poisson allocation and a matched
additive background under the same dilution and temperature history.
Transform each frozen fraction f to -ln(1-f) before subtraction. Negative
differences diagnose excess blank activity. No aerosol state is involved.

Subtracting opposite endpoints of two exact 97.5% binomial intervals
bounds the chance of reporting an interval that misses the true
difference at 5% across all repeats at one temperature. This bound need
not hold conditional on an unsaturated blank. It covers counting alone,
excluding volume, recovery and blank variability across filters.

**Parameters**

- `sample_frozen` (`_Count`) — Cumulative frozen count, None for missing or "censored" for a report without an exact count.
- `sample_wells` (`int | np.integer | None`) — Positive integer total, optional for unavailable counts.
- `blank_frozen` (`_Count`) — Matched blank count with the same reporting conventions.
- `blank_wells` (`int | np.integer | None`) — Independent blank total, which may differ from the sample.
- `well_volume_ul` (`float`) — Liquid volume of one well in microliters.
- `suspension_volume_ml` (`float`) — Represented suspension before dilution in mL.
- `air_volume_standard_l` (`float`) — Air sampled in standard liters at 0 °C and 101.32 kPa. Convert ambient volumes before calling.
- `dilution_factor` (`float`) (default: `1.0`) — Final liquid volume divided by original volume.

**Returns**

- (`ImmersionActivity`) — Separate means and signed excess per standard liter.

**Raises**

- `ValueError` — For invalid counts, totals or nonpositive or nonfinite
volumes or dilution factor, or unrepresentable results.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L109-L186)

## particula.instruments.read_arm_aerosol

*function*

```python
def read_arm_aerosol(path: str | Path, *, stream: str | None = None, keep_indeterminate: bool = False, pops_calibration: str | None = None) -> Measurement
```

Re-exported from: `particula.instruments.arm_aerosol`

Process one local NetCDF file from a supported ARM aerosol stream.

Source fill values, invalid ranges and missing QC become null per
channel. By default any nonzero QC code also masks the observation.

**Parameters**

- `path` (`str | Path`) — Local file to read into memory.
- `stream` (`str | None`) (default: `None`) — Catalog ID for a renamed file without a datastream identifier.
- `keep_indeterminate` (`bool`) (default: `False`) — For ACSM species only, retain a flagged reading if its QC variable assesses every set bit as Indeterminate.
- `pops_calibration` (`str | None`) (default: `None`) — For microaospops1m.b1 only, select "psl" (default) or "ammonium_sulfate". Each uses its own optical diameter bounds. The selected source calibration attributes remain in the profile.

**Raises**

- `ValueError` — The requested calibration is invalid or unavailable,
or a supplied channel has unexpected dimensions or units.

**Warns**

- `UserWarning` — TAP spot area labeled in metres is left null.

**Returns**

- (`Measurement`) — Measurement with UTC scans, source QC codes, file SHA-256 and
- (`Measurement`) — measured diameter bounds where applicable. ACSM mass concentrations
- (`Measurement`) — are in kg/m³ with ARM's collection efficiency already applied.
- (`Measurement`) — ACSM timestamps mark interval ends. Supplied efficiencies and time
- (`Measurement`) — bounds remain beside each scan, with averaging and QC metadata
- (`Measurement`) — in the profile. SP2 retains reported number per bin (m⁻³), size
- (`Measurement`) — limits (m), calibration attributes and time bounds when supplied.
- (`Measurement`) — CAPS extinction, nephelometer total scattering and optional
- (`Measurement`) — hemispheric backscattering (m⁻¹) retain their reported reference
- (`Measurement`) — conditions. Optional pressure (Pa), temperature (K) and
- (`Measurement`) — density factors are screened separately. No density correction is
- (`Measurement`) — applied. CAPS ambient temperature is measured near the instrument.
- (`Measurement`) — PSAP and TAP scans retain optional flow (m³/s) and filter IDs.
- (`Measurement`) — The profile holds the reported flow reference conditions and
- (`Measurement`) — scalar spot area (m²). No dilution or absorption correction is applied.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_aerosol.py#L611-L766)

## particula.instruments.read_arm_environment

*function*

```python
def read_arm_environment(path: str | Path, when: datetime, *, other_saturation_ratios: Sequence[float] = (), water_index: int | None = None) -> EnvironmentData
```

Re-exported from: `particula.instruments.arm_met`

Read one exact UTC time from an ARM MET classic NetCDF file.

Requires a time coordinate in seconds since a reference epoch. Use
arm_environment_from_fields for arrays decoded by other file readers.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_met.py#L81-L124)

## particula.instruments.read_atom_amp

*function*

```python
def read_atom_amp(path: str | Path) -> Measurement
```

Re-exported from: `particula.instruments.atom_amp`

Read dry size spectra or integrated properties from one ATom flight.

**Parameters**

- `path` (`str | Path`) — Local AMP SDAerosol or NAerosol ICARTT file.

**Returns**

- (`Measurement`) — An optical number spectrum in m⁻³ per decade of ammonium-sulfate
- (`Measurement`) — equivalent diameter, or a scalar measurement with SI mode integrals
- (`Measurement`) — and calculated optics. Both retain UTC scan times, detection flags
- (`Measurement`) — and the reference air conditions (273.15 K and 101300 Pa).

**Raises**

- `ValueError` — The header, units, channels or diameter grid are
incompatible with the supported AMP products.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/atom_amp.py#L138-L186)

## particula.instruments.read_earthdata_flight

*function*

```python
def read_earthdata_flight(path: str | Path) -> Measurement
```

Re-exported from: `particula.instruments.earthdata_flight`

Load an instrument time series or size spectrum from a NASA campaign.

**Parameters**

- `path` (`str | Path`) — Local ICARTT file from a supported campaign instrument.

**Returns**

- (`Measurement`) — A measurement with UTC scan times, source-named scalar columns and
- (`Measurement`) — field-level QC. Size spectra use the instrument's diameter basis
- (`Measurement`) — and m⁻³ per decade of diameter. The profile records output units
- (`Measurement`) — and original descriptions. Inlet and reference conditions follow
- (`Measurement`) — the source file.

**Raises**

- `ValueError` — The campaign, instrument channels or grid are unsupported.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_flight.py#L221-L298)

## particula.instruments.read_mobility_sizer

*function*

```python
def read_mobility_sizer(source: str | PathLike[str], *, profile: ProfileSource = 'smps-aim', **limits: int) -> MobilityNumberSpectrum
```

Re-exported from: `particula.instruments.mobility_sizer`

Read number spectra and verify the electrical-mobility diameter axis.

**Parameters**

- `source` (`str | PathLike[str]`) — Path to the delimited sizer export.
- `profile` (`ProfileSource`) (default: `'smps-aim'`) — Built-in profile ID, JSON or YAML file path, or profile mapping describing the spectrum and diameter axis.
- `**limits` (`int`) (default: `{}`) — Optional MeasurementReader chunk, record and batch limits.

**Returns**

- (`MobilityNumberSpectrum`) — Number concentration per decade of mobility diameter, with each
- (`MobilityNumberSpectrum`) — scan linked to its diameter grid and declared output units.

**Raises**

- `ValueError` — The profile produces a different measurement type.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/mobility_sizer.py#L25-L51)

## particula.instruments.read_particle_counter

*function*

```python
def read_particle_counter(source: str | PathLike[str], *, profile: ProfileSource = 'cpc-3010', **limits: int) -> ParticleCountRate
```

Re-exported from: `particula.instruments.particle_counter`

Read a particle counter export and verify its count-rate field.

**Parameters**

- `source` (`str | PathLike[str]`) — Path to the delimited counter export.
- `profile` (`ProfileSource`) (default: `'cpc-3010'`) — Built-in profile ID, JSON or YAML file path, or profile mapping describing the detector channels and their units.
- `**limits` (`int`) (default: `{}`) — Optional MeasurementReader chunk, record and batch limits.

**Returns**

- (`ParticleCountRate`) — Count-rate scans in the profile's output units with source diagnostics.

**Raises**

- `ValueError` — The profile produces a different measurement type.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/particle_counter.py#L25-L54)

**Modules**

- `particula.instruments._arm_netcdf`
- `particula.instruments._earthdata_profiles`
- `particula.instruments._icartt`
- `particula.instruments.arm_aerosol`
- `particula.instruments.arm_aerosol_catalog`
- `particula.instruments.arm_met`
- `particula.instruments.atom_amp`
- `particula.instruments.coincidence`
- `particula.instruments.earthdata_array`
- `particula.instruments.earthdata_flight`
- `particula.instruments.earthdata_intercomparison`
- `particula.instruments.earthdata_optics`
- `particula.instruments.earthdata_station`
- `particula.instruments.earthdata_surface`
- `particula.instruments.frozen_wells`
- `particula.instruments.instrument`
- `particula.instruments.mobility_sizer`
- `particula.instruments.particle_counter`
- `particula.instruments.sampling_line`
- `particula.instruments.sampling_targets`
