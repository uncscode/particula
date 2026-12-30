# particula.optics.retrieval

*module*

Optical closure with prescribed size distributions and measurement errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L1-L1)

## particula.optics.retrieval.CHANNELS

*attribute* · *module attribute*

```python
CHANNELS = ('extinction', 'scattering', 'absorption')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L22-L22)

## particula.optics.retrieval.EffectiveIndexModel

*class*

```python
class EffectiveIndexModel(_OpticalModel)
```

Bases: `particula.optics.retrieval._OpticalModel`

Fit a common complex index, with optional water uptake.

With wet sizes use the default configuration for an index at the optical
RH. With dry sizes supply relative_humidity and either a fixed kappa or
leave kappa open for fitting. Alternatively supply a measured diameter
growth factor to determine water volume directly. Supply sizing RH if
the measured distribution retains water at a known equilibrium RH.
This model shares one dry index across all wavelengths and RH groups.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L170-L267)

### particula.optics.retrieval.EffectiveIndexModel._kappa

*attribute* · *instance attribute*

```python
_kappa = kappa
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L203-L203)

### particula.optics.retrieval.EffectiveIndexModel._ratio

*attribute* · *instance attribute*

```python
_ratio = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L202-L202)

### particula.optics.retrieval.EffectiveIndexModel._rh

*attribute* · *instance attribute*

```python
_rh = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L201-L201)

### particula.optics.retrieval.EffectiveIndexModel._sizing_rh

*attribute* · *instance attribute*

```python
_sizing_rh = np.zeros(groups)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L217-L217)

### particula.optics.retrieval.EffectiveIndexModel.grid

*attribute* · *instance attribute*

```python
grid = grid
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L194-L194)

### particula.optics.retrieval.EffectiveIndexModel.kelvin

*attribute* · *instance attribute*

```python
kelvin = _freeze(np.broadcast_to(_real(kelvin_length), (groups)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L200-L200)

### particula.optics.retrieval.EffectiveIndexModel.parameters

*attribute* · *instance attribute*

```python
parameters = ('n', 'k', 'kappa') if self._rh is not None and self._ratio is None and kappa is None else ('n', 'k')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L229-L233)

### particula.optics.retrieval.EffectiveIndexModel.water_index

*attribute* · *instance attribute*

```python
water_index = _freeze(np.broadcast_to(_physical_index(water_index), (groups)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L197-L199)

### particula.optics.retrieval.EffectiveIndexModel.wavelength

*attribute* · *instance attribute*

```python
wavelength = grid.wavelength
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L195-L195)

### particula.optics.retrieval.EffectiveIndexModel.__init__

*method*

```python
def __init__(grid, *, relative_humidity=None, sizing_relative_humidity=None, kappa=None, growth_factor=None, kelvin_length=1.05e-09, water_index=1.333, device='numpy')
```

Prepare the measured grid and a CPU or explicit Warp backend.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L181-L234)

### particula.optics.retrieval.EffectiveIndexModel._parameters

*method*

```python
def _parameters(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L236-L240)

### particula.optics.retrieval.EffectiveIndexModel._population

*method*

```python
def _population(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L242-L267)

### particula.optics.retrieval.EffectiveIndexModel._eval

*method*

```python
def _eval(parameters, seeds)
```

Inherited from: `particula.optics.retrieval._OpticalModel`

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L143-L149)

### particula.optics.retrieval.EffectiveIndexModel._setup

*method*

```python
def _setup(wavelength, shape, backend)
```

Inherited from: `particula.optics.retrieval._OpticalModel`

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L127-L134)

### particula.optics.retrieval.EffectiveIndexModel.predictions

*method*

```python
def predictions(parameters)
```

Inherited from: `particula.optics.retrieval._OpticalModel`

Return bulk extinction, scattering and absorption [m⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L136-L141)

## particula.optics.retrieval.MixingStateModel

*class*

```python
class MixingStateModel(_OpticalModel)
```

Bases: `particula.optics.retrieval._OpticalModel`

Prescribed composition with internal/external number fractions by size.

Each dry bin has a monodisperse internal population and size-matched
pure-species external populations. The endpoints have the same dry
number density and per-bin species inventories. Volume fractions may
be uniform across bins or specified per group and bin.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L270-L382)

### particula.optics.retrieval.MixingStateModel._band

*attribute* · *instance attribute*

```python
_band = _freeze(np.zeros(grid.radius.shape, dtype=np.int32) if dry_boundary is None else 2 * grid.radius >= dry_boundary.astype(np.int32))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L345-L349)

### particula.optics.retrieval.MixingStateModel._endpoint_density

*attribute* · *instance attribute*

```python
_endpoint_density = _freeze(grid.number_density[..., None] * np.concatenate((np.ones_like(fraction[..., :1]), fraction), axis=-1).reshape(shape))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L337-L344)

### particula.optics.retrieval.MixingStateModel._index

*attribute* · *instance attribute*

```python
_index = _freeze(wet_index.reshape(shape))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L336-L336)

### particula.optics.retrieval.MixingStateModel._radius

*attribute* · *instance attribute*

```python
_radius = _freeze(wet.reshape(shape))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L335-L335)

### particula.optics.retrieval.MixingStateModel._subpopulations

*attribute* · *instance attribute*

```python
_subpopulations = species + 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L333-L333)

### particula.optics.retrieval.MixingStateModel.grid

*attribute* · *instance attribute*

```python
grid = grid
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L331-L331)

### particula.optics.retrieval.MixingStateModel.parameters

*attribute* · *instance attribute*

```python
parameters = ('internal_fraction')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L350-L350)

### particula.optics.retrieval.MixingStateModel.wavelength

*attribute* · *instance attribute*

```python
wavelength = grid.wavelength
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L332-L332)

### particula.optics.retrieval.MixingStateModel.__init__

*method*

```python
def __init__(grid, *, volume_fractions, species_index, species_kappa, relative_humidity, water_index=1.333, kelvin_length=1.05e-09, dry_boundary=None, device='numpy')
```

Prepare optics inputs for both endpoint populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L279-L364)

### particula.optics.retrieval.MixingStateModel._parameters

*method*

```python
def _parameters(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L366-L370)

### particula.optics.retrieval.MixingStateModel._population

*method*

```python
def _population(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L372-L382)

### particula.optics.retrieval.MixingStateModel._eval

*method*

```python
def _eval(parameters, seeds)
```

Inherited from: `particula.optics.retrieval._OpticalModel`

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L143-L149)

### particula.optics.retrieval.MixingStateModel._setup

*method*

```python
def _setup(wavelength, shape, backend)
```

Inherited from: `particula.optics.retrieval._OpticalModel`

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L127-L134)

### particula.optics.retrieval.MixingStateModel.predictions

*method*

```python
def predictions(parameters)
```

Inherited from: `particula.optics.retrieval._OpticalModel`

Return bulk extinction, scattering and absorption [m⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L136-L141)

## particula.optics.retrieval.OpticalFit

*class* · *dataclass*

```python
class OpticalFit
```

Best bounded fit, with sensitivity diagnostics in measurement space.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L479-L494)

### particula.optics.retrieval.OpticalFit.active_bounds

*attribute* · *instance attribute*

```python
active_bounds: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L490-L490)

### particula.optics.retrieval.OpticalFit.backward_evaluations

*attribute* · *instance attribute*

```python
backward_evaluations: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L494-L494)

### particula.optics.retrieval.OpticalFit.chi_square

*attribute* · *instance attribute*

```python
chi_square: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L491-L491)

### particula.optics.retrieval.OpticalFit.forward_evaluations

*attribute* · *instance attribute*

```python
forward_evaluations: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L493-L493)

### particula.optics.retrieval.OpticalFit.names

*attribute* · *instance attribute*

```python
names: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L483-L483)

### particula.optics.retrieval.OpticalFit.parameters

*attribute* · *instance attribute*

```python
parameters: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L484-L484)

### particula.optics.retrieval.OpticalFit.predictions

*attribute* · *instance attribute*

```python
predictions: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L485-L485)

### particula.optics.retrieval.OpticalFit.residual

*attribute* · *instance attribute*

```python
residual: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L486-L486)

### particula.optics.retrieval.OpticalFit.sensitivity

*attribute* · *instance attribute*

```python
sensitivity: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L488-L488)

### particula.optics.retrieval.OpticalFit.singular_values

*attribute* · *instance attribute*

```python
singular_values: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L489-L489)

### particula.optics.retrieval.OpticalFit.success

*attribute* · *instance attribute*

```python
success: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L492-L492)

### particula.optics.retrieval.OpticalFit.whitened_residual

*attribute* · *instance attribute*

```python
whitened_residual: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L487-L487)

### particula.optics.retrieval.OpticalFit.__init__

*method*

```python
def __init__(names: tuple[str, ...], parameters: np.ndarray, predictions: np.ndarray, residual: np.ndarray, whitened_residual: np.ndarray, sensitivity: np.ndarray, singular_values: np.ndarray, active_bounds: np.ndarray, chi_square: float, success: bool, forward_evaluations: int, backward_evaluations: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L0-L0)

## particula.optics.retrieval.OpticalGrid

*class* · *dataclass*

```python
class OpticalGrid
```

One particle spectrum per optical wavelength and measurement window.

Radius and number_density have shape (group, bin). A one-dimensional
spectrum broadcasts over groups. Radii and vacuum wavelengths are in
metres and number densities are integrated counts per bin in m⁻³.
Groups can repeat a wavelength at different humidity or time conditions.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L51-L111)

### particula.optics.retrieval.OpticalGrid.number_density

*attribute* · *instance attribute*

```python
number_density: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L62-L62)

### particula.optics.retrieval.OpticalGrid.radius

*attribute* · *instance attribute*

```python
radius: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L61-L61)

### particula.optics.retrieval.OpticalGrid.wavelength

*attribute* · *instance attribute*

```python
wavelength: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L63-L63)

### particula.optics.retrieval.OpticalGrid.__init__

*method*

```python
def __init__(radius: np.ndarray, number_density: np.ndarray, wavelength: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L0-L0)

### particula.optics.retrieval.OpticalGrid.__post_init__

*method*

```python
def __post_init__()
```

Validate and detach fixed measurement coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L65-L85)

### particula.optics.retrieval.OpticalGrid.from_diameter_bins

*method* · *classmethod*

```python
def from_diameter_bins(edges, values, wavelength, *, measure)
```

Build a log-midpoint grid from mobility-diameter edges in metres.

Use `bin_density` for number per m³ already integrated across the
bin or `dN_dlog10D` for number per m³ per decade. The spectrum
must already use the same volume basis as the optical coefficients.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L87-L111)

## particula.optics.retrieval.OpticalObservations

*class*

```python
class OpticalObservations
```

Calibrated measurements projected from (group, E/S/A) coefficients.

Response has shape (observation, group, 3). Use it to select a channel
or average predicted spectra across measured time or spectral windows.
Use only measured channels with an independent uncertainty model.
Observations and standard deviations have units m⁻¹. Covariance entries
have units m⁻². Include environmental and sizing uncertainty through
sensitivity cases or a supplied covariance.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L399-L476)

### particula.optics.retrieval.OpticalObservations._factor

*attribute* · *instance attribute*

```python
_factor = _freeze(factor)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L450-L450)

### particula.optics.retrieval.OpticalObservations.response

*attribute* · *instance attribute*

```python
response = _freeze(response)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L448-L448)

### particula.optics.retrieval.OpticalObservations.values

*attribute* · *instance attribute*

```python
values = _freeze(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L449-L449)

### particula.optics.retrieval.OpticalObservations.__init__

*method*

```python
def __init__(response, values, *, standard_deviation=None, covariance=None)
```

Validate the response and factor its measurement covariance.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L410-L450)

### particula.optics.retrieval.OpticalObservations._whiten

*method*

```python
def _whiten(residual)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L475-L476)

### particula.optics.retrieval.OpticalObservations.channels

*method* · *classmethod*

```python
def channels(groups, selectors, values, **uncertainty)
```

Construct observations from (group index, channel name) selectors.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L452-L466)

### particula.optics.retrieval.OpticalObservations.project

*method*

```python
def project(coefficients)
```

Apply the calibrated linear response in measurement coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L468-L473)

## particula.optics.retrieval._OpticalModel

*class*

```python
class _OpticalModel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L126-L149)

### particula.optics.retrieval._OpticalModel._eval

*method*

```python
def _eval(parameters, seeds)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L143-L149)

### particula.optics.retrieval._OpticalModel._setup

*method*

```python
def _setup(wavelength, shape, backend)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L127-L134)

### particula.optics.retrieval._OpticalModel.predictions

*method*

```python
def predictions(parameters)
```

Return bulk extinction, scattering and absorption [m⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L136-L141)

## particula.optics.retrieval._Residual

*class*

```python
class _Residual
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L497-L539)

### particula.optics.retrieval._Residual.autodiff

*attribute* · *instance attribute*

```python
autodiff = method == 'autodiff'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L507-L507)

### particula.optics.retrieval._Residual.backwards

*attribute* · *instance attribute*

```python
backwards = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L513-L513)

### particula.optics.retrieval._Residual.forward_scopes

*attribute* · *instance attribute*

```python
forward_scopes = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L511-L511)

### particula.optics.retrieval._Residual.forwards

*attribute* · *instance attribute*

```python
forwards = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L512-L512)

### particula.optics.retrieval._Residual.jacobian

*attribute* · *instance attribute*

```python
jacobian = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L510-L510)

### particula.optics.retrieval._Residual.model

*attribute* · *instance attribute*

```python
model = model
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L505-L505)

### particula.optics.retrieval._Residual.observations

*attribute* · *instance attribute*

```python
observations = observations
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L506-L506)

### particula.optics.retrieval._Residual.point

*attribute* · *instance attribute*

```python
point = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L508-L508)

### particula.optics.retrieval._Residual.values

*attribute* · *instance attribute*

```python
values = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L509-L509)

### particula.optics.retrieval._Residual.__init__

*method*

```python
def __init__(model, observations, method)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L498-L513)

### particula.optics.retrieval._Residual.calculate

*method*

```python
def calculate(point, *, jacobian=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L515-L531)

### particula.optics.retrieval._Residual.derivative

*method*

```python
def derivative(point)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L537-L539)

### particula.optics.retrieval._Residual.residual

*method*

```python
def residual(point)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L533-L535)

## particula.optics.retrieval._bulk

*function*

```python
def _bulk(radius, index, density, wave)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L114-L123)

## particula.optics.retrieval._fit_inputs

*function*

```python
def _fit_inputs(model, bounds, starts, method)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L542-L560)

## particula.optics.retrieval._freeze

*function*

```python
def _freeze(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L34-L37)

## particula.optics.retrieval._humidity

*function*

```python
def _humidity(value, groups)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L152-L156)

## particula.optics.retrieval._measured_water

*function*

```python
def _measured_water(growth_factor, shape, kappa)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L159-L167)

## particula.optics.retrieval._physical_index

*function*

```python
def _physical_index(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L40-L48)

## particula.optics.retrieval._real

*function*

```python
def _real(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L25-L31)

## particula.optics.retrieval.dry_volume_fractions

*function*

```python
def dry_volume_fractions(mass, density)
```

Convert measured dry species mass and density to volume fractions.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L385-L396)

## particula.optics.retrieval.fit_optical

*function*

```python
def fit_optical(model, observations, *, bounds, starts, method='autodiff', max_nfev=None)
```

Fit optically constrained parameters from one or more bounded starts.

Sensitivity is the whitened Jacobian per parameter in its native units.
Singular values include structural zeros when there are fewer independent
observations than unknowns. Inspect profiles and held-out predictions
before treating a least-squares solution as a unique retrieval.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L563-L620)

## particula.optics.retrieval.profile_optical

*function*

```python
def profile_optical(model, observations, fit, parameter, coordinates, *, bounds, method='autodiff', delta_chi_square=3.841459)
```

Profile a fitted parameter by optimizing all others at fixed values.

Returns the grid, profiled chi square, and the intervals resolved by the
grid and threshold. A component touching either search bound is limited
by that bound. The default delta is the asymptotic 95% cutoff for one
parameter under a regular Gaussian measurement model.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/retrieval.py#L623-L725)
