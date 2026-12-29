# particula.dynamics.nucleation.survival

*module*

Scavenging of growing clusters by a prescribed background aerosol.

See Cai et al. (2022), Eq. 3, https://doi.org/10.5194/acp-22-14571-2022
for the survival integral and Tuovinen et al. (2022), Eqs. 2–4,
https://doi.org/10.5194/acp-22-15071-2022 for the power-law solution.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/survival.py#L1-L1)

## particula.dynamics.nucleation.survival._BLOCK_SIZE

*attribute* · *module attribute*

```python
_BLOCK_SIZE = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/survival.py#L24-L24)

## particula.dynamics.nucleation.survival._grid

*function*

```python
def _grid(values: ArrayLike, name: str) -> NDArray[np.float64]
```

Require at least one positive-width interval in diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/survival.py#L43-L48)

## particula.dynamics.nucleation.survival._integrate_background

*function*

```python
def _integrate_background(probes: NDArray[np.float64], background: NDArray[np.float64], spectrum: NDArray[np.float64], density: float, temperature: float, pressure: float) -> NDArray[np.float64]
```

Integrate only the probe–background block of each square kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/survival.py#L109-L137)

## particula.dynamics.nucleation.survival._samples

*function*

```python
def _samples(values: ArrayLike, name: str, *, allow_zero: bool = False) -> NDArray[np.float64]
```

Check real scalar or vector data before any broadcasting.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/survival.py#L27-L40)

## particula.dynamics.nucleation.survival.get_brownian_coagulation_sink

*function*

```python
def get_brownian_coagulation_sink(probe_diameter: ArrayLike, background_diameter: ArrayLike, number_per_diameter: ArrayLike, *, particle_density: float, temperature: float, pressure: float) -> NDArray[np.float64]
```

Return the Brownian loss frequency of each probe to the background.

Integrate the unit-efficiency Brownian kernel [m³/s] times dN/dD over
background diameter by the trapezoidal rule. Only probe–background pairs
contribute. Collisions among new clusters are excluded. Both populations
are spheres of the same material density. Use geometric diameters for
both populations. Inputs are unchanged.

**Parameters**

- `probe_diameter` (`ArrayLike`) — Positive diameter [m], scalar or 1D array.
- `background_diameter` (`ArrayLike`) — Strictly increasing positive diameter nodes [m], 1D with at least two entries.
- `number_per_diameter` (`ArrayLike`) — Nonnegative background number concentration per metre of diameter [m⁻³ m⁻¹], one value per background node.
- `particle_density` (`float`) — Positive material density [kg/m³].
- `temperature` (`float`) — Positive air temperature [K].
- `pressure` (`float`) — Positive air pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Loss frequencies [s⁻¹] in probe order, a 1D array even for one probe.

**Raises**

- `TypeError` — If a material or air property is not a real scalar.
- `ValueError` — For invalid shapes, nonfinite values, invalid domains or
a calculation outside the numerical range of the kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/survival.py#L51-L106)

## particula.dynamics.nucleation.survival.get_nucleation_survival_probability

*function*

```python
def get_nucleation_survival_probability(diameter: ArrayLike, coagulation_sink: ArrayLike, growth_rate: ArrayLike) -> float
```

Calculate survival from the first to the last diameter sample.

Return exp(-∫ CoagS/GR dD) for prescribed, time-independent loss and
growth. Interpolate CoagS/GR as a power of diameter on each interval.
Where either endpoint has zero sink, interpolate the ratio linearly in
diameter instead. Use the same diameter convention for sink, growth
and limits (geometric for get_brownian_coagulation_sink). The builder
records mobility diameter separately. No extrapolation or strategy
mutation occurs.

**Parameters**

- `diameter` (`ArrayLike`) — Strictly increasing positive diameters [m], 1D with at least two entries, including both integration limits.
- `coagulation_sink` (`ArrayLike`) — Nonnegative loss frequency [s⁻¹], scalar or one value per diameter.
- `growth_rate` (`ArrayLike`) — Positive diameter growth dD/dt [m/s], scalar or one value per diameter.

**Returns**

- (`float`) — Dimensionless probability in [0, 1], usable as a survival_factor.

**Raises**

- `ValueError` — For invalid shapes, nonfinite values or invalid domains.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/survival.py#L140-L202)
