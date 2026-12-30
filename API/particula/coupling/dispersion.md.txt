# particula.coupling.dispersion

*module*

Flat, reflecting-ground reference solutions for passive aerosol mass.

The steady plume uses Briggs open-country widths for distances of 100 m to
10 km downwind and averages of about 30 minutes (Briggs, 1973, pp. 13, 51,
doi:10.2172/5118833). PNNL-20990 (2011, Table A-1) lists the formulas.

Averaging conventions differ. Hanna, Briggs and Hosker (1982, p. 25,
doi:10.2172/5591108) assume about 10 minutes for the Gaussian plume model.
PNNL-20990 (p. 13) gives a 3-minute sampling time for the Pasquill-Gifford
crosswind width. The plume calculation makes no averaging-time adjustment.

The instantaneous puff uses constant diffusivities with either a Gaussian
or a top-hat profile. Its spread depends on age, so the Briggs distance
and averaging guidance does not apply. Both plume and puff assume uniform
horizontal wind and reflection at the ground.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/dispersion.py#L1-L1)

## particula.coupling.dispersion._BRIGGS

*attribute* · *module attribute*

```python
_BRIGGS = {'A': (0.22, 0.2, 0.0, 0.0), 'B': (0.16, 0.12, 0.0, 0.0), 'C': (0.11, 0.08, 0.0002, -0.5), 'D': (0.08, 0.06, 0.0015, -0.5), 'E': (0.06, 0.03, 0.0003, -1.0), 'F': (0.04, 0.016, 0.0003, -1.0)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/dispersion.py#L21-L28)

## particula.coupling.dispersion._coordinates

*function*

```python
def _coordinates(x, y, z, height)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/dispersion.py#L31-L39)

## particula.coupling.dispersion._normal

*function*

```python
def _normal(distance, sigma)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/dispersion.py#L42-L43)

## particula.coupling.dispersion.gaussian_plume

*function*

```python
def gaussian_plume(x, y, z, *, rate, wind, height, stability)
```

Return kg/m³ at downwind x, crosswind y and height z (metres).

Only `x`, `y` and `z` broadcast. Supply finite scalars or arrays for
these coordinates, with `z` at or above ground. The result has their
broadcast shape. Give one value each for the nonnegative emission
`rate` (kg/s), positive `wind` speed (m/s), nonnegative effective source
`height` (m) and Pasquill `stability` class (A–F).

The Briggs open-country widths apply from 100 m to 10 km downwind for
averages of about 30 minutes (Briggs, 1973, pp. 13, 51). For classes A
and B the vertical width follows Pasquill's curves only below 100 m.
It reaches 100 m at 500 m downwind for A and about 830 m for B.
The function extrapolates for positive distances outside the Briggs
range. For a positive rate, the concentration at `y = 0`, `z = height`
grows without bound as `x` approaches zero from downwind. The function
returns zero at the source plane and upwind.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/dispersion.py#L46-L84)

## particula.coupling.dispersion.puff_concentration

*function*

```python
def puff_concentration(x, y, z, *, mass, age, wind, height, diffusivity, shape='gaussian')
```

Return kg/m³ from one instantaneous release at (0, 0, height) in m.

Only `x`, `y` and `z` (m) broadcast. Supply finite scalars or arrays for
these coordinates. The result has their broadcast shape.
Give one value each for the nonnegative puff `mass` (kg), positive
`age` since release (s), signed x velocity `wind` (m/s) and release
`height` (m). Both `z` and `height` must be at or above ground.
Supply `diffusivity` as one triplet of positive finite constants in
x, y, z order (m²/s).

To combine puffs at one observation time, call `puff_concentration`
once per puff with its own age and mass. Add the concentrations at
the same coordinates.

Choose one `shape`, `"gaussian"` (default) or `"top_hat"`.
In free air the top hat has uniform density inside an ellipsoid with
semi-axes sqrt(5) times the Gaussian widths, so both profiles have
variance 2 K t along each axis. Ground reflection adds the image puff
wherever it overlaps the direct puff.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/dispersion.py#L87-L133)
