# particula.gpu.kernels.forced_parcel

*module*

Water growth on packed occupied classes in a forced parcel interval.

Use the closed parcel's κ-Köhler law and transport on the supplied air
state. The caller owns stage construction, donor checks and acceptance.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/forced_parcel.py#L1-L1)

## particula.gpu.kernels.forced_parcel._MASS_RATE

*attribute* · *module attribute*

```python
_MASS_RATE = wp.constant(F(2 * math.pi * RHO_W))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/forced_parcel.py#L26-L26)

## particula.gpu.kernels.forced_parcel._WATER

*attribute* · *module attribute*

```python
_WATER = wp.constant(F(WATER_FACTOR))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/forced_parcel.py#L25-L25)

## particula.gpu.kernels.forced_parcel.defect

*function*

```python
def defect(k1: FloatVector, k2: FloatVector, k3: FloatVector, k4: FloatVector, h: F, result: FloatVector)
```

Write signed RK23 water defects (kg/particle) from rates and step s.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/forced_parcel.py#L101-L112)

## particula.gpu.kernels.forced_parcel.growth

*function*

```python
def growth(water_kg: FloatVector, dry: FloatVector, wet: FloatVector, temp: FloatVector, pressure: FloatVector, rh: FloatVector, kappa: F, h: F, saturation: FloatVector, diffusion: FloatVector, conductivity: FloatVector, activity: FloatVector, kelvin: FloatVector, equilibrium: FloatVector, resistance: FloatVector, dr2: FloatVector, rate: FloatVector, updated: FloatVector)
```

Write raw growth and optionally a relaxed water proposal per class.

Inputs use kg per particle, radii in m, K, Pa and dimensionless RH and κ.
Output factors use Pa, m²/s, W/(m K), three ratios and s/m². Raw rates
are m²/s and kg/s per particle, positive for condensation. For h > 0 s,
updated holds proposed kg per particle without a dry bound. A nonpositive
squared radius signals failure via NaN. For RK23 (h = 0), copy water.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/forced_parcel.py#L29-L98)
