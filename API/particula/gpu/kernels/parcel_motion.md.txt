# particula.gpu.kernels.parcel_motion

*module*

Compute straight-line particle trajectories and face arrival times.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_motion.py#L1-L1)

## particula.gpu.kernels.parcel_motion.F

*attribute* · *module attribute*

```python
F = wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_motion.py#L8-L8)

## particula.gpu.kernels.parcel_motion._displace_flights

*function*

```python
def _displace_flights(position: Matrix, velocity: Matrix, dt: Vector, output: Matrix)
```

Apply the same displacement with a duration in seconds per particle.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_motion.py#L38-L44)

## particula.gpu.kernels.parcel_motion.arrivals

*function*

```python
def arrivals(position: Matrix, velocity: Matrix, lower: Matrix, upper: Matrix, until: F, times: Matrix)
```

Compute time to the first outward face on each axis, in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_motion.py#L11-L28)

## particula.gpu.kernels.parcel_motion.displace

*function*

```python
def displace(position: Matrix, velocity: Matrix, dt: F, output: Matrix)
```

Advance all positions by the accepted duration.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_motion.py#L31-L35)
