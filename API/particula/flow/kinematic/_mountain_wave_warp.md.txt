# particula.flow.kinematic._mountain_wave_warp

*module*

Direct float64 evaluation of the linear mountain wind on Warp CPU/CUDA.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_mountain_wave_warp.py#L1-L1)

## particula.flow.kinematic._mountain_wave_warp.F

*attribute* · *module attribute*

```python
F = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_mountain_wave_warp.py#L10-L10)

## particula.flow.kinematic._mountain_wave_warp.Matrix

*attribute* · *module attribute*

```python
Matrix = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_mountain_wave_warp.py#L9-L9)

## particula.flow.kinematic._mountain_wave_warp._velocity

*function*

```python
def _velocity(xyz: Matrix, out: Matrix, speed: F, wavelength: F, k: F, m: F, amplitude: F, propagating: bool)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_mountain_wave_warp.py#L16-L41)

## particula.flow.kinematic._mountain_wave_warp.sample

*function*

```python
def sample(wave, xyz, device)
```

Evaluate the wave at N host positions on the selected Warp device.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_mountain_wave_warp.py#L44-L67)
