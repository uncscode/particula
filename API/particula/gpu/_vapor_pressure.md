# particula.gpu._vapor_pressure

*module*

Stable Buck mode codes shared by host planning and Warp kernels.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/_vapor_pressure.py#L1-L1)

## particula.gpu._vapor_pressure.BUCK_MODES

*attribute* · *module attribute*

```python
BUCK_MODES = {'auto': 1, 'liquid': 2, 'ice': 3}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/_vapor_pressure.py#L4-L4)

## particula.gpu._vapor_pressure.BUCK_PHASES

*attribute* · *module attribute*

```python
BUCK_PHASES = {mode: phase for (phase, mode) in BUCK_MODES.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/_vapor_pressure.py#L5-L5)
