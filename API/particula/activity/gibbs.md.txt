# particula.activity.gibbs

*module*

Calculates the Gibbs free energy of mixing for a binary solution.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs.py#L1-L1)

## particula.activity.gibbs.gibbs_free_energy

*attribute* · *module attribute*

```python
gibbs_free_energy = _deprecated_alias('gibbs_free_energy', get_gibbs_free_energy_of_mixing)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs.py#L53-L55)

## particula.activity.gibbs.gibbs_free_engery

*attribute* · *module attribute*

```python
gibbs_free_engery = _deprecated_alias('gibbs_free_engery', get_gibbs_free_energy_of_mixing)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs.py#L56-L58)

## particula.activity.gibbs.get_gibbs_free_energy_of_mixing

*function*

```python
def get_gibbs_free_energy_of_mixing(organic_mole_fraction: NDArray[np.float64], gibbs_mix: NDArray[np.float64]) -> Tuple[NDArray[np.float64], NDArray[np.float64]]
```

Compute dimensionless molar Gibbs energies of mixing for one liquid.

The reference states are the pure liquids at the same temperature and
pressure. Multiply either result by RT to recover joules per mole of
mixture, with R in J/(mol K) and T in kelvin.

**Parameters**

- `organic_mole_fraction` (`NDArray[np.float64]`) — Organic mole fraction from 0 to 1.
- `gibbs_mix` (`NDArray[np.float64]`) — Excess molar Gibbs energy divided by RT (dimensionless). Its shape must broadcast with the organic mole fraction.

**Returns**

- (`NDArray[np.float64]`) — The ideal mixing energy at each input composition and the total
- (`NDArray[np.float64]`) — mixing energy (ideal plus excess) at the broadcast shape, both
- (`Tuple[NDArray[np.float64], NDArray[np.float64]]`) — divided by RT.

> **References**
>
> DeVoe, H. (2020). Thermodynamics and Chemistry, 2nd ed., version 10,
> Eqs. 11.1.8 and 11.1.14.

**Examples**

```pycon
>>> import numpy as np
>>> from particula.activity.gibbs import get_gibbs_free_energy_of_mixing
>>> x_org = np.array([0.2, 0.5, 0.8])
>>> g_mix = np.array([0.1, 0.2, 0.1])
>>> g_ideal, g_real = get_gibbs_free_energy_of_mixing(x_org, g_mix)
>>> g_ideal.shape, g_real.shape
((3,), (3,))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs.py#L12-L49)
