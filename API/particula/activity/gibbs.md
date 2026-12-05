# particula.activity.gibbs

*module*

Calculates the Gibbs free energy of mixing for a binary solution.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs.py#L1-L1)

## particula.activity.gibbs.gibbs_free_energy

*attribute* · *module attribute*

```python
gibbs_free_energy = _deprecated_alias('gibbs_free_energy', get_gibbs_free_energy_of_mixing)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs.py#L45-L47)

## particula.activity.gibbs.gibbs_free_engery

*attribute* · *module attribute*

```python
gibbs_free_engery = _deprecated_alias('gibbs_free_engery', get_gibbs_free_energy_of_mixing)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs.py#L48-L50)

## particula.activity.gibbs.get_gibbs_free_energy_of_mixing

*function*

```python
def get_gibbs_free_energy_of_mixing(organic_mole_fraction: NDArray[np.float64], gibbs_mix: NDArray[np.float64]) -> Tuple[NDArray[np.float64], NDArray[np.float64]]
```

Compute ideal and real Gibbs free energy of mixing.

**Parameters**

- `organic_mole_fraction` (`NDArray[np.float64]`) — Mole fraction of the organic component. Values should be between 0 and 1.
- `gibbs_mix` (`NDArray[np.float64]`) — Gibbs free energy of mixing (non-ideal contribution).

**Returns**

- (`Tuple[NDArray[np.float64], NDArray[np.float64]]`) — Tuple containing: gibbs_ideal: Ideal Gibbs free energy of mixing. gibbs_real: Real Gibbs free energy of mixing (ideal + mix).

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

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs.py#L12-L41)
