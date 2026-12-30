# particula.particles.properties.convert_kappa_volumes

*module*

Convert between volumes using κ-Köhler relation.

These functions compute water activity and kappa parameter influence on
volume partitioning between solute and water.

> **References**
>
> - Petters, M. D. & Kreidenweis, S. M. (2007). A single parameter
>   representation of hygroscopic growth and cloud condensation nucleus
>   activity. Atmospheric Chemistry and Physics, 7, 1961–1971.
>   Equation (2) relates water activity to κ and the dry and water volumes.
>   Equation (4) gives their sum as the total volume.
>   https://doi.org/10.5194/acp-7-1961-2007

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_kappa_volumes.py#L1-L1)

## particula.particles.properties.convert_kappa_volumes._ACTIVITY_CAP

*attribute* · *module attribute*

```python
_ACTIVITY_CAP = 1 - 1e-16
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_kappa_volumes.py#L27-L27)

## particula.particles.properties.convert_kappa_volumes._growth_uses

*function*

```python
def _growth_uses(volume, activity, kappa, *, floor=False)
```

Credit only represented interior values and flag boundary handling.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_kappa_volumes.py#L30-L43)

## particula.particles.properties.convert_kappa_volumes.get_kappa_from_volumes

*function*

```python
def get_kappa_from_volumes(volume_solute: Union[float, np.ndarray], volume_water: Union[float, np.ndarray], water_activity: Union[float, np.ndarray]) -> Union[float, np.ndarray]
```

Compute the κ parameter from known volumes of solute and water, given
water activity.

Rearranging κ-Köhler-based relationships, we have:
- κ = ( (1/aw) - 1 ) × (V_water / V_solute).

**Parameters**

- `volume_solute` (`Union[float, np.ndarray]`) — Solute volume (float or NDArray).
- `volume_water` (`Union[float, np.ndarray]`) — Water volume (float or NDArray).
- `water_activity` (`Union[float, np.ndarray]`) — Water activity (float or NDArray, 0 < aw ≤ 1).

**Returns**

- (`Union[float, np.ndarray]`) — The kappa parameter (float or NDArray).

**Examples**

``` py title="Estimate κ from solute and water volumes"
import particula as par
kappa_val = par.particles.get_kappa_from_volumes(1e-19, 4e-19, 0.95)
print(f"{kappa_val:.5f}")
# Output: 0.21053
```

> **References**
>
> - Petters, M. D. & Kreidenweis, S. M. (2007). "A single parameter
>   representation of hygroscopic growth and cloud condensation nucleus
>   activity." Atmos. Chem. Phys.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_kappa_volumes.py#L133-L183)

## particula.particles.properties.convert_kappa_volumes.get_solute_volume_from_kappa

*function*

```python
def get_solute_volume_from_kappa(volume_total: Union[float, np.ndarray], kappa: Union[float, np.ndarray], water_activity: Union[float, np.ndarray]) -> Union[float, np.ndarray]
```

Calculate the solute volume from the total solution volume using κ-Köhler
theory.

The relation for κ-Köhler can be written as:
- V_solute = V_total × F
  where F depends on kappa and water activity (aw), ensuring that
  for aw → 0, V_solute → V_total.

**Parameters**

- `volume_total` (`Union[float, np.ndarray]`) — Volume of the total solution in m³.
- `kappa` (`Union[float, np.ndarray]`) — Dimensionless hygroscopicity.
- `water_activity` (`Union[float, np.ndarray]`) — Dimensionless water activity in [0, 1].

**Returns**

- (`Union[float, np.ndarray]`) — Solute volume in m³ on the broadcast shape of the inputs.

**Examples**

``` py  title="Example Usage"
import particula as par
v_sol = par.particles.get_solute_volume_from_kappa(1e-18, 0.8, 0.9)
print(f"{v_sol:.4e} m³")
# Output: 1.2195e-19 m³
```

> **References**
>
> - Petters, M. D. & Kreidenweis, S. M. (2007). "A single parameter
>   representation of hygroscopic growth and cloud condensation nucleus
>   activity." Atmos. Chem. Phys.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_kappa_volumes.py#L46-L87)

## particula.particles.properties.convert_kappa_volumes.get_water_volume_from_kappa

*function*

```python
def get_water_volume_from_kappa(volume_solute: Union[float, NDArray[np.float64]], kappa: Union[float, NDArray[np.float64]], water_activity: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the water volume from the solute volume, κ parameter, and water
activity.

This uses κ-Köhler-type relations where:
- V_water = V_solute × ( κ / (1/aw - 1) ), ensuring that for aw → 0,
  V_water → 0.

**Parameters**

- `volume_solute` (`Union[float, NDArray[np.float64]]`) — Volume of solute in m³.
- `kappa` (`Union[float, NDArray[np.float64]]`) — Dimensionless hygroscopicity.
- `water_activity` (`Union[float, NDArray[np.float64]]`) — Dimensionless water activity in [0, 1]. Values at unity are capped just below unity before computing water volume.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Water volume in m³ on the broadcast shape of the inputs.

**Examples**

``` py title="Example Usage"
import particula as par
v_water = par.particles.get_water_volume_from_kappa(1e-19, 0.5, 0.95)
print(f"{v_water:.4e} m³")
# Output: 9.5000e-19 m³
```

> **References**
>
> - Petters, M. D. & Kreidenweis, S. M. (2007). "A single parameter
>   representation of hygroscopic growth and cloud condensation nucleus
>   activity." Atmos. Chem. Phys.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_kappa_volumes.py#L90-L130)

## particula.particles.properties.convert_kappa_volumes.get_water_volume_in_mixture

*function*

```python
def get_water_volume_in_mixture(volume_solute_dry: Union[float, np.ndarray], volume_fraction_water: Union[float, np.ndarray]) -> Union[float, np.ndarray]
```

Calculate water volume in mixture from specified water fraction.

The relationship is:

- V_water = (φ_water × V_solute_dry) / (1 - φ_water)
    - φ_water is the water volume fraction.

**Parameters**

- `volume_solute_dry` (`Union[float, np.ndarray]`) — Volume of the solute (float), excluding water.
- `volume_fraction_water` (`Union[float, np.ndarray]`) — Fraction of water volume in the total mixture (float, 0 ≤ φ_water < 1).

**Returns**

- (`Union[float, np.ndarray]`) — The water volume (float), in the same units as volume_solute_dry.

**Examples**

``` py title="Example Usage"
import particula as par
v_water = par.particles.get_water_volume_in_mixture(100.0, 0.8)
print(f"{v_water:.1f}")
# Output: 400.0
```

> **References**
>
> - "Volume Fractions in Mixture Calculations," Standard Chemistry Texts.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/convert_kappa_volumes.py#L186-L218)
