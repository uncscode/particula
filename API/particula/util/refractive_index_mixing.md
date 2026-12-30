# particula.util.refractive_index_mixing

*module*

Calculate the effective refractive index of a two-solute mixture.

To be removed, likely particula_beta only. -kyle

[View source](https://github.com/uncscode/particula/blob/main/particula/util/refractive_index_mixing.py#L1-L1)

## particula.util.refractive_index_mixing._finite_index

*function*

```python
def _finite_index(value)
```

Restrict evidence to ordinary real and complex scalars.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/refractive_index_mixing.py#L75-L85)

## particula.util.refractive_index_mixing._mix

*function*

```python
def _mix(m_zero, m_one, volume_zero, volume_one)
```

Keep arithmetic callbacks out of the caller's citation report.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/refractive_index_mixing.py#L88-L97)

## particula.util.refractive_index_mixing.get_effective_refractive_index

*function*

```python
def get_effective_refractive_index(m_zero: Union[float, complex], m_one: Union[float, complex], volume_zero: float, volume_one: float) -> Union[float, complex]
```

Calculate the effective refractive index of a two-solute mixture.

This helper averages (m - 1) / (m + 2) by volume, using the refractive
index m directly.
- r_eff = (v0 / (v0 + v1)) * ((m0 - 1) / (m0 + 2)) +
          (v1 / (v0 + v1)) * ((m1 - 1) / (m1 + 2))
    - r_eff is the volume-weighted average of the transformed indices,
    - m0, m1 are the refractive indices of each solute,
    - v0, v1 are the volumes of each solute.

Then the resulting refractive index is:
- n_eff = (2 × r_eff + 1) / (1 - r_eff).

**Parameters**

- `m_zero` (`Union[float, complex]`) — Refractive index of solute 0 (float or complex).
- `m_one` (`Union[float, complex]`) — Refractive index of solute 1 (float or complex).
- `volume_zero` (`float`) — Volume of solute 0.
- `volume_one` (`float`) — Volume of solute 1.

**Returns**

- (`Union[float, complex]`) — Effective refractive index of the mixture (float or complex).

**Examples**

``` py title="Mix components in a 2:1 volume ratio"
import particula as par
n_mix = par.util.get_effective_refractive_index(1.33, 1.50, 2.0, 1.0)
print(f"{n_mix:.5f}")
# Output: 1.38480
```

> **References**
>
> - For background on refractive index and density, see Y. Liu &
>   P. H. Daum, "Relationship of refractive index to mass
>   density and self-consistency mixing rules for multicomponent
>   mixtures like ambient aerosols," Journal of Aerosol Science,
>   vol. 39(11), pp. 974–986, 2008.
>   DOI: 10.1016/j.jaerosci.2008.06.006
> - Wikipedia contributors, "Refractive index," Wikipedia.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/refractive_index_mixing.py#L13-L72)
