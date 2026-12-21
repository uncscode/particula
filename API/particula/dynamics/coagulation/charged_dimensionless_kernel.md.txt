# particula.dynamics.coagulation.charged_dimensionless_kernel

*module*

Dimensionless coagulation for the transition regime.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L1-L1)

## particula.dynamics.coagulation.charged_dimensionless_kernel._CORRECTION

*attribute* · *module attribute*

```python
_CORRECTION = 'coagulation.charged.attraction'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L337-L337)

## particula.dynamics.coagulation.charged_dimensionless_kernel._FIT

*attribute* · *module attribute*

```python
_FIT = 'coagulation.charged.hard_sphere'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L336-L336)

## particula.dynamics.coagulation.charged_dimensionless_kernel._MODEL

*attribute* · *module attribute*

```python
_MODEL = 'coagulation.charged.gopalakrishnan'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L335-L335)

## particula.dynamics.coagulation.charged_dimensionless_kernel._mask_diagnostics

*function*

```python
def _mask_diagnostics()
```

Hide collection and matrix selection from nested diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L323-L332)

## particula.dynamics.coagulation.charged_dimensionless_kernel._record_selection

*function*

```python
def _record_selection(selected, result, kn, potential)
```

Credit only selected terms for supplied dimensionless inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L340-L359)

## particula.dynamics.coagulation.charged_dimensionless_kernel.get_coulomb_kernel_chahl2019

*function*

```python
def get_coulomb_kernel_chahl2019(diffusive_knudsen: Union[float, NDArray[np.float64]], coulomb_potential_ratio: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Chahl and Gopalakrishnan (2019) dimensionless coagulation kernel.

This function accounts for the Coulomb potential between particles using
the Chahl and Gopalakrishnan (2019) approximation.

**Parameters**

- `diffusive_knudsen` (`Union[float, NDArray[np.float64]]`) — The diffusive Knudsen number (K_nD) [dimensionless].
- `coulomb_potential_ratio` (`Union[float, NDArray[np.float64]]`) — The Coulomb potential ratio (phi_E) [dimensionless].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The dimensionless coagulation kernel (H) [dimensionless].

> **References**
>
> - Chahl, H. S., & Gopalakrishnan, R. (2019). High potential, near free
>   molecular regime Coulombic collisions in aerosols and dusty plasmas.
>   Aerosol Science and Technology, 53(8), 933-957.
>   https://doi.org/10.1080/02786826.2019.1614522

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L362-L411)

## particula.dynamics.coagulation.charged_dimensionless_kernel.get_coulomb_kernel_dyachkov2007

*function*

```python
def get_coulomb_kernel_dyachkov2007(diffusive_knudsen: Union[float, NDArray[np.float64]], coulomb_potential_ratio: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Dyachkov et al. (2007) approximation for the dimensionless kernel.

This function accounts for the Coulomb potential between particles using
the Dyachkov et al. (2007) approximation.

**Parameters**

- `diffusive_knudsen` (`Union[float, NDArray[np.float64]]`) — The diffusive Knudsen number (K_nD) [dimensionless].
- `coulomb_potential_ratio` (`Union[float, NDArray[np.float64]]`) — The Coulomb potential ratio (phi_E) [dimensionless].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The dimensionless coagulation kernel (H) [dimensionless].

References:
- D'yachkov, L. G., Khrapak, A. G., Khrapak, S. A., & Morfill, G. E.
  (2007). Model of grain charging in collisional plasmas accounting for
  collisionless layer. Physics of Plasmas, 14, 042102.
  https://doi.org/10.1063/1.2713719

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L123-L175)

## particula.dynamics.coagulation.charged_dimensionless_kernel.get_coulomb_kernel_gatti2008

*function*

```python
def get_coulomb_kernel_gatti2008(diffusive_knudsen: Union[float, NDArray[np.float64]], coulomb_potential_ratio: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Gatti et al. (2008) approximation for the dimensionless kernel.

This function accounts for the Coulomb potential between particles using
the Gatti et al. (2008) approximation.

**Parameters**

- `diffusive_knudsen` (`Union[float, NDArray[np.float64]]`) — The diffusive Knudsen number (K_nD) [dimensionless].
- `coulomb_potential_ratio` (`Union[float, NDArray[np.float64]]`) — The Coulomb potential ratio (phi_E) [dimensionless].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The dimensionless coagulation kernel (H) [dimensionless].

References:
- Gatti, M., & Kortshagen, U. (2008). Analytical model of particle
  charging in plasmas over a wide range of collisionality. Physical Review
  E - Statistical, Nonlinear, and Soft Matter Physics, 78(4).
  https://doi.org/10.1103/PhysRevE.78.046402

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L178-L240)

## particula.dynamics.coagulation.charged_dimensionless_kernel.get_coulomb_kernel_gopalakrishnan2012

*function*

```python
def get_coulomb_kernel_gopalakrishnan2012(diffusive_knudsen: Union[float, NDArray[np.float64]], coulomb_potential_ratio: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Gopalakrishnan and Hogan (2012) dimensionless coagulation kernel.

This function accounts for the Coulomb potential between particles using
the Gopalakrishnan and Hogan (2012) approximation. Positive potential
denotes attraction. Particula uses Eqs. (17)–(18) only for potential
above 0.5 and minimum Knudsen number below 2.5. Otherwise it uses
Eq. (5), including at equality and outside the fitted regime.

**Parameters**

- `diffusive_knudsen` (`Union[float, NDArray[np.float64]]`) — The diffusive Knudsen number (K_nD) [dimensionless].
- `coulomb_potential_ratio` (`Union[float, NDArray[np.float64]]`) — The Coulomb potential ratio (phi_E) [dimensionless].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The dimensionless coagulation kernel (H) [dimensionless].

References:
- Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced collisions
  in aerosols and dusty plasmas. Physical Review E - Statistical, Nonlinear
  and Soft Matter Physics, 85(2).
  https://doi.org/10.1103/PhysRevE.85.026410

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L243-L320)

## particula.dynamics.coagulation.charged_dimensionless_kernel.get_dimensional_kernel

*function*

```python
def get_dimensional_kernel(dimensionless_kernel: NDArray[np.float64], coulomb_potential_ratio: NDArray[np.float64], sum_of_radii: NDArray[np.float64], reduced_mass: NDArray[np.float64], reduced_friction_factor: NDArray[np.float64]) -> NDArray[np.float64]
```

Calculate the dimensioned coagulation kernel for each particle pair.

This function computes the dimensioned coagulation kernel from the
dimensionless coagulation kernel and the reduced quantities. All inputs
are square matrices, representing all particle-particle interactions.

**Parameters**

- `dimensionless_kernel` (`NDArray[np.float64]`) — The dimensionless coagulation kernel (H) [dimensionless].
- `coulomb_potential_ratio` (`NDArray[np.float64]`) — The Coulomb potential ratio [dimensionless].
- `sum_of_radii` (`NDArray[np.float64]`) — The sum of the radii of the particles [m].
- `reduced_mass` (`NDArray[np.float64]`) — The reduced mass of the particles [kg].
- `reduced_friction_factor` (`NDArray[np.float64]`) — The reduced friction factor of the particles [kg/s].

**Returns**

- (`NDArray[np.float64]`) — The dimensioned coagulation kernel, as a square matrix, of all particle-particle interactions [m³/s].

> **References**
>
> - Gopalakrishnan and Hogan (2012), Coulomb-influenced collisions in
>   aerosols and dusty plasmas, Eq. (8a) solved for the pair rate.
>   https://doi.org/10.1103/PhysRevE.85.026410

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L17-L62)

## particula.dynamics.coagulation.charged_dimensionless_kernel.get_hard_sphere_kernel

*function*

```python
def get_hard_sphere_kernel(diffusive_knudsen: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Hard sphere approximation for the dimensionless coagulation kernel.

This function provides a hard sphere approximation for the dimensionless
coagulation kernel based on the diffusive Knudsen number.

**Parameters**

- `diffusive_knudsen` (`Union[float, NDArray[np.float64]]`) — The diffusive Knudsen number (K_nD) [dimensionless].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The dimensionless coagulation kernel (H) [dimensionless].

**Raises**

- `ValueError` — If diffusive_knudsen contains negative values, NaN, or
infinity.

References:
- Gopalakrishnan and Hogan (2011), Determination of the Transition
  Regime Collision Kernel from Mean First Passage Times, Eq. (14).
  https://doi.org/10.1080/02786826.2011.601775
- Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced
  collisions in aerosols and dusty plasmas. Physical Review E, 85, 026410,
  equation (5) for the hard-sphere fit and its four coefficients.
  https://doi.org/10.1103/PhysRevE.85.026410

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/charged_dimensionless_kernel.py#L65-L120)
