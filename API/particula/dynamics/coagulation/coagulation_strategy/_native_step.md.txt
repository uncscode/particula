# particula.dynamics.coagulation.coagulation_strategy._native_step

*module*

Staged native CPU coagulation using the existing rate/selector algorithms.

PMF/PDF concentrations are densities at unit volume. Resolved slots carry
equal positive counts during a merge; their common multiplicity scales the
selector's duration, leaving the physical volume and raw counts unchanged.
No caller array is written until the complete proposed state is validated.
RNG draws are not rolled back if selection or proposal validation fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L1-L1)

## particula.dynamics.coagulation.coagulation_strategy._native_step._NATIVE_CALL_KERNEL

*attribute* · *module attribute*

```python
_NATIVE_CALL_KERNEL = _call_strategy_kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L633-L633)

## particula.dynamics.coagulation.coagulation_strategy._native_step._NATIVE_NET_RATE

*attribute* · *module attribute*

```python
_NATIVE_NET_RATE = net_rate_native
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L634-L634)

## particula.dynamics.coagulation.coagulation_strategy._native_step._ORIG_CHARGED_LAWS

*attribute* · *module attribute*

```python
_ORIG_CHARGED_LAWS: dict[Any, tuple[int, Any]] = {models.HardSphereKernelStrategy: (MODEL_HARD_SPHERE, laws.get_hard_sphere_kernel_via_system_state), models.CoulombDyachkov2007KernelStrategy: (MODEL_DYACHKOV_2007, laws.get_coulomb_kernel_dyachkov2007_via_system_state), models.CoulombGatti2008KernelStrategy: (MODEL_GATTI_2008, laws.get_coulomb_kernel_gatti2008_via_system_state), models.CoulombGopalakrishnan2012KernelStrategy: (MODEL_GOPALAKRISHNAN_2012, laws.get_coulomb_kernel_gopalakrishnan2012_via_system_state), models.CoulumbChahl2019KernelStrategy: (MODEL_CHAHL_2019, laws.get_coulomb_kernel_chahl2019_via_system_state)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L48-L69)

## particula.dynamics.coagulation.coagulation_strategy._native_step._ORIG_PR_STEP

*attribute* · *module attribute*

```python
_ORIG_PR_STEP = particle_resolved_method.get_particle_resolved_coagulation_step
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L431-L431)

## particula.dynamics.coagulation.coagulation_strategy._native_step._call_strategy_kernel

*function*

```python
def _call_strategy_kernel(strategy: Any, particle: ParticleData, temperature: float, pressure: float, *, algorithm_mode: str = 'optimized', **options: Any) -> Any
```

Call ``strategy.kernel``, forwarding ``algorithm_mode`` if supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L206-L239)

## particula.dynamics.coagulation.coagulation_strategy._native_step._density_step

*function*

```python
def _density_step(strategy: Any, particle: ParticleData, temperature: float, pressure: float, time_step: float, *, algorithm_mode: str = 'optimized') -> ParticleData
```

Stage the existing number update, retaining fixed masses and charge.

Size-dependent composition can produce persistent per-species inventory
defects. This accepted PMF/PDF limitation is documented separately from
the resolved merge's species/charge conservation contract.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L434-L484)

## particula.dynamics.coagulation.coagulation_strategy._native_step._direct_kernel

*function*

```python
def _direct_kernel(strategy: Any, particle: ParticleData, temp: float, press: float, *, algorithm_mode: str = 'optimized') -> Any
```

Retain the existing charged-model direct callback and fallback policy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L302-L373)

## particula.dynamics.coagulation.coagulation_strategy._native_step._merge

*function*

```python
def _merge(particle: ParticleData, active: NDArray[np.int64], pairs: Any, extension_fields=None) -> None
```

Validate selector output, stage the merge, then publish in place.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L376-L428)

## particula.dynamics.coagulation.coagulation_strategy._native_step._validate_storage

*function*

```python
def _validate_storage(particle: ParticleData, resolved: bool) -> None
```

Reject unwritable or overlapping destinations before draws.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L183-L203)

## particula.dynamics.coagulation.coagulation_strategy._native_step.binned_kernel_data

*function*

```python
def binned_kernel_data(particle: ParticleData, edges: NDArray[np.float64]) -> ParticleData
```

Build temporary count-weighted material representatives, not new state.

Counts and species inventories are preserved across occupied bins. Charge
retains the existing median approximation for kernel evaluation only; this
temporary charge is never used for the authoritative merge bookkeeping.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L134-L180)

## particula.dynamics.coagulation.coagulation_strategy._native_step.kernel_edges

*function*

```python
def kernel_edges(particle: ParticleData, edges: Any, total_bins: Any, bins_per_decade: Any) -> NDArray[np.float64]
```

Generate the existing logarithmic grid from active native slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L108-L131)

## particula.dynamics.coagulation.coagulation_strategy._native_step.net_rate_native

*function*

```python
def net_rate_native(strategy: Any, particle: ParticleData, temperature: float, pressure: float, *, algorithm_mode: str = 'optimized') -> Any
```

Evaluate net coagulation rate (gain - loss) for ``algorithm_mode``.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L242-L299)

## particula.dynamics.coagulation.coagulation_strategy._native_step.step_native

*function*

```python
def step_native(strategy: Any, particle: ParticleData, temperature: float, pressure: float, time_step: float, *, extension_fields=None, algorithm_mode: str = 'optimized') -> ParticleData
```

Apply an admitted native step without changing process/RNG ownership.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L487-L630)

## particula.dynamics.coagulation.coagulation_strategy._native_step.validate_bin_controls

*function*

```python
def validate_bin_controls(edges: Any, total_bins: Any, bins_per_decade: Any) -> None
```

Validate mutable bin controls even on a zero-work step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L88-L105)

## particula.dynamics.coagulation.coagulation_strategy._native_step.validate_edges

*function*

```python
def validate_edges(edges: Any) -> NDArray[np.float64]
```

Require real, positive, strictly increasing kernel radius edges.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/_native_step.py#L72-L85)
