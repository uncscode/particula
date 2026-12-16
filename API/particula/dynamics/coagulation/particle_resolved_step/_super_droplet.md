# particula.dynamics.coagulation.particle_resolved_step._super_droplet

*module*

Private single-collection reference for one resolved mixing volume.

Shima et al. (2009), Eq. 20 and §5.1.3, https://doi.org/10.1002/qj.441.
A uniform matching includes each *distinct* pair with probability 1/F,
where F = n(n-1)/(2 floor(n/2)). For counts a >= b and kernel K [m³/s],
a selected pair loses b members with probability F K a h/V. The expected
loss K a b h/V excludes encounters within a slot and assumes continuous
uniform tickets. Rates are frozen for h.

NumPy float64 tickets have spacing q = 2**-53. With strict U < p the
acceptance probability is ceil(p/q) q. The absolute discretization error
relative to the computed p is less than q per decision, hence less than
b q members in expected loss per selected pair. Reject 0 < p < q because
even the smallest such probability would occupy a full ticket interval.
Near q, admission compares the exact probability of the represented
binary64 inputs with q before rounding the probability for U < p.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L1-L1)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._Indices

*attribute* · *module attribute*

```python
_Indices = NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L37-L37)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._PairKernel

*attribute* · *module attribute*

```python
_PairKernel = Callable[[_Indices, _Indices], _Values]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L39-L39)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._TICKET_QUANTUM

*attribute* · *module attribute*

```python
_TICKET_QUANTUM = 2.0 ** -53
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L41-L41)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._TINY

*attribute* · *module attribute*

```python
_TINY = np.finfo(np.float64).tiny
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L40-L40)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._Values

*attribute* · *module attribute*

```python
_Values = NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L38-L38)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics

*class* · *dataclass*

```python
class _Diagnostics
```

One pass, with count statistics measured at entry and losses positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L44-L64)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.accepted

*attribute* · *instance attribute*

```python
accepted: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L55-L55)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.active_after

*attribute* · *instance attribute*

```python
active_after: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L50-L50)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.active_before

*attribute* · *instance attribute*

```python
active_before: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L49-L49)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.candidates

*attribute* · *instance attribute*

```python
candidates: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L54-L54)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.charge_residual

*attribute* · *instance attribute*

```python
charge_residual: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L63-L63)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.deficit

*attribute* · *class attribute* · *instance attribute*

```python
deficit: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L64-L64)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.effective_sample_size

*attribute* · *instance attribute*

```python
effective_sample_size: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L52-L52)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.freed

*attribute* · *instance attribute*

```python
freed: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L58-L58)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.largest_share

*attribute* · *instance attribute*

```python
largest_share: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L53-L53)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.max_probability

*attribute* · *instance attribute*

```python
max_probability: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L60-L60)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.members

*attribute* · *instance attribute*

```python
members: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L51-L51)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.probability_bound

*attribute* · *instance attribute*

```python
probability_bound: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L59-L59)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.represented_loss

*attribute* · *instance attribute*

```python
represented_loss: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L56-L56)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.species_residual

*attribute* · *instance attribute*

```python
species_residual: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L61-L61)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.splits

*attribute* · *instance attribute*

```python
splits: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L57-L57)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.time_step

*attribute* · *instance attribute*

```python
time_step: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L48-L48)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.volume_residual

*attribute* · *instance attribute*

```python
volume_residual: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L62-L62)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Diagnostics.__init__

*method*

```python
def __init__(time_step: float, active_before: int, active_after: int, members: int, effective_sample_size: float, largest_share: float, candidates: int, accepted: int, represented_loss: int, splits: int, freed: int, probability_bound: float, max_probability: float, species_residual: tuple[float, ...], volume_residual: float, charge_residual: float, deficit: int = 0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L0-L0)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._Inventory

*class* · *dataclass*

```python
class _Inventory
```

Extensive quantities for one box, independent of slot occupancy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L75-L82)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Inventory.charge

*attribute* · *instance attribute*

```python
charge: Fraction
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L82-L82)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Inventory.members

*attribute* · *instance attribute*

```python
members: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L79-L79)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Inventory.species

*attribute* · *instance attribute*

```python
species: _Values
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L80-L80)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Inventory.volume

*attribute* · *instance attribute*

```python
volume: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L81-L81)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Inventory.__init__

*method*

```python
def __init__(members: int, species: _Values, volume: float, charge: Fraction) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L0-L0)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._PairLaw

*class* · *dataclass*

```python
class _PairLaw
```

Selected lookup and aligned (K, count) maxima for feasible pairs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L228-L234)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._PairLaw.counts

*attribute* · *instance attribute*

```python
counts: _Values
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L234-L234)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._PairLaw.kernel

*attribute* · *instance attribute*

```python
kernel: _PairKernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L232-L232)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._PairLaw.kernels

*attribute* · *instance attribute*

```python
kernels: _Values
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L233-L233)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._PairLaw.__init__

*method*

```python
def __init__(kernel: _PairKernel, kernels: _Values, counts: _Values) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L0-L0)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._Proposal

*class* · *dataclass*

```python
class _Proposal
```

Detached native arrays and the corresponding pass summary.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L67-L72)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Proposal.diagnostics

*attribute* · *instance attribute*

```python
diagnostics: _Diagnostics
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L72-L72)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Proposal.particle

*attribute* · *instance attribute*

```python
particle: ParticleData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L71-L71)

### particula.dynamics.coagulation.particle_resolved_step._super_droplet._Proposal.__init__

*method*

```python
def __init__(particle: ParticleData, diagnostics: _Diagnostics) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L0-L0)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._accepted

*function*

```python
def _accepted(probabilities: _Values, tickets: _Values) -> NDArray[np.bool_]
```

Use one independent uniform [0, 1) ticket per candidate.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L333-L335)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._admit

*function*

```python
def _admit(law: _PairLaw, factor: int, h: float, volume: float, ceiling: float) -> float
```

Bound every possible pairing before permuting any slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L237-L283)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._check_conservation

*function*

```python
def _check_conservation(before: _Inventory, after: _Inventory, loss: int) -> None
```

Require exact debits and charge, with one-pass fp64 mass roundoff.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L375-L386)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._collect

*function*

```python
def _collect(particle: ParticleData, pairs: _Indices) -> tuple[int, int]
```

Apply accepted pairs to detached storage and return loss and splits.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L338-L372)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._exact_rate

*function*

```python
def _exact_rate(kernel: float, count: int, factor: int, volume: float) -> Fraction
```

Evaluate the rate [1/s] for the represented binary64 inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L221-L225)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._factor

*function*

```python
def _factor(n: int) -> int
```

Return the inverse inclusion probability, or zero for no pairs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L195-L197)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._inventory

*function*

```python
def _inventory(particle: ParticleData) -> _Inventory
```

Check native derived quantities and sum counts without fp64 debits.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L85-L122)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._mapped_file

*function*

```python
def _mapped_file(array: _Values) -> tuple[int, int] | None
```

Trace state to NumPy-owned storage or a named mapping.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L125-L146)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._matching

*function*

```python
def _matching(permutation: _Indices) -> _Indices
```

Return read-only adjacent pairs, leaving the odd last slot idle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L200-L205)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._preflight

*function*

```python
def _preflight(particle: ParticleData, allow_passive_charge: bool, extension_fields: ExtensionFields | None) -> _Inventory
```

Admit only independent destinations with supported transport laws.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L149-L192)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._propose

*function*

```python
def _propose(particle: ParticleData, *, temperature: float, pressure: float, h: float, rng: np.random.Generator, kernel: _PairKernel, kernel_bound: float, ceiling: float = 1.0, allow_passive_charge: bool = False, extension_fields: ExtensionFields | None = None) -> _Proposal
```

Propose a frozen pass without modifying the native box.

Native state must trace to NumPy-owned arrays or named NumPy memory
maps with stable paths. Views backed by opaque owners such as DLPack
capsules and ctypes proxies are unsupported.
Each mapped destination must use a separate file from all other state,
even for disjoint offsets. Read-only kernel results are independent
of this destination check. Both intermediate products and the final
rate F * K * a / V must fit float64, even for finite p. A maximum h
bounds the certificate only. Selected pairs can still fail resolution.
A positive selected p below 2**-53 aborts the pass without resampling.

**Parameters**

- `particle` (`ParticleData`) — One resolved box with integral counts and kg per member.
- `temperature` (`float`) — Positive air temperature [K].
- `pressure` (`float`) — Positive air pressure [Pa].
- `h` (`float`) — Nonnegative duration [s].
- `rng` (`np.random.Generator`) — Staged generator, advanced only on successful nonzero work.
- `kernel` (`_PairKernel`) — Pure symmetric lookup on two read-only slot index vectors, returning one prescribed float64 value [m³/s] per pair.
- `kernel_bound` (`float`) — Certified upper bound [m³/s] over all active pairs. A zero certificate skips the lookup and all draws.
- `ceiling` (`float`) (default: `1.0`) — Maximum admitted probability in (0, 1].
- `allow_passive_charge` (`bool`) (default: `False`) — Explicit consent to ignore electrostatics.
- `extension_fields` (`ExtensionFields | None`) (default: `None`) — Owning box ExtensionFields or None.

**Returns**

- (`_Proposal`) — Independent particle data and diagnostics. The owner controls commit.

**Raises**

- `TypeError` — Unsupported inputs or generator.
- `ValueError` — Invalid state, kernel, controls, bound or ticket resolution.
- `ArithmeticError` — Overflow or an inconsistent inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L389-L459)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._rates

*function*

```python
def _rates(kernel: _Values, counts: _Values, factor: int, volume: float) -> _Values
```

Compute vector rates [1/s], with subnormal results handled separately.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L208-L218)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._run_pass

*function*

```python
def _run_pass(particle: ParticleData, temperature: float, pressure: float, h: float, rng: np.random.Generator, prepare: Callable[[ParticleData, _Indices, float, float], _PairLaw], ceiling: float, allow_passive_charge: bool, extension_fields: ExtensionFields | None) -> _Proposal
```

Admit a frozen law on detached state before drawing a whole-box match.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L462-L546)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet._selected_probabilities

*function*

```python
def _selected_probabilities(pairs: _Indices, weights: _Values, kernel: _PairKernel, bound: float, factor: int, h: float, volume: float) -> _Values
```

Check selected kernels and return ticket-resolvable probabilities.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet.py#L286-L330)
