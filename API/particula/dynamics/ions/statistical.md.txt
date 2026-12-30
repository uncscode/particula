# particula.dynamics.ions.statistical

*module*

Box-local production, attachment and recombination of atmospheric ions.

Free monomers and neutral recombination products occupy distinct pools outside
the aerosol. Only attached ion material participates in the fitted population.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L1-L1)

## particula.dynamics.ions.statistical.DEPLETION_ROUNDOFF

*attribute* · *module attribute*

```python
DEPLETION_ROUNDOFF = 8.0 * float(np.finfo(np.float64).eps)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L33-L33)

## particula.dynamics.ions.statistical._COUNT_LIMIT

*attribute* · *module attribute*

```python
_COUNT_LIMIT = 2 ** 52
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L34-L34)

## particula.dynamics.ions.statistical._ION_MASS

*attribute* · *module attribute*

```python
_ION_MASS = np.array([POSITIVE_ION_MASS, NEGATIVE_ION_MASS])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L29-L29)

## particula.dynamics.ions.statistical._MAX_BYTES

*attribute* · *module attribute*

```python
_MAX_BYTES = 256 * 1024 ** 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L35-L35)

## particula.dynamics.ions.statistical.StatisticalIonInventory

*class* · *dataclass*

```python
class StatisticalIonInventory
```

Explicit ion counts and their reserved dry material columns.

**Attributes**

- `columns` (`tuple[int, int]`) — Positive and negative attached-ion dry species positions.
- `counts` (`np.ndarray`) — Physical counts per box in positive, negative, neutral order. Each neutral contains one monomer of each polarity.
- `box_ids` (`tuple[int, ...]`) — Logical IDs of physical boxes in inventory order.
- `registry` (`tuple[int, ...]`) — Dry material IDs in the bound simulation order.
- `species` (`tuple[str, ...]`) — Dry material names in the bound simulation order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L38-L118)

### particula.dynamics.ions.statistical.StatisticalIonInventory.box_ids

*attribute* · *instance attribute*

```python
box_ids: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L53-L53)

### particula.dynamics.ions.statistical.StatisticalIonInventory.columns

*attribute* · *instance attribute*

```python
columns: tuple[int, int]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L51-L51)

### particula.dynamics.ions.statistical.StatisticalIonInventory.counts

*attribute* · *instance attribute*

```python
counts: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L52-L52)

### particula.dynamics.ions.statistical.StatisticalIonInventory.registry

*attribute* · *instance attribute*

```python
registry: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L54-L54)

### particula.dynamics.ions.statistical.StatisticalIonInventory.species

*attribute* · *instance attribute*

```python
species: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L55-L55)

### particula.dynamics.ions.statistical.StatisticalIonInventory.__init__

*method*

```python
def __init__(columns: tuple[int, int], counts: np.ndarray, box_ids: tuple[int, ...], registry: tuple[int, ...], species: tuple[str, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L0-L0)

### particula.dynamics.ions.statistical.StatisticalIonInventory.from_particles

*method* · *classmethod*

```python
def from_particles(particles, positive_species, negative_species, *, counts=None)
```

Bind explicit ion pools to a statistical aerosol.

**Parameters**

- `particles` — Statistical particles containing aerosol material.
- `positive_species` — Reserved nonvolatile positive-ion dry column.
- `negative_species` — Reserved nonvolatile negative-ion dry column.
- `counts` (default: `None`) — Optional array of shape (boxes, 3) of physical counts.

**Returns**

- Detached inventory, initially empty when counts are omitted.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L57-L88)

### particula.dynamics.ions.statistical.StatisticalIonInventory.validate

*method*

```python
def validate(particles)
```

Check box identities, materials and physical counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L90-L118)

## particula.dynamics.ions.statistical.StatisticalIonResult

*class* · *dataclass*

```python
class StatisticalIonResult
```

Accepted inventory and physical event totals by box for one interval.

**Attributes**

- `inventory` (`StatisticalIonInventory`) — Free ions and retained neutrals for the following step.
- `pairs` (`np.ndarray`) — Injected pairs.
- `recombined` (`np.ndarray`) — Pairs converted to neutral products.
- `attached` (`np.ndarray`) — Positive and negative monomers transferred to aerosols.
- `exported` (`np.ndarray`) — Neutral pairs removed by cleanup, including prior products.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L121-L137)

### particula.dynamics.ions.statistical.StatisticalIonResult.attached

*attribute* · *instance attribute*

```python
attached: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L136-L136)

### particula.dynamics.ions.statistical.StatisticalIonResult.exported

*attribute* · *instance attribute*

```python
exported: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L137-L137)

### particula.dynamics.ions.statistical.StatisticalIonResult.inventory

*attribute* · *instance attribute*

```python
inventory: StatisticalIonInventory
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L133-L133)

### particula.dynamics.ions.statistical.StatisticalIonResult.pairs

*attribute* · *instance attribute*

```python
pairs: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L134-L134)

### particula.dynamics.ions.statistical.StatisticalIonResult.recombined

*attribute* · *instance attribute*

```python
recombined: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L135-L135)

### particula.dynamics.ions.statistical.StatisticalIonResult.__init__

*method*

```python
def __init__(inventory: StatisticalIonInventory, pairs: np.ndarray, recombined: np.ndarray, attached: np.ndarray, exported: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L0-L0)

## particula.dynamics.ions.statistical._IonStage

*class* · *dataclass*

```python
class _IonStage
```

Private work arrays shared by the independent NumPy and Warp solvers.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L140-L153)

### particula.dynamics.ions.statistical._IonStage.charge

*attribute* · *instance attribute*

```python
charge: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L146-L146)

### particula.dynamics.ions.statistical._IonStage.count

*attribute* · *instance attribute*

```python
count: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L145-L145)

### particula.dynamics.ions.statistical._IonStage.counters

*attribute* · *instance attribute*

```python
counters: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L151-L151)

### particula.dynamics.ions.statistical._IonStage.density

*attribute* · *instance attribute*

```python
density: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L152-L152)

### particula.dynamics.ions.statistical._IonStage.keys

*attribute* · *instance attribute*

```python
keys: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L150-L150)

### particula.dynamics.ions.statistical._IonStage.ledger

*attribute* · *instance attribute*

```python
ledger: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L149-L149)

### particula.dynamics.ions.statistical._IonStage.mass

*attribute* · *instance attribute*

```python
mass: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L144-L144)

### particula.dynamics.ions.statistical._IonStage.origin

*attribute* · *instance attribute*

```python
origin: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L147-L147)

### particula.dynamics.ions.statistical._IonStage.pools

*attribute* · *instance attribute*

```python
pools: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L148-L148)

### particula.dynamics.ions.statistical._IonStage.volume

*attribute* · *instance attribute*

```python
volume: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L153-L153)

### particula.dynamics.ions.statistical._IonStage.__init__

*method*

```python
def __init__(mass: np.ndarray, count: np.ndarray, charge: np.ndarray, origin: np.ndarray, pools: np.ndarray, ledger: np.ndarray, keys: np.ndarray, counters: np.ndarray, density: np.ndarray, volume: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L0-L0)

## particula.dynamics.ions.statistical._advance

*function*

```python
def _advance(aerosol, inventory, time_step, production_rate, recombination, cleanup, omitted, max_events, device, algorithm_mode, uses)
```

Stage NumPy evidence until every box and inventory has succeeded.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L468-L552)

## particula.dynamics.ions.statistical._advance_numpy

*function*

```python
def _advance_numpy(stage, columns, duration, production, recombination, omitted, max_events, uses)
```

Run independent Gillespie races over each parcel on the CPU.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L330-L372)

## particula.dynamics.ions.statistical._apply_event

*function*

```python
def _apply_event(stage, box, event, columns)
```

Commit one selected event to scratch and record the physical transfer.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L262-L294)

## particula.dynamics.ions.statistical._change

*function*

```python
def _change(values, index, amount)
```

Clear roundoff at count depletion and reject unrepresentable changes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L247-L259)

## particula.dynamics.ions.statistical._changes_race

*function*

```python
def _changes_race(without, prefix, ticket)
```

Compare the total and any realized selection without new draws.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L297-L306)

## particula.dynamics.ions.statistical._get_frequency

*function*

```python
def _get_frequency(coefficient, left, right, volume)
```

Return events/s for a pair with transfer min(1, left, right).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L198-L210)

## particula.dynamics.ions.statistical._get_rates

*function*

```python
def _get_rates(stage, box, production, recombination, omitted, uses)
```

Return birth, recombination and attachment hazards in s⁻¹.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L213-L244)

## particula.dynamics.ions.statistical._get_stage

*function*

```python
def _get_stage(layout, inventory, max_events)
```

Pack detached wet cohorts with room for one new daughter per event.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L156-L195)

## particula.dynamics.ions.statistical._record_race

*function*

```python
def _record_race(uses, rates, prefix, fitted, ticket=None)
```

Remove each candidate process in turn to check its contribution.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L309-L327)

## particula.dynamics.ions.statistical._validate_inputs

*function*

```python
def _validate_inputs(aerosol, inventory, production_rate, recombination, cleanup, omitted, max_events)
```

Check the LF2013 forcing, ion binding, kinetic rates and work limit.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L375-L411)

## particula.dynamics.ions.statistical.advance_statistical_ions

*function*

```python
def advance_statistical_ions(aerosol, inventory, time_step, *, production_rate=0.0, recombination=1.7e-12, cleanup=False, omitted='reject', max_events=1024, device='numpy', algorithm_mode='optimized')
```

Advance ion processes and commit all aerosol boxes together on success.

**Parameters**

- `aerosol` — Statistical aerosol at 298.15 K and 101325 Pa. Attached ions occupy reserved dry columns. Free ions are external to these rows.
- `inventory` — Bound positive, negative and neutral counts, left unchanged.
- `time_step` — Physical interval in seconds.
- `production_rate` (default: `0.0`) — Ion pairs supplied per m³ of air per second.
- `recombination` (default: `1.7e-12`) — Opposite-polarity recombination coefficient in m³/s.
- `cleanup` (default: `False`) — Export all neutral products after a positive interval.
- `omitted` (default: `'reject'`) — LF2013 repulsive-rate policy, reject, lower or upper.
- `max_events` (default: `1024`) — Per-box budget for the combined event race.
- `device` (default: `'numpy'`) — "numpy", Warp "cpu" or explicit "cuda:N".
- `algorithm_mode` (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default) or ``"reference"``.

**Returns**

- StatisticalIonResult including the inventory for the next interval.
- Aerosol number is unchanged. The ion ledger closes number, charge
- and material transfers. Aerosol-aerosol collisions run separately.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/ions/statistical.py#L414-L465)
