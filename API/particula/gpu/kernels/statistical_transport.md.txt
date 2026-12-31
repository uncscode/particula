# particula.gpu.kernels.statistical_transport

*module*

Warp kernels for conservative transport of fitted statistical subgroups.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L1-L1)

## particula.gpu.kernels.statistical_transport._MIN_COUNT

*attribute* · *module attribute*

```python
_MIN_COUNT = wp.constant(wp.float64(MIN_POSITIVE_COUNT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L10-L10)

## particula.gpu.kernels.statistical_transport._RowWorkspace

*class*

```python
class _RowWorkspace
```

Per-row scratch shared by sequential device layout passes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L219-L228)

### particula.gpu.kernels.statistical_transport._RowWorkspace.first

*attribute* · *instance attribute*

```python
first: wp.array(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L223-L223)

### particula.gpu.kernels.statistical_transport._RowWorkspace.labels

*attribute* · *instance attribute*

```python
labels: wp.array(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L225-L225)

### particula.gpu.kernels.statistical_transport._RowWorkspace.lengths

*attribute* · *instance attribute*

```python
lengths: wp.array(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L224-L224)

### particula.gpu.kernels.statistical_transport._RowWorkspace.maximum

*attribute* · *instance attribute*

```python
maximum: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L227-L227)

### particula.gpu.kernels.statistical_transport._RowWorkspace.minimum

*attribute* · *instance attribute*

```python
minimum: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L226-L226)

### particula.gpu.kernels.statistical_transport._RowWorkspace.scores

*attribute* · *instance attribute*

```python
scores: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L228-L228)

## particula.gpu.kernels.statistical_transport._adjust_layout

*function*

```python
def _adjust_layout(weights: wp.array2d(dtype=wp.float64), starts: wp.array2d(dtype=wp.int32), order: wp.array(dtype=wp.int32), classes: wp.array(dtype=wp.int32), diameter: wp.array(dtype=wp.float64), priority: wp.array(dtype=wp.float64), parcel: int, ratio: wp.float64, limit: int, core: int, attempts: int, fill_only: int, rows: _RowWorkspace, status: wp.array(dtype=wp.int32))
```

Move feasible boundaries in sequence on the device.

**Parameters**

- `weights` (`wp.array2d(dtype=wp.float64)`) — Number of copies of each subgroup per parcel.
- `starts` (`wp.array2d(dtype=wp.int32)`) — Candidate row starts, indexed by parcel and catalog member.
- `order` (`wp.array(dtype=wp.int32)`) — Catalog member indices in deterministic traversal order.
- `classes` (`wp.array(dtype=wp.int32)`) — Joint charge, wet tier and dominant species label.
- `diameter` (`wp.array(dtype=wp.float64)`) — Representative dry diameter (m) per catalog subgroup.
- `priority` (`wp.array(dtype=wp.float64)`) — Normalized weight assigned to each compact subgroup.
- `parcel` (`int`) — Target parcel index.
- `ratio` (`wp.float64`) — Maximum largest/smallest diameter ratio of a merged row.
- `limit` (`int`) — Maximum compact subgroups in one mapped row.
- `core` (`int`) — Target occupied core row count.
- `attempts` (`int`) — Maximum requested direct boundary moves.
- `fill_only` (`int`) — One to stop when core slots are filled, zero to redistribute.
- `rows` (`_RowWorkspace`) — Reusable device workspace of row sums and extrema.
- `status` (`wp.array(dtype=wp.int32)`) — Transaction error, novel-arrival flag and completed move count.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L420-L476)

## particula.gpu.kernels.statistical_transport._compute_priorities

*function*

```python
def _compute_priorities(weights: wp.array2d(dtype=wp.float64), inventory: wp.array2d(dtype=wp.float64), totals: wp.array(dtype=wp.float64), parcel: int, blend: wp.float64, priorities: wp.array(dtype=wp.float64))
```

Calculate per-subgroup allocation priorities.

**Parameters**

- `weights` (`wp.array2d(dtype=wp.float64)`) — Number of copies of each subgroup per parcel.
- `inventory` (`wp.array2d(dtype=wp.float64)`) — Catalog counts, water (kg), cloud counts and dry species kg.
- `totals` (`wp.array(dtype=wp.float64)`) — Parcel totals in the same column order as inventory.
- `parcel` (`int`) — Target parcel index.
- `blend` (`wp.float64`) — Applied cloud allocation fraction in [0, 1].
- `priorities` (`wp.array(dtype=wp.float64)`) — Destination for normalized subgroup priorities.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L87-L158)

## particula.gpu.kernels.statistical_transport._compute_totals

*function*

```python
def _compute_totals(weights: wp.array2d(dtype=wp.float64), inventory: wp.array2d(dtype=wp.float64), parcel: int, totals: wp.array(dtype=wp.float64))
```

Sum one physical inventory column in stable catalog order.

**Parameters**

- `weights` (`wp.array2d(dtype=wp.float64)`) — Number of copies of each subgroup per parcel.
- `inventory` (`wp.array2d(dtype=wp.float64)`) — Catalog counts, water (kg), cloud counts and dry species kg.
- `parcel` (`int`) — Target parcel index.
- `totals` (`wp.array(dtype=wp.float64)`) — Parcel totals in the same column order as inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L65-L84)

## particula.gpu.kernels.statistical_transport._find_merge

*function*

```python
def _find_merge(row_count: int, recipient: int, ratio: wp.float64, limit: int, core: int, rows: _RowWorkspace)
```

Choose the lowest priority compatible adjacent pair for a merge.

**Parameters**

- `row_count` (`int`) — Number of occupied rows in the candidate layout.
- `recipient` (`int`) — Row reserved for a split, or -1 when none can split.
- `ratio` (`wp.float64`) — Maximum largest/smallest diameter ratio of a merged row.
- `limit` (`int`) — Maximum compact subgroups in one mapped row.
- `core` (`int`) — Target occupied core row count.
- `rows` (`_RowWorkspace`) — Reusable device workspace of row sums and extrema.

**Returns**

- Left row index and combined priority of the selected pair.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L279-L321)

## particula.gpu.kernels.statistical_transport._move_boundary

*function*

```python
def _move_boundary(weights: wp.array2d(dtype=wp.float64), starts: wp.array2d(dtype=wp.int32), order: wp.array(dtype=wp.int32), classes: wp.array(dtype=wp.int32), diameter: wp.array(dtype=wp.float64), priority: wp.array(dtype=wp.float64), parcel: int, ratio: wp.float64, limit: int, core: int, fill_only: int, rows: _RowWorkspace)
```

Apply one compatible merge or priority-weighted split.

**Parameters**

- `weights` (`wp.array2d(dtype=wp.float64)`) — Number of copies of each subgroup per parcel.
- `starts` (`wp.array2d(dtype=wp.int32)`) — Candidate row starts, indexed by parcel and catalog member.
- `order` (`wp.array(dtype=wp.int32)`) — Catalog member indices in deterministic traversal order.
- `classes` (`wp.array(dtype=wp.int32)`) — Joint charge, wet tier and dominant species label.
- `diameter` (`wp.array(dtype=wp.float64)`) — Representative dry diameter (m) per catalog subgroup.
- `priority` (`wp.array(dtype=wp.float64)`) — Normalized weight assigned to each compact subgroup.
- `parcel` (`int`) — Target parcel index.
- `ratio` (`wp.float64`) — Maximum largest/smallest diameter ratio of a merged row.
- `limit` (`int`) — Maximum compact subgroups in one mapped row.
- `core` (`int`) — Target occupied core row count.
- `fill_only` (`int`) — One to stop when core slots are filled, zero to redistribute.
- `rows` (`_RowWorkspace`) — Reusable device workspace of row sums and extrema.

**Returns**

- One for a changed layout, zero when no move was feasible.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L360-L417)

## particula.gpu.kernels.statistical_transport._pack_arrivals

*function*

```python
def _pack_arrivals(weights: wp.array2d(dtype=wp.float64), starts: wp.array2d(dtype=wp.int32), order: wp.array(dtype=wp.int32), classes: wp.array(dtype=wp.int32), diameter: wp.array(dtype=wp.float64), parcel: int, ratio: wp.float64, limit: int, capacity: int, status: wp.array(dtype=wp.int32))
```

Pack a receiver within its class, diameter and capacity limits.

**Parameters**

- `weights` (`wp.array2d(dtype=wp.float64)`) — Number of copies of each subgroup per parcel.
- `starts` (`wp.array2d(dtype=wp.int32)`) — Candidate row starts, indexed by parcel and catalog member.
- `order` (`wp.array(dtype=wp.int32)`) — Catalog member indices in deterministic traversal order.
- `classes` (`wp.array(dtype=wp.int32)`) — Joint charge, wet tier and dominant species label.
- `diameter` (`wp.array(dtype=wp.float64)`) — Representative dry diameter (m) per catalog subgroup.
- `parcel` (`int`) — Target parcel index.
- `ratio` (`wp.float64`) — Maximum largest/smallest diameter ratio of a merged row.
- `limit` (`int`) — Maximum compact subgroups in one mapped row.
- `capacity` (`int`) — Available core and buffer slots in the receiver.
- `status` (`wp.array(dtype=wp.int32)`) — Transaction error, novel-arrival flag and completed move count.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L161-L216)

## particula.gpu.kernels.statistical_transport._split_row

*function*

```python
def _split_row(weights: wp.array2d(dtype=wp.float64), starts: wp.array2d(dtype=wp.int32), order: wp.array(dtype=wp.int32), priority: wp.array(dtype=wp.float64), parcel: int, recipient: int, rows: _RowWorkspace)
```

Split before the first member beyond half the chosen row's priority.

**Parameters**

- `weights` (`wp.array2d(dtype=wp.float64)`) — Multiplicity by parcel and subgroup.
- `starts` (`wp.array2d(dtype=wp.int32)`) — Mutable boundary mask.
- `order` (`wp.array(dtype=wp.int32)`) — Candidate subgroup traversal order.
- `priority` (`wp.array(dtype=wp.float64)`) — Allocation weight per subgroup.
- `parcel` (`int`) — Selected parcel index.
- `recipient` (`int`) — Non-singleton row selected for splitting.
- `rows` (`_RowWorkspace`) — Workspace containing the current row summaries.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L324-L357)

## particula.gpu.kernels.statistical_transport._stage_exchange

*function*

```python
def _stage_exchange(original: wp.array2d(dtype=wp.float64), inventory: wp.array2d(dtype=wp.float64), endpoint_minima: wp.array(dtype=wp.float64), staged: wp.array2d(dtype=wp.float64), starts: wp.array2d(dtype=wp.int32), donor: int, fraction: wp.float64, status: wp.array(dtype=wp.int32))
```

Stage a debit and credit for each subgroup.

**Parameters**

- `original` (`wp.array2d(dtype=wp.float64)`) — Committed weight by parcel and compact subgroup.
- `inventory` (`wp.array2d(dtype=wp.float64)`) — Subgroup counts in column zero, followed by inventories.
- `endpoint_minima` (`wp.array(dtype=wp.float64)`) — Lower or exact bound per unit source weight.
- `staged` (`wp.array2d(dtype=wp.float64)`) — Candidate weight ledger to write on the device.
- `starts` (`wp.array2d(dtype=wp.int32)`) — Candidate row starts, indexed by parcel and catalog member.
- `donor` (`int`) — Index of the sending parcel.
- `fraction` (`wp.float64`) — Fraction of physical multiplicity transferred.
- `status` (`wp.array(dtype=wp.int32)`) — Transaction error, novel-arrival flag and completed move count.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L13-L62)

## particula.gpu.kernels.statistical_transport._summarize_rows

*function*

```python
def _summarize_rows(weights: wp.array2d(dtype=wp.float64), starts: wp.array2d(dtype=wp.int32), order: wp.array(dtype=wp.int32), classes: wp.array(dtype=wp.int32), diameter: wp.array(dtype=wp.float64), priority: wp.array(dtype=wp.float64), parcel: int, rows: _RowWorkspace)
```

Collect class, joint diameter range, priority and membership per row.

**Parameters**

- `weights` (`wp.array2d(dtype=wp.float64)`) — Number of copies of each subgroup per parcel.
- `starts` (`wp.array2d(dtype=wp.int32)`) — Candidate row starts, indexed by parcel and catalog member.
- `order` (`wp.array(dtype=wp.int32)`) — Catalog member indices in deterministic traversal order.
- `classes` (`wp.array(dtype=wp.int32)`) — Joint charge, wet tier and dominant species label.
- `diameter` (`wp.array(dtype=wp.float64)`) — Representative dry diameter (m) per catalog subgroup.
- `priority` (`wp.array(dtype=wp.float64)`) — Normalized weight assigned to each compact subgroup.
- `parcel` (`int`) — Target parcel index.
- `rows` (`_RowWorkspace`) — Reusable device workspace of row sums and extrema.

**Returns**

- Number of occupied rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/statistical_transport.py#L231-L276)
