# particula.remote._queue

*module*

Private Linux worker ledger. Only short state transitions hold a writer.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L1-L1)

## particula.remote._queue.ACTIVE

*attribute* · *module attribute*

```python
ACTIVE = ('claimed', 'running', 'unknown')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L46-L46)

## particula.remote._queue.TERMINAL

*attribute* · *module attribute*

```python
TERMINAL = ('failed', 'cancelled', 'succeeded')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L45-L45)

## particula.remote._queue._SCHEMA

*attribute* · *module attribute*

```python
_SCHEMA = '\nCREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, policy TEXT);\nCREATE TABLE IF NOT EXISTS jobs (\n seq INTEGER PRIMARY KEY,\n endpoint TEXT NOT NULL, owner TEXT NOT NULL, submission_id TEXT NOT NULL,\n run_id TEXT NOT NULL, attempt TEXT UNIQUE NOT NULL, predecessor TEXT UNIQUE,\n scientific_sha256 TEXT NOT NULL, request_sha256 TEXT NOT NULL,\n plan_sha256 TEXT NOT NULL, case_id TEXT, sweep_id TEXT,\n cpus INTEGER, memory_mib INTEGER, walltime_s INTEGER, backend TEXT,\n state TEXT, submitted REAL, claimed REAL, finished REAL, heartbeat REAL,\n supervisor TEXT UNIQUE, boot TEXT, pid INTEGER, generation INTEGER,\n pgid INTEGER,\n gpu TEXT, device TEXT, cancel_requested REAL, exit_status INTEGER,\n failure TEXT, receipt_sha256 TEXT, resolution TEXT,\n UNIQUE(endpoint,owner,submission_id)\n);\nCREATE INDEX IF NOT EXISTS active ON jobs(state,seq);\nCREATE INDEX IF NOT EXISTS history ON jobs(run_id,seq);\n'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L26-L44)

## particula.remote._queue._check_admission

*function*

```python
def _check_admission(db, plan, key, previous)
```

Return a prior binding or validate eligibility against this snapshot.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L223-L260)

## particula.remote._queue._filesystem

*function*

```python
def _filesystem(path: Path) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L53-L71)

## particula.remote._queue._store

*function*

```python
def _store(root: Path, create: bool) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L113-L136)

## particula.remote._queue._wal

*function*

```python
def _wal(db, create)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L139-L158)

## particula.remote._queue.admissions

*function*

```python
def admissions()
```

Retain the last confirmed commit across publication and cleanup.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L320-L338)

## particula.remote._queue.admit

*function*

```python
def admit(db, plan: dict, *, key: str | None = None, previous: dict | None = None, verify_retry=None) -> dict
```

Reserve a key once. Each predecessor can have only one successor.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L263-L317)

## particula.remote._queue.boot

*function*

```python
def boot() -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L341-L342)

## particula.remote._queue.cancel

*function*

```python
def cancel(db, row: dict) -> dict
```

Linearize cancellation against claim and terminal publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L374-L387)

## particula.remote._queue.claim

*function*

```python
def claim(db, profile: dict) -> dict | None
```

Reserve CPU, memory and an optional physical UUID before any launch.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L345-L371)

## particula.remote._queue.connect

*function*

```python
def connect(root: Path, profile: dict, *, create: bool = False)
```

Open the same WAL ledger for all clients. Never reset a busy store.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L161-L196)

## particula.remote._queue.describe

*function*

```python
def describe(db, row: dict, profile: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L390-L405)

## particula.remote._queue.endpoint

*function*

```python
def endpoint(root: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L49-L50)

## particula.remote._queue.get

*function*

```python
def get(db, run_id: str, attempt: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L206-L212)

## particula.remote._queue.lookup

*function*

```python
def lookup(db, key: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L215-L220)

## particula.remote._queue.policy

*function*

```python
def policy(root: Path, path: Path) -> dict
```

Pin the actual endpoint, account and configured resource pool.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L74-L110)

## particula.remote._queue.transaction

*function*

```python
def transaction(db)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_queue.py#L199-L203)
