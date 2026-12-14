# particula.remote._runner

*module*

Private child process for one explicitly authorized local attempt.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_runner.py#L1-L1)

## particula.remote._runner._publish

*function*

```python
def _publish(run: dict, work: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_runner.py#L97-L111)

## particula.remote._runner._run_script

*function*

```python
def _run_script(entry: Path, arguments: list[str]) -> None
```

Keep the script's main module installed through interpreter shutdown.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_runner.py#L22-L37)

## particula.remote._runner.execute

*function*

```python
def execute(run: dict, work: Path, trusted: bool) -> None
```

Execute a verified reservation in the fresh child process.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_runner.py#L58-L75)

## particula.remote._runner.finalize_script

*function*

```python
def finalize_script(reservation_sha256: str) -> None
```

Publish final script outputs without importing or running it again.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_runner.py#L78-L94)

## particula.remote._runner.main

*function*

```python
def main(approved: str, trusted: bool) -> None
```

Recompute from staged bytes before invoking any workload.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_runner.py#L40-L55)
