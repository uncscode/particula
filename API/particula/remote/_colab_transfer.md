# particula.remote._colab_transfer

*module*

Stage an approved private workload and verify immediate Colab copies.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L1-L1)

## particula.remote._colab_transfer._before_receipt

*function*

```python
def _before_receipt(receipt: Path, staged: Path) -> bool
```

Allow later transfer only if both publication markers are absent.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L298-L303)

## particula.remote._colab_transfer._bootstrap

*function*

```python
def _bootstrap(cli: Colab, status: dict, run: dict, action: str, *args: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L73-L117)

## particula.remote._colab_transfer._completion

*function*

```python
def _completion(run: dict, status: dict, folder: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L212-L260)

## particula.remote._colab_transfer._diagnostics

*function*

```python
def _diagnostics(cli: Colab, run: dict, status: dict, attempt: Path, folder: Path) -> None
```

Check an existing private record before considering a new download.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L466-L507)

## particula.remote._colab_transfer._evidence_size

*function*

```python
def _evidence_size(path: Path) -> int
```

Reject non-files and linked evidence without following the entry.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L428-L436)

## particula.remote._colab_transfer._journal

*function*

```python
def _journal(run: dict, status: dict, manifest: dict) -> dict
```

Commit the bound completion and the verified copies in one record.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L289-L295)

## particula.remote._colab_transfer._probe

*function*

```python
def _probe(run: dict, reply: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L28-L70)

## particula.remote._colab_transfer._publish_copies

*function*

```python
def _publish_copies(attempt: Path, expected: str) -> None
```

Publish only the exact staged record, without replacing any entry.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L374-L388)

## particula.remote._colab_transfer._publish_export

*function*

```python
def _publish_export(run: dict, status: dict, attempt: Path, expected: dict) -> None
```

Bind completion and copies before publishing the final record.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L522-L541)

## particula.remote._colab_transfer._save_product

*function*

```python
def _save_product(source: Path, destination: Path) -> None
```

Preserve any partial export and reject conflicting bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L510-L519)

## particula.remote._colab_transfer._valid_diagnostics

*function*

```python
def _valid_diagnostics(path: Path, run: dict, expected: str) -> bool
```

Apply the same private stream limits to existing and new records.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L453-L463)

## particula.remote._colab_transfer._valid_tail

*function*

```python
def _valid_tail(value: object) -> bool
```

Check the minimum raw bytes that could produce a worker tail.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L439-L450)

## particula.remote._colab_transfer._verify_completion

*function*

```python
def _verify_completion(run: dict, status: dict, attempt: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L263-L286)

## particula.remote._colab_transfer.export

*function*

```python
def export(cli: Colab, run: dict, status: dict, attempt: Path) -> None
```

Validate completion independently and publish only complete results.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L544-L601)

## particula.remote._colab_transfer.launch

*function*

```python
def launch(cli: Colab, run: dict, status: dict, attempt: Path, request_hash: str) -> None
```

Mark an uncertain send durably before invoking command-mode SSH.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L178-L209)

## particula.remote._colab_transfer.resume_journal

*function*

```python
def resume_journal(run: dict, status: dict, attempt: Path) -> None
```

Recover terminal execution independently of publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L306-L371)

## particula.remote._colab_transfer.stage

*function*

```python
def stage(cli: Colab, run: dict, status: dict, attempt: Path, files: Path, wheels: Path) -> str
```

Probe first, then send only verified snapshots of declared bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L120-L175)

## particula.remote._colab_transfer.verify_local

*function*

```python
def verify_local(run: dict, status: dict, attempt: Path, *, recover: bool = False) -> dict
```

Verify local proof before finishing an interrupted publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L391-L425)
