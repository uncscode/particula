# particula.remote._colab_transfer

*module*

Stage an approved private workload and verify immediate Colab copies.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L1-L1)

## particula.remote._colab_transfer.MAX_DIAGNOSTICS_BYTES

*attribute* · *module attribute*

```python
MAX_DIAGNOSTICS_BYTES = 131072
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L30-L30)

## particula.remote._colab_transfer._before_receipt

*function*

```python
def _before_receipt(receipt: Path, staged: Path) -> bool
```

Allow later transfer only if both publication markers are absent.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L415-L420)

## particula.remote._colab_transfer._bootstrap

*function*

```python
def _bootstrap(cli: Colab, status: dict, run: dict, action: str, *args: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L79-L151)

## particula.remote._colab_transfer._completion

*function*

```python
def _completion(run: dict, status: dict, folder: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L319-L377)

## particula.remote._colab_transfer._diagnostics

*function*

```python
def _diagnostics(cli: Colab, run: dict, status: dict, attempt: Path, folder: Path) -> None
```

Check an existing private record before considering a new download.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L609-L650)

## particula.remote._colab_transfer._environment_folder

*function*

```python
def _environment_folder(run: dict, status: dict) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L161-L165)

## particula.remote._colab_transfer._evidence_size

*function*

```python
def _evidence_size(path: Path) -> int
```

Reject non-files and linked evidence without following the entry.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L561-L569)

## particula.remote._colab_transfer._inventory

*function*

```python
def _inventory(run: dict, status: dict, attempt: Path, folder: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L755-L763)

## particula.remote._colab_transfer._journal

*function*

```python
def _journal(run: dict, status: dict, manifest: dict) -> dict
```

Commit the bound completion and the verified copies in one record.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L406-L412)

## particula.remote._colab_transfer._probe

*function*

```python
def _probe(run: dict, reply: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L33-L76)

## particula.remote._colab_transfer._publish_copies

*function*

```python
def _publish_copies(attempt: Path, expected: str) -> None
```

Publish only the exact staged record, without replacing any entry.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L491-L505)

## particula.remote._colab_transfer._publish_export

*function*

```python
def _publish_export(run: dict, status: dict, attempt: Path, expected: dict) -> None
```

Bind completion and copies before publishing the final record.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L665-L684)

## particula.remote._colab_transfer._remote_success

*function*

```python
def _remote_success(status: dict, checksum: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L744-L752)

## particula.remote._colab_transfer._retain_environment

*function*

```python
def _retain_environment(run: dict) -> bool
```

Only a retained or externally managed simulation can host follow-ups.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L154-L158)

## particula.remote._colab_transfer._save_export

*function*

```python
def _save_export(run: dict, status: dict, attempt: Path, folder: Path, local_work: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L812-L832)

## particula.remote._colab_transfer._save_product

*function*

```python
def _save_product(source: Path, destination: Path) -> None
```

Preserve any partial export and reject conflicting bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L653-L662)

## particula.remote._colab_transfer._upload_wheels

*function*

```python
def _upload_wheels(attempt: Path, wheels: Path, lock: dict, progress: Callable[..., None], upload: Callable[[Path, str], None]) -> None
```

Send verified wheel snapshots only for a fresh installation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L168-L198)

## particula.remote._colab_transfer._valid_diagnostics

*function*

```python
def _valid_diagnostics(path: Path, run: dict, expected: str) -> bool
```

Apply the same private stream limits to existing and new records.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L604-L606)

## particula.remote._colab_transfer._valid_tail

*function*

```python
def _valid_tail(value: object) -> bool
```

Check the minimum raw bytes that could produce a worker tail.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L572-L583)

## particula.remote._colab_transfer._verified_inventory

*function*

```python
def _verified_inventory(run: dict, status: dict, folder: Path) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L734-L741)

## particula.remote._colab_transfer._verify_completion

*function*

```python
def _verify_completion(run: dict, status: dict, attempt: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L380-L403)

## particula.remote._colab_transfer.checked_diagnostics

*function*

```python
def checked_diagnostics(path: Path, run: dict, expected: str) -> dict | None
```

Return only private stream tails bound to the exact worker record.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L586-L601)

## particula.remote._colab_transfer.export

*function*

```python
def export(cli: Colab, run: dict, status: dict, attempt: Path) -> None
```

Validate completion independently and publish only complete results.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L687-L731)

## particula.remote._colab_transfer.launch

*function*

```python
def launch(cli: Colab, run: dict, status: dict, attempt: Path, request_hash: str) -> None
```

Mark an uncertain send durably before invoking command-mode SSH.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L285-L316)

## particula.remote._colab_transfer.resume_journal

*function*

```python
def resume_journal(run: dict, status: dict, attempt: Path) -> None
```

Recover terminal execution independently of publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L423-L488)

## particula.remote._colab_transfer.resume_selective

*function*

```python
def resume_selective(run: dict, status: dict, attempt: Path) -> None
```

Settle cached selective evidence without claiming a local export.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L766-L809)

## particula.remote._colab_transfer.stage

*function*

```python
def stage(cli: Colab, run: dict, status: dict, attempt: Path, files: Path, wheels: Path) -> str
```

Probe first, then send only verified snapshots of declared bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L201-L282)

## particula.remote._colab_transfer.verify_local

*function*

```python
def verify_local(run: dict, status: dict, attempt: Path, *, recover: bool = False, from_store: bool = False) -> dict
```

Verify completion and publication, using metadata for archive reads.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_transfer.py#L508-L558)
