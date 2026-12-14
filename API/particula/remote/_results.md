# particula.remote._results

*module*

Selective publication and evidence for private foreground targets.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L1-L1)

## particula.remote._results.OPTIONS

*attribute* · *module attribute*

```python
OPTIONS = {'persist': {'only', 'expires_unix'}, 'fetch': {'only', 'overwrite', 'from_store'}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L26-L29)

## particula.remote._results.Receiver

*attribute* · *module attribute*

```python
Receiver = Callable[[str, Path], None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L25-L25)

## particula.remote._results._check

*function*

```python
def _check(attempt: Path, folder: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L155-L165)

## particula.remote._results._copies

*function*

```python
def _copies(attempt: Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L85-L86)

## particula.remote._results._folder

*function*

```python
def _folder(root: Path, run_id: str, attempt: str, *, create: bool) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L345-L350)

## particula.remote._results._from_store

*function*

```python
def _from_store(store: Path, attempt: Path, item: dict, manifest: dict) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L353-L372)

## particula.remote._results._link

*function*

```python
def _link(dest: Path, item: dict, staged: Path) -> None
```

Create the destination without replacing a competing publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L183-L188)

## particula.remote._results._local_copy

*function*

```python
def _local_copy(attempt: Path, item: dict) -> str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L89-L98)

## particula.remote._results._matches

*function*

```python
def _matches(path: Path, item: dict, *, links: int = 1) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L75-L82)

## particula.remote._results._pending

*function*

```python
def _pending(attempt: Path, dest: Path, item: dict, scratch: Path, path: Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L172-L180)

## particula.remote._results._prefix

*function*

```python
def _prefix(dest: Path, item: dict) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L168-L169)

## particula.remote._results._publish

*function*

```python
def _publish(attempt: Path, folder: Path, item: dict, receive: Receiver, overwrite: bool, archive: Path | None = None) -> None
```

An interrupted or corrupt transfer cannot replace existing bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L273-L342)

## particula.remote._results._publish_link

*function*

```python
def _publish_link(marker: Path, dest: Path, item: dict, staged: Path) -> None
```

Keep the journal until the published inode has lost its staging link.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L191-L205)

## particula.remote._results._record

*function*

```python
def _record(attempt: Path, item: dict) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L101-L102)

## particula.remote._results._resume_link

*function*

```python
def _resume_link(pending: Path, dest: Path, item: dict) -> None
```

Check the destination independently once the staged link is gone.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L238-L270)

## particula.remote._results._scratch

*function*

```python
def _scratch(pending: Path, dest: Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L208-L211)

## particula.remote._results._store

*function*

```python
def _store(path: str | Path, attempt: Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L142-L152)

## particula.remote._results.local_source

*function*

```python
def local_source(folder: Path) -> Receiver
```

Copy a declared regular file from a verified directory.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L375-L381)

## particula.remote._results.locations

*function*

```python
def locations(attempt: Path, manifest: dict, source: str) -> list[dict]
```

Rehash downloads without probing stored paths or providers.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L105-L139)

## particula.remote._results.metadata

*function*

```python
def metadata(run: dict, attempt: Path) -> dict
```

Verify a remote inventory before using any filenames or lengths.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L32-L72)

## particula.remote._results.publication_size

*function*

```python
def publication_size(attempt: Path, dest: Path, item: dict) -> int | None
```

Find a local length for a digest-only receipt, even before linking.

The size selects the journal for _publish. Only _resume_link may
act on it after checking the staging identities, links and content.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L214-L235)

## particula.remote._results.transfer

*function*

```python
def transfer(attempt: Path, manifest: dict, source: str, receive: Receiver, args: dict) -> dict
```

Keep prior successes visible even when a later file fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_results.py#L384-L442)
