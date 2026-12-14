# particula.remote._colab_bootstrap

*module*

Send standard-library setup before installing Particula.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L1-L1)

## particula.remote._colab_bootstrap._VALIDATE_EXTRAS

*attribute* · *module attribute*

```python
_VALIDATE_EXTRAS = '\nimport matplotlib, re, warp\nfrom importlib.metadata import version\nfor package, minimum in (("matplotlib", (3, 8)), ("warp-lang", (1, 11))):\n    pin = version(package)\n    if not re.fullmatch(r"[0-9]+\\.[0-9]+(?:\\.[0-9]+)*(?:\\.post[0-9]+)?", pin):\n        raise ValueError("Expected stable optional dependency")\n    if tuple(map(int, pin.split(".")[:2])) < minimum:\n        raise ValueError("Unsupported optional dependency")\n'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L130-L139)

## particula.remote._colab_bootstrap._run

*function*

```python
def _run(command: list[str], deadline: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L69-L76)

## particula.remote._colab_bootstrap._wheels

*function*

```python
def _wheels(request: dict) -> list[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L53-L66)

## particula.remote._colab_bootstrap.install

*function*

```python
def install(base: Path, expected: str, deadline: float) -> None
```

Report only a request-bound setup stage, never subprocess diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L79-L126)

## particula.remote._colab_bootstrap.probe

*function*

```python
def probe(device: str, folder: Path) -> dict
```

Inspect the actual VM before sending any study data.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L15-L50)
