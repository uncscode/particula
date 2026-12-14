# particula.remote._colab_cli

*module*

Narrow subprocess boundary for google-colab-cli 0.8.1 command mode.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L1-L1)

## particula.remote._colab_cli._BANNER

*attribute* · *module attribute*

```python
_BANNER = re.compile((?:{_UPGRADE}(?:\n\n{_NOTICES})?|{_NOTICES})\[colab\] To silence this check, set "enable_update_check": false in ~/\.config/colab-cli/settings\.json\n\n)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L36-L40)

## particula.remote._colab_cli._NOTICES

*attribute* · *module attribute*

```python
_NOTICES = '(?:\\[colab\\] Notice: [^\\x00-\\x1f\\x7f-\\x9f]{1,500}\\n){1,3}'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L35-L35)

## particula.remote._colab_cli._SESSION

*attribute* · *module attribute*

```python
_SESSION = re.compile('\\[([a-zA-Z0-9_.?-]{1,120})\\] ([a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}) \\| Hardware: ([A-Z0-9]+) \\| Shape: (Standard|High-RAM) \\| Variant: (DEFAULT|GPU|TPU)')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L14-L18)

## particula.remote._colab_cli._UPGRADE

*attribute* · *module attribute*

```python
_UPGRADE = "\\[colab\\] A new version of Colab CLI is available: (?:\\d+!)?\\d+(?:\\.\\d+)*(?:\\.post\\d+)? \\(current: 0\\.8\\.1\\)\\n(?:\\[colab\\] Run 'colab update' to update\\.\\n|(?:\\[colab\\] You can run 'colab update --install' to upgrade in place\\.\\n)?\\[colab\\] Run '(?:uv tool install -U|pip install --upgrade) google-colab-cli' to update\\.\\n)"
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L26-L34)

## particula.remote._colab_cli._USAGE

*attribute* · *module attribute*

```python
_USAGE = re.compile('Current balance: (\\d{1,12}\\.\\d\\d) compute units\\nUsage rate: (\\d{1,12}\\.\\d\\d)/hr\\nActive assignments: (\\d{1,6})')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L19-L22)

## particula.remote._colab_cli.Colab

*class* · *dataclass*

```python
class Colab
```

Check the active OAuth identity and original endpoint before use.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L49-L209)

### particula.remote._colab_cli.Colab.profile

*attribute* · *instance attribute*

```python
profile: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L53-L53)

### particula.remote._colab_cli.Colab.until

*attribute* · *class attribute* · *instance attribute*

```python
until: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L54-L54)

### particula.remote._colab_cli.Colab.__init__

*method*

```python
def __init__(profile: dict, until: float | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L0-L0)

### particula.remote._colab_cli.Colab.assignments

*method*

```python
def assignments() -> list[dict]
```

List without allocating. Do not delay binding on usage telemetry.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L121-L149)

### particula.remote._colab_cli.Colab.call

*method*

```python
def call(*args: str, timeout: float = 30) -> subprocess.CompletedProcess
```

Keep raw streams transient. Never include them in responses.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L56-L86)

### particula.remote._colab_cli.Colab.checked

*method*

```python
def checked(*args: str, timeout: float = 30) -> str
```

Reject unsuccessful commands without echoing provider output.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L88-L101)

### particula.remote._colab_cli.Colab.discover

*method*

```python
def discover() -> tuple[list[dict], dict]
```

Cross-check listing against the separate assignment count.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L151-L161)

### particula.remote._colab_cli.Colab.inspect

*method*

```python
def inspect(binding: dict | None, *, spending: bool = True) -> dict
```

Require exclusive use for account-level rate and balance checks.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L170-L209)

### particula.remote._colab_cli.Colab.owner

*method*

```python
def owner() -> None
```

Fail closed if the CLI cannot establish the approved owner.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L103-L119)

### particula.remote._colab_cli.Colab.stop

*method*

```python
def stop(endpoint: str) -> None
```

Bypass the CLI's name-first lookup with an empty session cache.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L163-L168)

## particula.remote._colab_cli._payload

*function*

```python
def _payload(reply: str) -> str
```

Remove only the exact leading daily or cached update grammar.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_cli.py#L43-L46)
