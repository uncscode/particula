# particula.data.sources.auth

*module*

Store archive tokens in the OS credential store or read job secrets.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L1-L1)

## particula.data.sources.auth.PROVIDERS

*attribute* · *module attribute*

```python
PROVIDERS = ('arm', 'earthdata', 'copernicus', 'earthcare')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L13-L13)

## particula.data.sources.auth._SERVICE

*attribute* · *module attribute*

```python
_SERVICE = 'particula.data.sources'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L14-L14)

## particula.data.sources.auth.CredentialError

*class*

```python
class CredentialError(RuntimeError)
```

Bases: `RuntimeError`

A provider credential is missing, invalid or inaccessible.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L17-L18)

## particula.data.sources.auth._Credential

*class* · *dataclass*

```python
class _Credential
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L21-L24)

### particula.data.sources.auth._Credential.token

*attribute* · *class attribute* · *instance attribute*

```python
token: str = field(repr=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L23-L23)

### particula.data.sources.auth._Credential.username

*attribute* · *class attribute* · *instance attribute*

```python
username: str = field(default='', repr=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L24-L24)

### particula.data.sources.auth._Credential.__init__

*method*

```python
def __init__(token: str, username: str = '') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L0-L0)

## particula.data.sources.auth._credential

*function*

```python
def _credential(provider: str) -> _Credential
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L93-L110)

## particula.data.sources.auth._env_name

*function*

```python
def _env_name(provider: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L27-L30)

## particula.data.sources.auth._from_env

*function*

```python
def _from_env(provider: str) -> _Credential | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L81-L90)

## particula.data.sources.auth._stored

*function*

```python
def _stored(provider: str) -> str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L70-L78)

## particula.data.sources.auth._validated

*function*

```python
def _validated(provider: str, token: str, username: str) -> _Credential
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L33-L47)

## particula.data.sources.auth._vault

*function*

```python
def _vault()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L50-L67)

## particula.data.sources.auth.credential_status

*function*

```python
def credential_status(provider: str) -> str
```

Return the credential source without contacting the provider.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L113-L117)

## particula.data.sources.auth.login

*function*

```python
def login(provider: str, *, token: str | None = None, username: str | None = None, offline: bool = False) -> None
```

Save a provider token in the OS credential store.

Set ``offline=True`` for an EarthCARE MAAP offline token. Particula
checks it with ESA before replacing the saved credential and exchanges
it for a fresh access token at download time. Other logins store access
tokens directly.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L120-L171)

## particula.data.sources.auth.logout

*function*

```python
def logout(provider: str) -> None
```

Remove this provider's saved credential from the current OS account.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L174-L183)
