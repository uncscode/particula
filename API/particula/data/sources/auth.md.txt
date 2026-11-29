# particula.data.sources.auth

*module*

Store archive tokens in the OS credential store or read job secrets.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L1-L1)

## particula.data.sources.auth.PROVIDERS

*attribute* · *module attribute*

```python
PROVIDERS = ('arm', 'earthdata', 'copernicus')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L11-L11)

## particula.data.sources.auth._SERVICE

*attribute* · *module attribute*

```python
_SERVICE = 'particula.data.sources'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L12-L12)

## particula.data.sources.auth.CredentialError

*class*

```python
class CredentialError(RuntimeError)
```

Bases: `RuntimeError`

A provider credential is missing, invalid or inaccessible.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L15-L16)

## particula.data.sources.auth._Credential

*class* · *dataclass*

```python
class _Credential
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L19-L22)

### particula.data.sources.auth._Credential.token

*attribute* · *class attribute* · *instance attribute*

```python
token: str = field(repr=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L21-L21)

### particula.data.sources.auth._Credential.username

*attribute* · *class attribute* · *instance attribute*

```python
username: str = field(default='', repr=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L22-L22)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L91-L104)

## particula.data.sources.auth._env_name

*function*

```python
def _env_name(provider: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L25-L28)

## particula.data.sources.auth._from_env

*function*

```python
def _from_env(provider: str) -> _Credential | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L79-L88)

## particula.data.sources.auth._stored

*function*

```python
def _stored(provider: str) -> str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L68-L76)

## particula.data.sources.auth._validated

*function*

```python
def _validated(provider: str, token: str, username: str) -> _Credential
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L31-L45)

## particula.data.sources.auth._vault

*function*

```python
def _vault()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L48-L65)

## particula.data.sources.auth.credential_status

*function*

```python
def credential_status(provider: str) -> str
```

Return the credential source without contacting the provider.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L107-L111)

## particula.data.sources.auth.login

*function*

```python
def login(provider: str, *, token: str | None = None, username: str | None = None) -> None
```

Save or replace one provider's token, prompting for omitted fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L114-L143)

## particula.data.sources.auth.logout

*function*

```python
def logout(provider: str) -> None
```

Remove this provider's saved credential from the current OS account.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L146-L155)
