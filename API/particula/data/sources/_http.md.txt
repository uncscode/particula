# particula.data.sources._http

*module*

HTTPS transport with origin-scoped credentials and atomic downloads.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_http.py#L1-L1)

## particula.data.sources._http.DownloadError

*class*

```python
class DownloadError(RuntimeError)
```

Bases: `RuntimeError`

The provider request or file transfer failed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_http.py#L23-L24)

## particula.data.sources._http._Redirect

*class*

```python
class _Redirect(HTTPRedirectHandler)
```

Bases: `HTTPRedirectHandler`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_http.py#L42-L55)

### particula.data.sources._http._Redirect.redirect_request

*method*

```python
def redirect_request(req, fp, code, msg, headers, newurl)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_http.py#L43-L55)

## particula.data.sources._http._check_data_response

*function*

```python
def _check_data_response(content_type: str, first: bytes) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_http.py#L99-L111)

## particula.data.sources._http.download

*function*

```python
def download(url: str, target: Path, *, source: dict, headers=None, size=None, record_etag=False, expected_md5: str | None = None, inspect_file: Callable[[Path, str], dict] | None = None) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_http.py#L114-L170)

## particula.data.sources._http.https_host

*function*

```python
def https_host(url: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_http.py#L27-L39)

## particula.data.sources._http.json_response

*function*

```python
def json_response(url: str, **kwargs) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_http.py#L86-L96)

## particula.data.sources._http.response

*function*

```python
def response(url: str, *, headers=None, payload=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_http.py#L58-L83)
