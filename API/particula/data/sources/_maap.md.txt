# particula.data.sources._maap

*module*

Exchange an ESA MAAP offline token for a short-lived download token.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_maap.py#L1-L1)

## particula.data.sources._maap.access_token

*function*

```python
def access_token(offline_token: str) -> str
```

Send the offline token only to ESA IAM, without following redirects.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_maap.py#L10-L47)
