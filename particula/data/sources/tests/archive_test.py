"""Offline regression checks for credential reuse and archive downloads."""

import io
import json
from dataclasses import replace
from email.message import Message
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

import pytest
from particula import citations
from particula.data import sources
from particula.data.sources import _http, auth
from particula.data.sources.__main__ import main
from particula.data.sources.earthdata_catalog import aerosol_products


@pytest.fixture
def vault(monkeypatch):
    """Use an isolated vault that survives multiple API calls."""
    records = {}
    backend = Mock()
    backend.get_password.side_effect = lambda s, p: records.get((s, p))
    backend.set_password.side_effect = lambda s, p, v: records.update(
        {(s, p): v}
    )
    backend.delete_password.side_effect = lambda s, p: records.pop((s, p))
    for name in auth.PROVIDERS:
        monkeypatch.delenv(auth._env_name(name), raising=False)
    monkeypatch.delenv("PARTICULA_ARM_USERNAME", raising=False)
    monkeypatch.setattr(auth, "_vault", lambda: backend)
    return backend


@pytest.fixture
def exchange(monkeypatch):
    """Queue provider responses while inspecting actual urllib requests."""
    opener = Mock()
    monkeypatch.setattr(_http, "build_opener", lambda *_: opener)
    return opener.open


def reply(data, **headers):
    """Build an in-memory HTTP response."""
    stream = io.BytesIO(
        data if isinstance(data, bytes) else json.dumps(data).encode()
    )
    stream.headers = Message()
    for k, v in headers.items():
        stream.headers[k] = v
    return stream


def test_login_download_rotate_logout(
    vault, exchange, monkeypatch, tmp_path, capsys
):
    """Replacing the saved token affects the next CLI download."""
    credentials = iter(["test-old", "test-new"])
    monkeypatch.setattr(auth.getpass, "getpass", lambda _: next(credentials))
    monkeypatch.setattr("builtins.input", lambda _: "test-user")
    main(["login", "arm"])
    main(["login", "arm"])
    main(["status", "arm"])
    assert "system credential store" in capsys.readouterr().out
    exchange.side_effect = [
        reply({"status": "success", "files": ["a.nc"]}),
        reply(b"CDF-file"),
    ]
    assert sources.list_arm_files(
        "sgpmetE13.b1", "2019-01-01", "2019-01-02"
    ) == ["a.nc"]
    target = tmp_path / "a.nc"
    main(["arm-download", "a.nc", str(target)])
    assert target.read_bytes() == b"CDF-file"
    for call in exchange.call_args_list:
        query = parse_qs(urlsplit(call.args[0].full_url).query)
        assert query["user"] == ["test-user:test-new"]
    main(["logout", "arm"])
    with pytest.raises(sources.CredentialError, match="login arm"):
        sources.download_arm("a.nc", target)
    output = capsys.readouterr()
    assert "test-new" not in output.out + output.err


def test_env_works_without_keyring(monkeypatch, tmp_path, exchange):
    """Batch credentials bypass persistent storage."""
    monkeypatch.setenv("PARTICULA_EARTHDATA_TOKEN", "test-override")
    monkeypatch.setattr(auth, "_vault", Mock(side_effect=AssertionError))
    exchange.return_value = reply(b"hdf")
    url = "https://data.lpdaac.earthdatacloud.nasa.gov/product.hdf"
    assert sources.credential_status("earthdata") == "environment"
    target = sources.download_earthdata(url, tmp_path / "data.hdf")
    req = exchange.call_args.args[0]
    assert req.get_header("Authorization") == "Bearer test-override"
    assert "Authorization" not in req.headers
    assert target.read_bytes() == b"hdf"


def test_incomplete_arm_environment(vault, monkeypatch):
    """ARM environment credentials must be a complete pair."""
    sources.login("arm", username="stored", token="stored-token")  # noqa: S106
    monkeypatch.setenv("PARTICULA_ARM_TOKEN", "test-token")
    monkeypatch.delenv("PARTICULA_ARM_USERNAME", raising=False)
    with pytest.raises(sources.CredentialError, match="together"):
        sources.list_arm_files("stream", "start", "end")
    monkeypatch.delenv("PARTICULA_ARM_TOKEN")
    monkeypatch.setenv("PARTICULA_ARM_USERNAME", "batch-user")
    with pytest.raises(sources.CredentialError, match="together"):
        sources.credential_status("arm")


def test_ads_submit_then_resume(vault, exchange, tmp_path):
    """Resume a queued job and keep the PAT off the asset request."""
    sources.login("copernicus", token="test-pat")  # noqa: S106
    inputs = {"variable": ["total_aerosol_optical_depth_550nm"]}
    exchange.side_effect = [
        reply({"jobID": "job-1"}),
        reply({"status": "running"}),
        reply(
            {
                "status": "successful",
                "processID": "cams-global-reanalysis-eac4",
                "metadata": {
                    "request": {
                        "ids": {**inputs, "time": ["18:00"], "private": "omit"}
                    }
                },
            }
        ),
        reply(
            {
                "asset": {
                    "value": {
                        "href": "https://assets.example/file",
                        "file:size": 4,
                    }
                }
            }
        ),
        reply(b"GRIB"),
    ]
    job = sources.submit_copernicus("cams-global-reanalysis-eac4", inputs)
    target = tmp_path / "data.grib"
    with pytest.raises(TimeoutError, match=job):
        sources.download_copernicus(job, target, wait_seconds=0)
    assert not target.exists()
    assert sources.download_copernicus(job, target) == target
    reqs = [c.args[0] for c in exchange.call_args_list]
    assert json.loads(reqs[0].data) == {"inputs": inputs}
    assert [r.get_method() for r in reqs] == [
        "POST",
        "GET",
        "GET",
        "GET",
        "GET",
    ]
    assert all(r.get_header("Private-token") == "test-pat" for r in reqs[:-1])
    assert not reqs[-1].has_header("Private-token")
    assert target.read_bytes() == b"GRIB"
    record = sources.verify_download(target)
    assert record["product"] == "cams-global-reanalysis-eac4"
    assert record["selection"] == dict(inputs, time=["18:00"])
    assert "test-pat" not in json.dumps(record)


@pytest.mark.parametrize("status", ["failed", "dismissed", "rejected"])
def test_failed_ads_job(monkeypatch, exchange, tmp_path, status):
    """Terminal job failures raise without writing a file."""
    monkeypatch.setenv("PARTICULA_COPERNICUS_TOKEN", "test")
    exchange.return_value = reply({"status": status})
    with pytest.raises(sources.DownloadError, match="job-1"):
        sources.download_copernicus("job-1", tmp_path / "out")


@pytest.mark.parametrize(
    "data,headers",
    [
        (b"<!doctype HTML>login", {}),
        (b"short", {"Content-Length": "10"}),
        (b"This data file is not available", {}),
    ],
)
def test_failed_transfer_preserves_previous_file(
    data, headers, exchange, tmp_path
):
    """Reject login pages and incomplete bodies before replacing data."""
    target = tmp_path / "original"
    target.write_bytes(b"previous")
    exchange.return_value = reply(data, **headers)
    with pytest.raises(sources.DownloadError):
        _http.download("https://example.org/file", target, source={})
    assert target.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]


def test_arm_error_hides_credentials(vault, exchange, tmp_path, capsys):
    """Keep credential-bearing URLs out of CLI diagnostics."""
    sources.login("arm", username="researcher", token="test-secret")  # noqa: S106
    exchange.side_effect = HTTPError(
        "https://example/?user=test-secret", 403, "", {}, None
    )
    with pytest.raises(SystemExit):
        main(["arm-download", "a.nc", str(tmp_path / "a.nc")])
    error = capsys.readouterr().err
    assert "HTTP 403" in error and "test-secret" not in error


def test_redirects_confine_authorization():
    """Retain credentials only on same-origin HTTPS redirects."""
    url = "https://data.example/a"
    req = Request(url)  # noqa: S310
    req.add_unredirected_header("Authorization", "Bearer test")
    handler = _http._Redirect()

    def redirect(url):
        return handler.redirect_request(req, None, 302, "", {}, url)

    assert redirect(url + "2").get_header("Authorization") == "Bearer test"
    assert not redirect("https://objects.example/file").has_header(
        "Authorization"
    )
    req = Request(url, method="HEAD")  # noqa: S310
    assert redirect("https://objects.example/file").get_method() == "HEAD"
    with pytest.raises(sources.DownloadError):
        redirect("http://data.example/insecure")


def test_earthdata_host_before_lookup(monkeypatch, tmp_path):
    """Reject non-NASA URLs before reading credentials."""
    monkeypatch.setattr(auth, "_vault", Mock(side_effect=AssertionError))
    for url in [
        "https://nasa.gov.example/data",
        "https://data.nasa.gov@evil.example/file",
    ]:
        with pytest.raises((ValueError, sources.DownloadError)):
            sources.download_earthdata(url, tmp_path / "file")


def test_cmr_pages_and_receipt(monkeypatch, exchange, tmp_path):
    """Select science links across pages and verify downloaded bytes offline."""
    monkeypatch.setenv("PARTICULA_EARTHDATA_TOKEN", "private-value")
    entry = {
        "id": "G1-LPCLOUD",
        "collection_concept_id": "C1-LPCLOUD",
        "title": "science",
        "time_start": "2025-01-01",
        "time_end": "2025-01-02",
        "links": [
            {
                "href": "https://data.nasa.gov/file.hdf?signature=private",
                "rel": "https://esipfed.org/ns/fedsearch/1.1/data#",
            },
            {"href": "https://data.nasa.gov/image.jpg", "rel": "browse#"},
            {
                "href": "https://data.nasa.gov/parent",
                "rel": "x/data#",
                "inherited": True,
            },
            {"href": "s3://bucket/file", "rel": "x/data#"},
            {
                "href": "https://doi.org/10.example/test",
                "rel": "documentation#",
            },
        ],
    }
    page = {"feed": {"entry": [entry]}}
    exchange.side_effect = [
        reply(page, **{"CMR-Search-After": "cursor-1"}),
        reply({"feed": {"entry": [dict(entry, id="G2-LPCLOUD")]}}),
        reply(b"file bytes"),
    ]
    args = dict(
        start="2025-01-01",
        end="2025-01-02",
        bounding_box=(-109, 31, -103, 37),
        short_name="MCD19A2",
        version="061",
        page_size=1,
    )
    first, second = sources.search_earthdata(**args)
    assert first.granule_id != second.granule_id
    req1, req2 = [c.args[0] for c in exchange.call_args_list]
    assert parse_qs(urlsplit(req1.full_url).query)["version"] == ["061"]
    assert req2.get_header("Cmr-search-after") == "cursor-1"
    assert not req1.has_header("Authorization")
    path = sources.download_earthdata(first, tmp_path / "science.hdf")
    record = sources.verify_download(path)
    assert record["size_bytes"] == 10 and record["source_id"] == "G1-LPCLOUD"
    assert record["selection"]["query"]["bounding_box"] == "-109,31,-103,37"
    assert record["citation"] == "https://doi.org/10.example/test"
    assert "private" not in json.dumps(record)
    path.write_bytes(b"corruption")
    with pytest.raises(ValueError, match="No receipt"):
        sources.verify_download(path)


@pytest.mark.parametrize(
    "name, collection, granule, filename",
    [
        (
            "MOD04_L2",
            "C1443533440-LAADS",
            "G1462755586-LAADS",
            "MOD04_L2.A2000055.0005.061.2017205182825.hdf",
        ),
        (
            "MYD04_L2",
            "C1443533683-LAADS",
            "G1465827299-LAADS",
            "MYD04_L2.A2002185.0045.061.2018003214507.hdf",
        ),
    ],
)
def test_cmr_citations(
    name, collection, granule, filename, monkeypatch, exchange, tmp_path
):
    """Credit only the selected Terra or Aqua edition on all CMR paths."""
    monkeypatch.setenv("PARTICULA_EARTHDATA_TOKEN", "private-token")
    entry = {
        "id": granule,
        "collection_concept_id": collection,
        "title": name,
        "links": [
            {
                "href": "https://data.laadsdaac.earthdatacloud.nasa.gov/"
                f"prod-lads/{name}/{filename}?signature=private",
                "rel": "x/data#",
            }
        ],
    }
    page = {"feed": {"entry": [entry]}}
    exchange.side_effect = [
        reply(page),
        reply(page),
        reply(b"science"),
        reply(b"science"),
        reply(page),
        reply(b"science"),
        reply(b"other platform"),
        reply(b"other edition"),
    ]
    with citations.collect() as listing:
        assert any(p.collection_id == collection for p in aerosol_products())
        (asset,) = sources.search_earthdata(
            short_name=name, version="6.1", start="2000", end="2020"
        )
        (by_id,) = sources.search_earthdata(
            collection_id=collection, start="2000", end="2020"
        )
    assert not listing.cite().data()["works"]

    for selected in (asset, by_id, granule):
        with citations.collect() as run:
            path = sources.download_earthdata(selected, tmp_path / "private")
        report = run.cite().data()
        assert "private" not in json.dumps(report)
        datasets = [
            item["work"]
            for item in report["works"].values()
            if item["work"]["type"] == "dataset"
        ]
        assert [(d["DOI"], d["version"]) for d in datasets] == [
            (f"10.5067/MODIS/{name}.061", "6.1")
        ]
        assert path.read_bytes() == b"science"
        with citations.collect() as verification:
            receipt = sources.verify_download(path)
        assert not verification.cite().data()["works"]
        assert receipt["product"] == collection
        assert receipt["source_id"] == granule
        assert receipt["selection"]["query"] == (
            selected.query
            if isinstance(selected, sources.EarthdataFile)
            else {"concept_id": granule}
        )

    other = "MYD04_L2" if name == "MOD04_L2" else "MOD04_L2"
    with citations.collect() as mismatched:
        for url in (
            asset.url.replace(name, other),
            asset.url.replace(".061.", ".006."),
        ):
            sources.download_earthdata(
                replace(asset, url=url), tmp_path / "other"
            )
    assert not mismatched.cite().data()["works"]


def test_atom_synthesis_citation(monkeypatch, exchange, tmp_path):
    """Distinguish an ORNL synthesis from an instrument and a checksum."""
    monkeypatch.setenv("PARTICULA_EARTHDATA_TOKEN", "test")
    root = "https://data.ornldaac.earthdata.nasa.gov"
    synthesis = sources.EarthdataFile(
        f"{root}/protected/atom/ATom_Aerosol_Properties_V2/data/"
        "ATom_aerosol_profiles.nc",
        "G1-ORNL_CLOUD",
        "C2698465642-ORNL_CLOUD",
        "ATom",
        None,
        None,
        "2.2",
        "",
        {},
    )
    amp = (
        f"{root}/protected/atom/ATom_AMP_Instrument_Data/data/"
        "NAerosol_DC8_20160729_R3.ict"
    )
    exchange.side_effect = [
        reply(b"profiles"),
        reply(b"counts"),
        reply(b"companion"),
        reply(b"hash"),
    ]
    with citations.collect() as selected:
        sources.download_earthdata(synthesis, tmp_path / "profiles")
    report = selected.cite()
    datasets = [
        item["work"]
        for item in report.data()["works"].values()
        if item["work"]["type"] == "dataset"
    ]
    assert [(w["DOI"], w["version"]) for w in datasets] == [
        ("10.3334/ORNLDAAC/2111", "2.2")
    ]
    with citations.collect() as rejected:
        sources.download_earthdata(
            replace(synthesis, url=amp), tmp_path / "amp"
        )
        companion = f"{root}/public/atom/ATom_AMP_Instrument_Data/comp/AMP.pdf"
        sources.download_earthdata(
            replace(synthesis, url=companion), tmp_path / "companion"
        )
        sources.download_earthdata(
            replace(synthesis, url=synthesis.url + ".sha256"), tmp_path / "hash"
        )
    assert not rejected.cite().data()["works"]


def test_cmr_unconfirmed_selection(monkeypatch, exchange, tmp_path):
    """Reject ambiguous attribution and never credit a failed transfer."""
    monkeypatch.setenv("PARTICULA_EARTHDATA_TOKEN", "test")
    asset = sources.EarthdataFile(
        "https://data.nasa.gov/MCD19A2.061/file.hdf",
        "G1-LPCLOUD",
        "C2324689816-LPCLOUD",
        "test",
        None,
        None,
        "061",
        "",
        {},
    )
    unconfirmed = (
        asset.url,
        replace(asset, version="61"),
        replace(asset, collection_id="C1-LPCLOUD"),
        replace(asset, query={"short_name": "MCD43A1"}),
        replace(asset, query={"collection_concept_id": "C1-LPCLOUD"}),
        replace(asset, url=asset.url.replace(".061", ".006"), version=None),
        replace(asset, url=asset.url.replace("MCD19A2", "MCD43A1")),
    )
    exchange.side_effect = [
        *(reply(b"science") for _ in unconfirmed),
        reply(b"incomplete", **{"Content-Length": "100"}),
    ]
    with citations.collect() as run:
        for item in unconfirmed:
            sources.download_earthdata(item, tmp_path / "file")
        with pytest.raises(sources.DownloadError, match="Incomplete"):
            sources.download_earthdata(asset, tmp_path / "file")
    assert not run.cite().data()["works"]


def test_cmr_empty_and_missing_version(exchange):
    """Empty catalogs yield nothing and short names require a pinned version."""
    exchange.return_value = reply({"feed": {"entry": []}})
    assert (
        list(
            sources.search_earthdata(
                collection_id="C1", start="2025", end="2026"
            )
        )
        == []
    )
    with pytest.raises(ValueError, match="version"):
        list(
            sources.search_earthdata(
                short_name="MCD19A2", start="2025", end="2026"
            )
        )


def test_replaced_file_and_receipt_failure(exchange, tmp_path, monkeypatch):
    """Retries preserve a verifiable target when receipt creation fails."""
    target = tmp_path / "science"
    url = "https://example.org/file"
    exchange.side_effect = [reply(b"one"), reply(b"two"), reply(b"three")]
    _http.download(url, target, source={"source_id": "first"})
    _http.download(url, target, source={"source_id": "second"})
    assert sources.verify_download(target)["source_id"] == "second"
    monkeypatch.setattr(_http, "_record", Mock(side_effect=OSError))
    with pytest.raises(OSError):
        _http.download(url, target, source={"source_id": "third"})
    assert target.read_bytes() == b"two"
    assert sources.verify_download(target)["source_id"] == "second"


def test_ambiguous_granule_requires_asset_selection(exchange, tmp_path):
    """A granule can have multiple science files, each a separate asset."""
    entry = {
        "id": "G1-LPCLOUD",
        "collection_concept_id": "C1-LPCLOUD",
        "title": "paired science files",
        "links": [
            {"href": f"https://data.nasa.gov/{name}", "rel": "x/data#"}
            for name in ("first.nc", "second.nc")
        ],
    }
    exchange.return_value = reply({"feed": {"entry": [entry]}})
    with pytest.raises(ValueError, match="Select a science asset"):
        sources.download_earthdata("G1-LPCLOUD", tmp_path / "file")
    assert exchange.call_count == 1


@pytest.fixture
def maap(monkeypatch):
    """Intercept the ESA identity service separately from archive requests."""
    from particula.data.sources import _maap

    factory = Mock()
    monkeypatch.setattr(_maap, "HTTPSConnection", factory)
    return factory


def maap_response(data, status=200):
    """Simulate a token response without contacting ESA."""
    stream = reply(data)
    stream.status = status
    return stream


def test_maap_offline_login(vault, maap, monkeypatch, capsys):
    """Validate before saving and exchange again only for protected access."""
    client = maap.return_value
    client.getresponse.side_effect = [
        maap_response({"access_token": "first-access"}),
        maap_response({"access_token": "second-access"}),
    ]
    hidden = Mock(return_value="private+test/offline=")
    monkeypatch.setattr(auth.getpass, "getpass", hidden)
    main(["login", "earthcare", "--offline"])
    assert "offline" in hidden.call_args.args[0]
    assert json.loads(vault.set_password.call_args.args[2]) == {
        "offline_token": "private+test/offline="
    }
    assert sources.credential_status("earthcare") == "system credential store"
    monkeypatch.setenv("PARTICULA_EARTHCARE_TOKEN", "batch-access")
    assert auth._credential("earthcare").token == "batch-access"  # noqa: S105
    assert client.request.call_count == 1
    monkeypatch.delenv("PARTICULA_EARTHCARE_TOKEN")
    assert auth._credential("earthcare").token == "second-access"  # noqa: S105
    assert client.request.call_count == client.close.call_count == 2
    maap.assert_called_with("iam.maap.eo.esa.int", timeout=60)
    method, path, body, headers = client.request.call_args.args
    assert method == "POST"
    assert path == "/realms/esa-maap/protocol/openid-connect/token"
    assert headers["Content-Type"] == "application/x-www-form-urlencoded"
    assert parse_qs(body)["refresh_token"] == ["private+test/offline="]
    assert parse_qs(body)["grant_type"] == ["refresh_token"]
    main(["logout", "earthcare"])
    assert sources.credential_status("earthcare") == "missing"
    output = capsys.readouterr()
    for value in ("private+test", "first-access", "second-access"):
        assert value not in output.out + output.err


@pytest.mark.parametrize(
    ("status", "data"),
    [
        (302, {"error": "private-value"}),
        (401, {"error": "private-value"}),
        (200, b"broken private-value"),
        (200, {}),
        (200, {"access_token": "private-value"}),
        (200, {"access_token": "invalid\nheader"}),
    ],
)
def test_bad_maap_exchange_preserves_login(vault, maap, status, data):
    """No redirects, leaked response text or replacement of working tokens."""
    sources.login("earthcare", token="working")  # noqa: S106
    client = maap.return_value
    client.getresponse.return_value = maap_response(data, status)
    with pytest.raises((sources.DownloadError, sources.CredentialError)) as err:
        sources.login("earthcare", token="private-value", offline=True)  # noqa: S106
    assert "private-value" not in str(err.value)
    assert auth._credential("earthcare").token == "working"  # noqa: S105
    client.request.assert_called_once()
    client.close.assert_called_once()


def test_maap_offline_login_scope(vault, maap):
    """Reject other providers and never save after a connection failure."""
    with pytest.raises(sources.CredentialError, match="Only EarthCARE"):
        sources.login("earthdata", offline=True)
    maap.assert_not_called()
    maap.return_value.request.side_effect = TimeoutError("private-value")
    with pytest.raises(sources.DownloadError, match="reach ESA") as err:
        sources.login("earthcare", token="private-value", offline=True)  # noqa: S106
    assert "private-value" not in str(err.value)
    maap.return_value.close.assert_called_once()
    vault.set_password.assert_not_called()


@pytest.mark.parametrize("stored", [None, "{}", "not-json"])
def test_maap_login_hint(vault, stored):
    """Direct users with the 90-day token to the exchange path."""
    if stored:
        vault.set_password(auth._SERVICE, "earthcare", stored)
    with pytest.raises(
        sources.CredentialError, match="login earthcare --offline"
    ):
        auth._credential("earthcare")
