"""Exercise local reporting with fictional Google API responses."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import docs_analytics as ga  # noqa: E402

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/ga4-report.json").read_text()
)
DATES = {"startDate": "2026-10-01", "endDate": "2026-10-28"}


def fake_google(version, method, body):
    """Serve the fictional report, honoring filters, page sizes and offsets."""
    if method == "checkCompatibility":
        return {
            f"{kind}Compatibilities": [
                {
                    f"{kind}Metadata": {"apiName": item["name"]},
                    "compatibility": "COMPATIBLE",
                }
                for item in body[kind + "s"]
            ]
            for kind in ("metric", "dimension")
        }
    if method == "runFunnelReport":
        assert version == "v1alpha"
        steps = body["funnel"]["steps"]
        assert not body["funnel"]["isOpenFunnel"]
        assert "withinDurationFromPriorStep" not in steps[0]
        assert all(
            s["withinDurationFromPriorStep"] == "1800s" for s in steps[1:]
        )
        if len(steps) == 4:
            return FIXTURE["onboarding"]
        idx = (
            0
            if len(steps) == 3
            else (1 if steps[-1]["name"] == "Download" else 2)
        )
        return {
            "funnelTable": {
                "dimensionHeaders": [{"name": "funnelStepName"}],
                "metricHeaders": [{"name": "activeUsers"}],
                "rows": [
                    {
                        "dimensionValues": [{"value": f"{i}. {s['name']}"}],
                        "metricValues": [{"value": str(n)}],
                    }
                    for i, (s, n) in enumerate(
                        zip(steps, FIXTURE["journeys"][idx], strict=True), 1
                    )
                ],
            }
        }
    assert version == "v1beta" and method == "runReport"
    metric = body["metrics"][0]["name"]
    if metric == "sessions":
        return FIXTURE["sessions"]
    filters = body["dimensionFilter"]["andGroup"]["expressions"]
    event = next(
        f["filter"]["stringFilter"]["value"]
        for f in filters
        if f["filter"]["fieldName"] == "eventName"
    )
    dims = body["dimensions"]
    rows = []
    for page, views, native, copies, downloads in FIXTURE["pages"]:
        if dims[0]["name"] == "pageReferrer":
            rows.append(["https://" + ga.HOST + ga.BASE, page, views // 3])
        elif len(dims) == 2:
            rows.extend(
                [[page, "native_share", native], [page, "copy_link", copies]]
            )
        else:
            count = {
                "page_view": views,
                "share": native + copies,
                "example_download": downloads,
            }[event]
            if count:
                rows.append([page, count])
    offset, limit = int(body["offset"]), int(body["limit"])
    return {
        "metricHeaders": [{"name": metric}],
        "dimensionHeaders": dims,
        "rowCount": len(rows),
        "rows": [
            {
                "dimensionValues": [{"value": v} for v in row[:-1]],
                "metricValues": [{"value": str(row[-1])}],
            }
            for row in sorted(rows)[offset : offset + limit]
        ],
    }


def snapshot(query=fake_google, method="customEvent:method"):
    """Collect one example period."""
    reports = ga.collect(
        query, "123", ga.STUDY, DATES, "America/Denver", method
    )
    return {
        "property": "456",
        "stream": "123",
        "study": ga.STUDY,
        "timeZone": "America/Denver",
        "retrieved": "fixture",
        "synthetic": True,
        "periods": [dict(DATES, reports=reports)],
    }


def test_mock_report_and_offline_replay(monkeypatch, tmp_path, capsys):
    """Page totals, ordered user rates and a credential-free replay agree."""
    monkeypatch.setattr(ga, "PAGE_SIZE", 2)
    evidence = snapshot()
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(evidence))
    ga.main(["--replay", str(path)])
    out = capsys.readouterr().out
    for expected in (
        "Sessions | 1,200",
        "Views | 2,700",
        "Downloads | 150",
        "Shares | 60",
        "12.0%",
        "(180 observed users)",
        "First CPU study | 90 | 75.0% | 30",
        "270 | 15 | 4 | 11 | 0 | 84",
    ):
        assert expected in out
    assert out == ga.render(evidence)


def test_incomplete_responses_remain_visible():
    """Failed sections, missing steps, zero denominators and method gaps."""

    def partial(version, method, body):
        if (
            method == "runReport"
            and body["metrics"][0]["name"] == "screenPageViews"
        ):
            raise ga.ReportError("HTTP 403")
        res = fake_google(version, method, body)
        if method == "runFunnelReport":
            tab = dict(res["funnelTable"])
            tab["rows"] = tab["rows"][:1]
            tab["rows"] = [
                dict(
                    tab["rows"][0],
                    metricValues=[{"value": "0"}] * len(tab["metricHeaders"]),
                )
            ]
            return {"funnelTable": tab}
        return res

    report = ga.render(snapshot(partial, method=None))
    assert "Views | —" in report and "HTTP 403" in report
    assert (
        "End-to-end completion: —" in report
        and "Share method dimension unavailable" in report
    )
    assert "Shares | 60" in report
    evidence = snapshot()
    reports = evidence["periods"][0]["reports"]
    method_row = next(
        row
        for row in reports["Share methods"]["rows"]
        if row[:2] == [ga.STUDY, "copy_link"]
    )
    method_row[1] = "(not set)"
    assert "270 | 15 | 4 | 0 | 11 | 84" in ga.render(evidence)
    assert ga.percent(0, 12) == "0.0%"
    assert (
        ga.total({"rows": [], "quality": {"subjectToThresholding": True}})
        is None
    )


def test_reject_inconsistent_page_count(monkeypatch):
    """An unstable result set cannot be used for totals."""
    monkeypatch.setattr(ga, "PAGE_SIZE", 2)

    def changed(version, method, body):
        result = fake_google(version, method, body)
        if method == "runReport" and int(body["offset"]):
            result["rowCount"] += 1
        return result

    assert (
        "changed during pagination"
        in snapshot(changed)["periods"][0]["reports"]["Views"]["error"]
    )


def test_live_entry_point_and_comparison(monkeypatch, tmp_path, capsys):
    """Both complete periods use their own dated requests and stable IDs."""
    calls = []

    def query(version, method, body=None):
        calls.append((version, method, body))
        if method == "metadata":
            return {"dimensions": [{"apiName": "customEvent:method"}]}
        return fake_google(version, method, body)

    monkeypatch.setattr(ga, "GoogleReports", lambda _: query)
    path = tmp_path / "two-periods.json"
    ga.main(
        [
            "--property",
            "456",
            "--stream",
            "123",
            "--timezone",
            "UTC",
            "--activation",
            "2026-01-01",
            "--end",
            "2026-03-01",
            "--snapshot",
            str(path),
        ]
    )
    result = json.loads(path.read_text())
    current, previous = result["periods"]
    assert (current["startDate"], current["endDate"]) == (
        "2026-02-02",
        "2026-03-01",
    )
    assert (previous["startDate"], previous["endDate"]) == (
        "2026-01-05",
        "2026-02-01",
    )
    core_body = current["reports"]["Sessions"]["request"]
    assert core_body["dimensions"] == []
    assert core_body["dimensionFilter"]["andGroup"]["expressions"] == [
        ga.match("streamId", "123"),
        ga.match("hostName", "particula.science"),
        ga.match("pagePath", "/", "BEGINS_WITH"),
    ]
    assert result["study"] == "/studies/tutorials/first_cpu_workflow/"
    reports = current["reports"]
    assert reports["Land on study and download"]["request"]["dimensionFilter"][
        "andGroup"
    ]["expressions"][-1] == ga.match("landingPage", ga.STUDY)
    assert "Most frequent internal page transitions" in capsys.readouterr().out
    assert calls[0][1] == "metadata"


def test_coverage_and_share_method_gap(monkeypatch, capsys):
    """New properties and unregistered dimensions leave useful partial data."""

    def query(version, method, body=None):
        if method == "metadata":
            return {"dimensions": []}
        return fake_google(version, method, body)

    monkeypatch.setattr(ga, "GoogleReports", lambda _: query)
    ga.main(
        [
            "--property",
            "456",
            "--stream",
            "123",
            "--timezone",
            "UTC",
            "--activation",
            "2026-03-01",
            "--end",
            "2026-03-05",
        ]
    )
    report = capsys.readouterr().out
    assert "2026-03-01 through 2026-03-05" in report
    assert "preceding 28-day collection period is unavailable" in report
    assert "Share method dimension unavailable" in report
    assert "Shares | 60" in report
