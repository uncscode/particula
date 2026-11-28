"""Query Particula GA4 aggregates or replay a saved report offline."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = "/particula/"
HOST = "uncscode.github.io"
STUDY = BASE + "studies/tutorials/first_cpu_workflow/"
INSTALL = BASE + "guide/getting-started/installation/"
GUIDE = BASE + "guide/getting-started/first-simulation/"
PAGE_SIZE = 10_000


def match(field, value, kind="EXACT"):
    """Return a case-sensitive core report filter."""
    return {
        "filter": {
            "fieldName": field,
            "stringFilter": {
                "matchType": kind,
                "value": value,
                "caseSensitive": True,
            },
        }
    }


def scope(stream, event=None):
    """Limit reports to the production documentation and requested event."""
    filters = [
        match("streamId", stream),
        match("hostName", HOST),
        match("pagePath", BASE, "BEGINS_WITH"),
    ]
    if event:
        filters.append(match("eventName", event))
    return {"andGroup": {"expressions": filters}}


def step(label, event, *paths):
    """Match an event occurring on one of the supplied page paths."""
    page = {
        "fieldName": "pagePath",
        "inListFilter": {
            "values": list(paths),
            "caseSensitive": True,
        },
    }
    return {
        "name": label,
        "filterExpression": {
            "andGroup": {
                "expressions": [
                    {"funnelEventFilter": {"eventName": event}},
                    {"funnelFieldFilter": page},
                ]
            }
        },
    }


def funnel_requests(study, stream, dates):
    """Construct closed, indirect funnels with bounded step intervals."""
    study_page = step("Study", "page_view", study)
    download = step("Download", "example_download", study)
    onboarding = [
        step("Installation", "page_view", INSTALL),
        step("First simulation", "page_view", GUIDE),
        step("First CPU study", "page_view", STUDY),
        step("Download", "example_download", STUDY),
    ]
    journeys = {
        "First simulation": onboarding,
        "Discover a study": [
            step(
                "Catalog or topic explorer",
                "page_view",
                BASE + "studies/",
                BASE + "guide/topics/",
            ),
            study_page,
            download,
        ],
        "Study to download": [study_page, download],
        "Land on study and download": [study_page, download],
        "Study to share": [study_page, step("Share", "share", study)],
    }
    for name, steps in journeys.items():
        timed = [
            steps[0],
            *[
                dict(
                    item,
                    withinDurationFromPriorStep="1800s",
                    isDirectlyFollowedBy=False,
                )
                for item in steps[1:]
            ],
        ]
        filters = scope(stream)
        if name == "Land on study and download":
            filters["andGroup"]["expressions"].append(
                match("landingPage", study)
            )
        yield (
            name,
            {
                "dateRanges": [dates],
                "dimensionFilter": filters,
                "funnel": {"isOpenFunnel": False, "steps": timed},
            },
        )


class ReportError(Exception):
    """A report could not be retrieved or verified."""


class GoogleReports:
    """Use read-only Application Default Credentials for GA4 REST queries."""

    def __init__(self, property_id):
        """Create a session using credentials from the local environment."""
        try:
            import google.auth
            from google.auth.exceptions import DefaultCredentialsError
            from google.auth.transport.requests import AuthorizedSession
        except ImportError as exc:
            raise ReportError(
                "Install google-auth[requests] in the reporting environment."
            ) from exc
        try:
            credentials, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/analytics.readonly"],
            )
        except DefaultCredentialsError as exc:
            raise ReportError(
                "Authorize local Application Default Credentials "
                "with Analytics read-only access first."
            ) from exc
        self.session = AuthorizedSession(credentials)
        self.property_id = property_id

    def __call__(self, version, method, body=None):
        """Issue one authenticated Analytics Data API request."""
        url = f"https://analyticsdata.googleapis.com/{version}/properties/{self.property_id}"
        if method == "metadata":
            response = self.session.get(url + "/metadata", timeout=45)
        else:
            response = self.session.post(
                url + ":" + method, json=body, timeout=60
            )
        if not response.ok:
            raise ReportError(
                f"{method} returned HTTP {response.status_code}: "
                + response.json()
                .get("error", {})
                .get("message", "Request failed")
            )
        return response.json()


def quality(metadata):
    """Keep response flags that limit interpretation."""
    return {
        key: metadata[key]
        for key in (
            "subjectToThresholding",
            "dataLossFromOtherRow",
            "samplingMetadatas",
            "emptyReason",
        )
        if metadata.get(key)
    }


def check_fields(query, body, dimensions, metric):
    """Check the requested columns in the property schema."""
    compatibility = {
        k: body[k] for k in ("dimensions", "metrics", "dimensionFilter")
    }
    checks = query("v1beta", "checkCompatibility", compatibility)
    for field, names in (("dimension", dimensions), ("metric", [metric])):
        allowed = {
            item[field + "Metadata"]["apiName"]
            for item in checks.get(field + "Compatibilities", [])
            if item.get("compatibility") == "COMPATIBLE"
        }
        if set(names) - allowed:
            raise ReportError(
                "Unavailable or incompatible fields: "
                + ", ".join(sorted(set(names) - allowed))
            )


def core(query, body, time_zone):
    """Fetch all pages and verify dimensions before interpreting the rows."""
    dimensions = [item["name"] for item in body["dimensions"]]
    metric = body["metrics"][0]["name"]
    check_fields(query, body, dimensions, metric)
    rows = []
    flags = {}
    expected = None
    while True:
        result = query(
            "v1beta",
            "runReport",
            dict(body, offset=str(len(rows)), limit=str(PAGE_SIZE)),
        )
        metadata = result.get("metadata", {})
        if metadata.get("timeZone", time_zone) != time_zone:
            raise ReportError(
                "The requested time zone differs from the property's time zone."
            )
        flags.update(quality(metadata))
        if [h["name"] for h in result["metricHeaders"]] != [metric] or [
            h["name"] for h in result.get("dimensionHeaders", [])
        ] != dimensions:
            raise ReportError("Unexpected report column headers.")
        total = int(result.get("rowCount", 0))
        if expected is not None and total != expected:
            raise ReportError(
                "The result changed during pagination; rerun the report."
            )
        expected = total
        batch = result.get("rows", [])
        for row in batch:
            values = [
                v.get("value", "") for v in row.get("dimensionValues", [])
            ]
            if len(values) != len(dimensions):
                raise ReportError("A report row has missing dimensions.")
            rows.append([*values, int(row["metricValues"][0]["value"])])
        if len(rows) == total:
            break
        if not batch or len(rows) > total:
            raise ReportError("Incomplete pagination.")
    if len({tuple(row[:-1]) for row in rows}) != len(rows):
        raise ReportError("Duplicate row during pagination.")
    return {"rows": rows, "quality": flags}


def funnel(query, body):
    """Extract active users in the original request step order."""
    table = query("v1alpha", "runFunnelReport", body)["funnelTable"]
    dim = [h["name"] for h in table["dimensionHeaders"]].index("funnelStepName")
    metric = [h["name"] for h in table["metricHeaders"]].index("activeUsers")
    counts = {
        r["dimensionValues"][dim]["value"]: int(
            r["metricValues"][metric]["value"]
        )
        for r in table.get("rows", [])
    }
    rows = []
    for index, item in enumerate(body["funnel"]["steps"], 1):
        name = item["name"]
        rows.append([name, counts.get(f"{index}. {name}")])
    return {"rows": rows, "quality": quality(table.get("metadata", {}))}


def collect(query, stream, study, dates, time_zone, share_dimension):
    """Store each query beside its aggregates or failure reason."""
    results = {}
    specs = [
        ("Sessions", [], "sessions", None),
        ("Views", ["pagePath"], "screenPageViews", "page_view"),
        (
            "Internal referrals",
            ["pageReferrer", "pagePath"],
            "screenPageViews",
            "page_view",
        ),
        ("Shares", ["pagePath"], "eventCount", "share"),
        ("Downloads", ["pagePath"], "eventCount", "example_download"),
    ]
    if share_dimension:
        specs.append(
            (
                "Share methods",
                ["pagePath", share_dimension],
                "eventCount",
                "share",
            )
        )
    else:
        results["Share methods"] = {
            "error": "Share method dimension unavailable."
        }
    for name, dimensions, metric, event in specs:
        body = {
            "dateRanges": [dates],
            "dimensions": [{"name": d} for d in dimensions],
            "metrics": [{"name": metric}],
            "dimensionFilter": scope(stream, event),
            "orderBys": [
                {"dimension": {"dimensionName": d}} for d in dimensions
            ],
        }
        if name == "Internal referrals":
            body["dimensionFilter"]["andGroup"]["expressions"].append(
                match("pageReferrer", "https://" + HOST + BASE, "BEGINS_WITH")
            )
        results[name] = run_section(query, body, time_zone=time_zone)
    for name, body in funnel_requests(study, stream, dates):
        results[name] = run_section(query, body)
    return results


def run_section(query, body, time_zone=None):
    """Keep a section failure and its exact request with the report."""
    try:
        result = (
            core(query, body, time_zone) if time_zone else funnel(query, body)
        )
    except (ReportError, KeyError, ValueError) as exc:
        result = {"error": str(exc)}
    return dict(request=body, **result)


def cell(value):
    """Format a value for a Markdown table cell."""
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value).replace("|", r"\|").replace("\n", " ")


def table(lines, headings, rows):
    """Append a Markdown table to a report."""
    lines.extend(
        ["", "| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)]
    )
    for row in rows:
        lines.append("| " + " | ".join(map(cell, row)) + " |")


def percent(numer, denom):
    """Format a rate, preserving an unknown or undefined denominator."""
    return (
        f"{100 * numer / denom:.1f}%" if numer is not None and denom else None
    )


def total(report):
    """Sum a complete measure or propagate unavailability."""
    if "error" in report or (not report["rows"] and report.get("quality")):
        return None
    return sum(row[-1] for row in report["rows"])


def render_pages(lines, data):
    """Join independently queried actions to the page leaderboard."""
    maps = {
        name: dict(data[name].get("rows", []))
        for name in ("Views", "Shares", "Downloads")
    }
    method_rows = data["Share methods"].get("rows", [])
    methods = {(p, m): n for p, m, n in method_rows}
    pages = sorted(
        set().union(*(m.keys() for m in maps.values())),
        key=lambda p: (-maps["Views"].get(p, 0), p),
    )

    def page_count(name, page):
        if "error" in data[name] or data[name].get("quality"):
            return maps[name].get(page)
        return maps[name].get(page, 0)

    def page_row(page):
        views, shares, downloads = (page_count(n, page) for n in maps)
        native, copied = (
            methods.get((page, m), 0) for m in ("native_share", "copy_link")
        )
        if "error" in data["Share methods"] or data["Share methods"].get(
            "quality"
        ):
            native, copied = (
                methods.get((page, m)) for m in ("native_share", "copy_link")
            )
        unknown = (
            None
            if None in (shares, native, copied)
            else shares - native - copied
        )
        return [page, views, shares, native, copied, unknown, downloads]

    page_rows = [page_row(p) for p in pages]
    lines += ["", "## Most visited pages"]
    display = page_rows[:10]
    if len(page_rows) > 10:
        other = zip(*(r[1:] for r in page_rows[10:]), strict=True)
        display.append(
            [
                "All remaining pages",
                *[sum(col) if None not in col else None for col in other],
            ]
        )
    table(
        lines,
        [
            "Page",
            "Views",
            "Shares",
            "Native",
            "Copies",
            "Other / unknown",
            "Download clicks",
        ],
        display,
    )


def render_funnels(lines, data, prior):
    """Show step losses and point to the largest onboarding drop."""
    candidates = []
    for name, report in data.items():
        if "funnel" not in report.get("request", {}):
            continue
        lines += ["", "## " + name]
        if "error" in report:
            lines.append("Unavailable.")
            continue
        rows = []
        last = None
        previous_name = ""
        for step_name, count in report["rows"]:
            lost = last - count if None not in (last, count) else None
            rows.append([step_name, count, percent(count, last), lost])
            if (
                name == "First simulation"
                and lost is not None
                and not report.get("quality")
            ):
                candidates.append((lost, previous_name, step_name))
            previous_name, last = step_name, count
        table(lines, ["Step", "Active users", "Continued", "Lost"], rows)
        end_rate = percent(last, rows[0][1]) if rows else None
        before = prior.get(name, {}).get("rows", [])
        old_rate = percent(before[-1][1], before[0][1]) if before else None
        lines += [
            "",
            f"End-to-end completion: {cell(end_rate)}. "
            f"Preceding period: {cell(old_rate)}.",
        ]
    if candidates and max(candidates)[0] > 0:
        lost, before, after = max(candidates)
        lines += [
            "",
            "## Page to inspect",
            "",
            f"The largest onboarding loss was from {before} to {after} "
            f"({lost:,} observed users). "
            "Inspect the link and intervening instructions, then check "
            "whether the drop persists across periods.",
        ]


def render(snapshot):
    """Render all available evidence as a local Markdown report."""
    periods = snapshot["periods"]
    current = periods[0]
    data = current["reports"]
    prior = periods[1]["reports"] if len(periods) > 1 else {}
    lines = [
        "# Particula documentation usage",
        "",
        f"{current['startDate']} through {current['endDate']} "
        f"({snapshot['timeZone']}).",
        f"Property {snapshot['property']} · stream {snapshot['stream']} · "
        f"retrieved {snapshot['retrieved']}.",
        "",
        f"Study selected for discovery, downloads and sharing: "
        f"{snapshot['study']}",
        "",
        "Counts cover observed, opted-in traffic. "
        "Recently processed dates are provisional.",
    ]
    if snapshot.get("synthetic"):
        lines.insert(2, "**Fictional data for testing.**")
    if prior:
        lines.append(
            f"Comparison period: {periods[1]['startDate']} through "
            f"{periods[1]['endDate']}."
        )
    else:
        lines.append(
            "A complete preceding 28-day collection period is unavailable."
        )
    if snapshot.get("activation"):
        lines.append(f"Collection began {snapshot['activation']}.")
    table(
        lines,
        ["Measure", "Current", "Preceding 28 days"],
        [
            [name, total(data[name]), total(prior[name]) if prior else None]
            for name in ("Sessions", "Views", "Shares", "Downloads")
        ],
    )
    render_pages(lines, data)
    referrals = data.get("Internal referrals", {}).get("rows", [])
    if referrals:
        lines += ["", "## Most frequent internal page transitions"]
        pairs = sorted(referrals, key=lambda row: (-row[2], row[0], row[1]))
        table(
            lines,
            ["From", "To", "Referred views"],
            [
                [source.removeprefix("https://" + HOST), dest, count]
                for source, dest, count in pairs
                if source != "https://" + HOST + dest
            ][:5],
        )
    render_funnels(lines, data, prior)
    lines += [
        "",
        "## Evidence limits",
        "",
        "Funnel users can appear in multiple journeys. "
        "Each transition allows 30 minutes. "
        "A download records a click; a share records a handoff or copy. "
        "A dash means unavailable or undefined.",
    ]
    for period in periods:
        for name, section in period["reports"].items():
            issue = section.get("error") or section.get("quality")
            if issue:
                lines.append(f"- {period['startDate']} · {name}: {issue}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    """Retrieve a live aggregate snapshot or replay a saved one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--property", default=os.getenv("GA4_PROPERTY_ID"))
    parser.add_argument("--stream", default=os.getenv("GA4_STREAM_ID"))
    parser.add_argument(
        "--timezone", dest="zone", default=os.getenv("GA4_TIME_ZONE")
    )
    parser.add_argument(
        "--activation",
        type=date.fromisoformat,
        help="First production collection date",
    )
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        help="Last complete date (default yesterday)",
    )
    parser.add_argument("--study", default=STUDY)
    parser.add_argument("--method-dimension", default="customEvent:method")
    parser.add_argument(
        "--snapshot", type=Path, help="Save aggregate evidence as JSON"
    )
    parser.add_argument(
        "--replay", type=Path, help="Render saved evidence offline"
    )
    args = parser.parse_args(argv)
    if args.replay:
        print(render(json.loads(args.replay.read_text())), end="")
        return
    if not all(
        re.fullmatch(r"[0-9]+", v or "") for v in (args.property, args.stream)
    ):
        parser.error(
            "Live queries require numeric --property and --stream IDs."
        )
    if not args.zone or not args.activation:
        parser.error(
            "Supply --timezone and --activation to define collection coverage."
        )
    if not re.fullmatch(r"/particula/[\w/-]+/", args.study):
        parser.error(
            "--study must be an exact Particula page path ending in /."
        )
    today = datetime.now(ZoneInfo(args.zone)).date()
    end = args.end or today - timedelta(days=1)
    if not args.activation <= end < today:
        parser.error("--end must be a completed date on or after activation.")
    query = GoogleReports(args.property)
    metadata = query("v1beta", "metadata")
    supported = {d["apiName"] for d in metadata.get("dimensions", [])}
    method = (
        args.method_dimension if args.method_dimension in supported else None
    )
    snapshot = {
        "property": args.property,
        "stream": args.stream,
        "study": args.study,
        "timeZone": args.zone,
        "activation": str(args.activation),
        "retrieved": datetime.now(timezone.utc).isoformat(),
        "periods": [],
    }
    for offset in (0, 28):
        last = end - timedelta(days=offset)
        first = last - timedelta(days=27)
        if offset and first < args.activation:
            break
        dates = {
            "startDate": str(max(first, args.activation)),
            "endDate": str(last),
        }
        reports = collect(
            query, args.stream, args.study, dates, args.zone, method
        )
        snapshot["periods"].append(dict(dates, reports=reports))
    if args.snapshot:
        args.snapshot.write_text(json.dumps(snapshot, indent=2) + "\n")
    print(render(snapshot), end="")
    if any(
        "error" in section
        for p in snapshot["periods"]
        for name, section in p["reports"].items()
        if name != "Share methods"
    ):
        raise ReportError("Report is partial. See the evidence limits.")


if __name__ == "__main__":
    try:
        main()
    except ReportError as error:
        sys.exit(str(error))
