"""Check offline development identities independently of publication."""

import json
from dataclasses import asdict, replace

import pytest
from packaging.version import Version
from particula._version import runtime_key
from scripts import release
from scripts.development_release import DevelopmentBuild, DevelopmentPlan, plan

FIRST = DevelopmentBuild("0.5.7", "2026-12-21", "a" * 40, "0.6.0.dev20261221")
SECOND = DevelopmentBuild("0.5.8", "2026-12-22", "b" * 40, "0.6.0.dev20261222")


def _request(
    stable: str = FIRST.stable_version,
    day: str = FIRST.utc_day,
    sha: str = FIRST.commit,
    history: tuple[DevelopmentBuild, ...] = (),
) -> DevelopmentPlan:
    return plan(
        stable_version=stable, utc_day=day, commit=sha, successful=history
    )


@pytest.mark.parametrize(
    "stable,day,next_day,target",
    [
        ("0.5.7", "2026-12-21", "2026-12-22", "0.6.0"),
        ("0.9.99", "2028-02-28", "2028-02-29", "0.10.0"),
        ("1.0.0", "2000-02-29", "2000-03-01", "1.1.0"),
        ("10.12.0", "2026-12-31", "2027-01-01", "10.13.0"),
        ("0.0.0", "1000-01-01", "9999-12-31", "0.1.0"),
    ],
)
def test_pep440_order(
    stable: str, day: str, next_day: str, target: str
) -> None:
    """Each daily build sorts between the source stable and next final."""
    first = _request(stable, day)
    second = _request(stable, next_day, SECOND.commit, (first.build,))
    assert first.action == second.action == "build"
    a, b = Version(first.build.version), Version(second.build.version)
    assert Version(stable) < a < b < Version(target)
    assert (
        runtime_key(stable)
        < runtime_key(first.build.version)
        < runtime_key(second.build.version)
        < runtime_key(target)
    )
    assert (
        str(a) == first.build.version == target + ".dev" + day.replace("-", "")
    )
    assert (
        str(b)
        == second.build.version
        == target + ".dev" + next_day.replace("-", "")
    )
    with pytest.raises(ValueError, match="stable"):
        release.version_parts(first.build.version)


@pytest.mark.parametrize(
    "stable,target", [("0.6.0", "0.7.0"), ("1.0.0", "1.1.0")]
)
def test_stable_transition(stable: str, target: str) -> None:
    """A new line can start on the same UTC day after a stable release."""
    result = _request(stable, FIRST.utc_day, SECOND.commit, (FIRST,))
    assert result.action == "build"
    assert result.build.version == f"{target}.dev20261221"
    assert (
        Version(FIRST.version) < Version(stable) < Version(result.build.version)
    )


def test_verified_history_round_trip() -> None:
    """Only verified builds are persisted, and skips retain their identity."""
    first = _request()
    assert first == DevelopmentPlan("build", FIRST)
    stored = json.dumps(asdict(first.build))
    history = [DevelopmentBuild(**json.loads(stored))]
    retry = plan(
        stable_version="0.5.7",
        utc_day="2026-12-21",
        commit=FIRST.commit,
        successful=history,
    )
    assert retry == DevelopmentPlan("skip_retry", FIRST)
    later = _request(day="2027-01-01", history=tuple(history))
    assert later == DevelopmentPlan("skip_unchanged", FIRST)
    assert history == [FIRST]


def test_patch_increase_on_a_later_day() -> None:
    """A new revision can advance within a minor line across stable patches."""
    result = _request("0.5.8", "2026-12-22", SECOND.commit, (FIRST,))
    assert result == DevelopmentPlan("build", SECOND)
    retry = _request("0.5.8", "2026-12-22", SECOND.commit, (FIRST, SECOND))
    assert retry == DevelopmentPlan("skip_retry", SECOND)


@pytest.mark.parametrize("stable", ["0.5.7", "0.5.8"])
def test_version_collision(stable: str) -> None:
    """Even a stable patch increase cannot reassign a dated version."""
    with pytest.raises(ValueError, match="another commit"):
        _request(stable, sha=SECOND.commit, history=(FIRST,))


def test_prior_commit_cannot_hide_collision() -> None:
    """Report the occupied version before rejecting a superseded SHA."""
    second = replace(SECOND, stable_version="0.5.7")
    with pytest.raises(ValueError, match="another commit"):
        _request(day=second.utc_day, history=(FIRST, second))
    with pytest.raises(ValueError, match="superseded"):
        _request(day="2026-12-23", history=(FIRST, second))


def test_only_latest_commit_can_skip() -> None:
    """Check every prior SHA even if the stable version never changed."""
    second = replace(SECOND, stable_version=FIRST.stable_version)
    third = DevelopmentBuild(
        "0.5.7", "2026-12-23", "c" * 40, "0.6.0.dev20261223"
    )
    history = (FIRST, second, third)
    for stale in (FIRST, second):
        with pytest.raises(ValueError, match="superseded"):
            _request(day="2026-12-24", sha=stale.commit, history=history)
    retry = _request(day=third.utc_day, sha=third.commit, history=history)
    assert retry == DevelopmentPlan("skip_retry", third)
    later = _request(day="2026-12-24", sha=third.commit, history=history)
    assert later == DevelopmentPlan("skip_unchanged", third)


@pytest.mark.parametrize(
    "stable",
    [
        "",
        None,
        5,
        "0.5",
        "0.5.0.0",
        "v0.5.0",
        "00.5.0",
        "0.05.0",
        "0.5.00",
        "0.5.0rc1",
        FIRST.version,
        "0.5.0+local",
        "0.5.0\n",
        "0.5٢.0",
    ],
)
def test_invalid_stable(stable) -> None:
    """Reject noncanonical stable inputs before deriving the next minor."""
    with pytest.raises(ValueError):
        _request(stable=stable)


@pytest.mark.parametrize(
    "day",
    [
        None,
        20261221,
        "",
        "0999-12-31",
        "0000-01-01",
        "2026-02-29",
        "2100-02-29",
        "2026-04-31",
        "2026-13-01",
        "2026-00-01",
        "2026-01-00",
        "20261221",
        "2026-W52-1",
        "2026-1-01",
        "2026-12-21T00:00:00Z",
        "2026-12-21\n",
        "2026-12-2１",
    ],
)
def test_invalid_day(day) -> None:
    """Require an unambiguous, canonical calendar day."""
    with pytest.raises(ValueError):
        _request(day=day)


@pytest.mark.parametrize(
    "sha",
    [
        None,
        123,
        "",
        "0" * 40,
        "a" * 39,
        "a" * 41,
        "a" * 64,
        "A" * 40,
        "g" * 40,
        FIRST.commit + "\n",
    ],
)
def test_invalid_commit(sha) -> None:
    """Reject missing, abbreviated, null and malformed commit IDs."""
    with pytest.raises(ValueError, match="commit"):
        _request(sha=sha)


@pytest.mark.parametrize(
    "history",
    [
        None,
        "",
        {},
        [None],
        [asdict(FIRST)],
        [replace(FIRST, version="0.6.0")],
        [replace(FIRST, version="0.6.0.dev20261220")],
        [replace(FIRST, version="0.7.0.dev20261221")],
        [replace(FIRST, stable_version="0.05.7")],
        [replace(FIRST, utc_day="2026-02-29", version="0.6.0.dev20260229")],
        [replace(FIRST, commit="HEAD")],
    ],
)
def test_invalid_history(history) -> None:
    """Missing history and corrupt success records cannot authorize builds."""
    with pytest.raises(ValueError):
        _request(day="2027-01-01", sha="c" * 40, history=history)


@pytest.mark.parametrize(
    "history,reason",
    [
        ((FIRST, FIRST), "Multiple successes for 0.6.0"),
        (
            (FIRST, replace(FIRST, commit=SECOND.commit)),
            "Multiple successes for 0.6.0",
        ),
        ((FIRST, replace(SECOND, commit=FIRST.commit)), "one commit"),
        (
            (FIRST, replace(SECOND, stable_version="0.5.6")),
            "Stable version regressed",
        ),
        ((SECOND, FIRST), "UTC day regressed"),
    ],
)
def test_ambiguous_history(history, reason: str) -> None:
    """An apparent retry must still validate the entire success history."""
    with pytest.raises(ValueError, match=reason):
        _request(history=history)


def test_stale_candidate() -> None:
    """Reject regressions even when the development version would advance."""
    with pytest.raises(ValueError, match="UTC day regressed"):
        _request("0.6.0", "2026-12-20", SECOND.commit, (FIRST,))
    with pytest.raises(ValueError, match="Stable version regressed"):
        _request("0.5.6", "2026-12-22", SECOND.commit, (FIRST,))
    with pytest.raises(ValueError, match="two stable versions"):
        _request("0.5.8", "2026-12-22", FIRST.commit, (FIRST,))
    with pytest.raises(ValueError, match="UTC day regressed"):
        _request(history=(FIRST, SECOND))
