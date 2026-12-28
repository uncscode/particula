"""Check both GitHub Actions write paths against an offline GitHub API."""

from unittest.mock import Mock

import pytest
from scripts import ci_pins as pins

BASE = "b" * 40
HEAD = "c" * 40
UPDATE = f"{pins.PREFIX}update-123-{HEAD}"


@pytest.fixture
def candidate(monkeypatch, tmp_path):
    """Use a minimal checkout and a recorded sequence of Git database writes."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / pins.PINS
    path.parent.mkdir()
    path.write_text("numpy==2.5.5\n")
    monkeypatch.setenv("GITHUB_SHA", BASE)
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_run")
    monkeypatch.setenv("TESTS", "success")
    monkeypatch.setenv("MYPY", "success")
    monkeypatch.setenv("PINS", "numpy==2.6.0\n")
    responses = [
        [],
        {"object": {"sha": BASE}},
        {"tree": {"sha": "initial"}},
        {"sha": "pins-tree"},
        {"sha": HEAD},
        {},
        {"html_url": "pr"},
    ]
    api = Mock(side_effect=responses)
    monkeypatch.setattr(pins, "api", api)
    return api


@pytest.mark.parametrize("failure", [None, "TESTS", "MYPY"])
def test_propose_only_pins(candidate, monkeypatch, failure):
    """A red daily job produces a draft that can never automatically queue."""
    if failure:
        monkeypatch.setenv(failure, "failure")
    assert pins.propose() == "pr"
    tree, commit, ref, pull = candidate.call_args_list[-4:]
    assert tree.kwargs == {
        "base_tree": "initial",
        "tree": [
            {
                "path": pins.PINS,
                "mode": "100644",
                "type": "blob",
                "content": "numpy==2.6.0\n",
            }
        ],
    }
    assert commit.kwargs["parents"] == [BASE]
    assert ref.kwargs["sha"] == HEAD
    assert pull.kwargs["base"] == "main"
    assert pull.kwargs["draft"] == bool(failure)
    assert "actions/runs/123" in pull.kwargs["body"]
    branch = pull.kwargs["head"]
    assert ref.kwargs["ref"] == f"refs/heads/{branch}"
    if failure:
        monkeypatch.setenv("BRANCH", branch)
        assert "Only untouched" in pins.queue()
    else:
        assert branch == UPDATE


def test_no_change_duplicate_or_stale(candidate, monkeypatch):
    """Never rewrite a contributor's fix or propose an outdated base."""
    monkeypatch.setenv("PINS", "numpy==2.5.5\n")
    assert "No version" in pins.propose()
    candidate.assert_not_called()
    monkeypatch.setenv("PINS", "numpy==2.6.0\n")
    monkeypatch.setenv("GITHUB_SHA", HEAD)
    assert "main changed" in pins.propose()
    assert candidate.call_count == 2
    candidate.side_effect = [
        [
            {
                "head": {"ref": UPDATE, "repo": {"full_name": pins.REPO}},
                "html_url": "existing",
            }
        ]
    ]
    assert "untouched" in pins.propose()


@pytest.mark.parametrize(
    "line",
    [
        "-r other.txt",
        "scipy @ https://example.org",
        "numpy==1",
        "scipy>=1",
        "particula==1",
        "--index-url https://example.org",
    ],
)
def test_reject_non_pin_data(candidate, line, monkeypatch):
    """Reject dependency directives before requesting any writes."""
    monkeypatch.setenv("PINS", f"numpy==2.6.0\n{line}\n")
    with pytest.raises(ValueError):
        pins.propose()
    candidate.assert_not_called()


@pytest.fixture
def reviewed(monkeypatch):
    """Build successful, current check and review evidence."""
    monkeypatch.setenv("BOT", "github-actions")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_run")
    monkeypatch.setenv("BRANCH", UPDATE)
    contexts = [
        {
            "name": name,
            "status": "COMPLETED",
            "conclusion": "SUCCESS",
            "checkSuite": {"app": {"databaseId": 15368}},
        }
        for name in pins.REQUIRED
    ]
    commit = {
        "parents": {"nodes": [{"oid": BASE}]},
        "statusCheckRollup": {
            "state": "SUCCESS",
            "contexts": {"nodes": contexts},
        },
    }
    pr = {
        "id": "pr-id",
        "number": 1,
        "headRefOid": HEAD,
        "isDraft": False,
        "isCrossRepository": False,
        "isInMergeQueue": False,
        "removals": {"totalCount": 0},
        "isMergeQueueEnabled": True,
        "mergeable": "MERGEABLE",
        "author": {"__typename": "Bot", "login": "github-actions"},
        "reviewDecision": "APPROVED",
        "latestReviews": {
            "nodes": [{"state": "APPROVED", "commit": {"oid": HEAD}}]
        },
        "reviewThreads": {"pageInfo": {"hasNextPage": False}, "nodes": []},
        "commits": {"totalCount": 1, "nodes": [{"commit": commit}]},
    }
    run = {
        "path": ".github/workflows/latest-dependencies.yml",
        "event": "schedule",
        "head_branch": "main",
        "conclusion": "success",
        "head_sha": BASE,
    }
    files = [{"filename": pins.PINS, "status": "modified"}]
    response = {"data": {"repository": {"pullRequests": {"nodes": [pr]}}}}
    api = Mock(side_effect=[response, run, files, {}])
    monkeypatch.setattr(pins, "api", api)
    return pr, run, files, api


def test_queue_matches_reviewed_commit(reviewed):
    """Enqueue by exact SHA without enabling auto-merge on later commits."""
    assert "Queued" in pins.queue()
    request = reviewed[-1].call_args.kwargs
    assert "enqueuePullRequest" in request["query"]
    assert request["variables"]["input"] == {
        "pullRequestId": "pr-id",
        "expectedHeadOid": HEAD,
    }


def test_scheduled_recheck_after_last_thread_closes(reviewed, monkeypatch):
    """Resolution after approval and checks needs no further PR event."""
    pr, run, files, api = reviewed
    thread = {"isResolved": False}
    pr["reviewThreads"]["nodes"].append(thread)
    assert "Waiting" in pins.queue()
    assert api.call_count == 1

    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.delenv("BRANCH")
    update = {"head": {"ref": UPDATE, "repo": {"full_name": pins.REPO}}}
    response = {"data": {"repository": {"pullRequests": {"nodes": [pr]}}}}
    api.side_effect = [[update], response, [update], response, run, files, {}]
    assert "Waiting" in pins.queue()
    thread["isResolved"] = True
    assert "Queued" in pins.queue()
    assert api.call_args.kwargs["variables"]["input"]["expectedHeadOid"] == HEAD


def test_scheduled_recheck_ignores_forks_and_fix_branches(
    reviewed, monkeypatch
):
    """Do not queue a draft fix or a same-named fork branch."""
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    fork = {"head": {"ref": UPDATE, "repo": {"full_name": "fork/particula"}}}
    fix = {
        "head": {"ref": pins.PREFIX + "fix-1", "repo": {"full_name": pins.REPO}}
    }
    api = reviewed[-1]
    api.side_effect = [[fork], [fix]]
    assert "No open" in pins.queue()
    assert "Only untouched" in pins.queue()
    assert api.call_count == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("headRefOid", BASE),
        ("isDraft", True),
        ("isCrossRepository", True),
        ("isInMergeQueue", True),
        ("removals", {"totalCount": 1}),
        ("isMergeQueueEnabled", False),
        ("reviewDecision", "REVIEW_REQUIRED"),
        ("mergeable", "CONFLICTING"),
        ("author", {"__typename": "User", "login": "github-actions"}),
    ],
)
def test_block_changed_or_unapproved_pr(reviewed, field, value):
    """A successful test result alone is insufficient."""
    reviewed[0][field] = value
    assert "Waiting" in pins.queue()
    assert reviewed[-1].call_count == 1


@pytest.mark.parametrize(
    "problem",
    [
        "stale-review",
        "thread",
        "missing",
        "skipped",
        "wrong-app",
        "pending",
        "failed-run",
        "wrong-base",
        "extra-file",
    ],
)
def test_incomplete_evidence_never_queues(reviewed, problem):
    """Reject stale or incomplete evidence even when other checks pass."""
    pr, run, files, api = reviewed
    checks = pr["commits"]["nodes"][0]["commit"]["statusCheckRollup"]
    gates = checks["contexts"]["nodes"]
    if problem == "stale-review":
        pr["latestReviews"]["nodes"][0]["commit"]["oid"] = BASE
    elif problem == "thread":
        pr["reviewThreads"]["nodes"].append({"isResolved": False})
    elif problem == "missing":
        gates.pop()
    elif problem == "skipped":
        gates[0]["conclusion"] = "SKIPPED"
    elif problem == "wrong-app":
        gates[0]["checkSuite"]["app"]["databaseId"] = 0
    elif problem == "pending":
        checks["state"] = "PENDING"
    elif problem == "failed-run":
        run["conclusion"] = "failure"
    elif problem == "wrong-base":
        run["head_sha"] = HEAD
    else:
        files.append({"filename": "pyproject.toml", "status": "modified"})
    assert "Queued" not in pins.queue()
    assert api.call_count < 4
