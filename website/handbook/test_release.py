"""Exercise the Handbook release boundary without network access."""

import hashlib
import json
import os
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import release

ENV = {
    "GITHUB_EVENT_NAME": "push",
    "GITHUB_REPOSITORY": "uncscode/particula",
    "GITHUB_REF": "refs/heads/main",
    "GITHUB_SHA": "a" * 40,
    "EDITION": "v0.2.0",
}
OUTPUT = Path("editions")
TAG = "handbook-v0.2.0"


class ReleaseTests(unittest.TestCase):
    """Use independent input and public file lists."""

    def setUp(self):
        """Create a fresh checkout with no previous version."""
        self.enterContext(
            chdir(self.enterContext(tempfile.TemporaryDirectory()))
        )
        release.VERSION.parent.mkdir(parents=True)
        release.VERSION.write_text("v0.2.0\n")
        self.previous = "previous" / release.VERSION
        self.previous.parent.mkdir(parents=True)

    def test_push(self):
        """Ignore introduction and rollback. Compare numerically."""
        self.assertEqual(release.select(ENV), "")
        for old, expected in [
            ("v0.1.11", "v0.2.0"),
            ("v0.2.0", ""),
            ("v0.10.0", ""),
            ("v1.0.0", ""),
        ]:
            self.previous.write_text(old)
            self.assertEqual(release.select(ENV), expected)
        self.previous.write_text("v0.1.1")
        for change in [
            {"GITHUB_EVENT_NAME": "pull_request"},
            {"GITHUB_REPOSITORY": "other/particula"},
            {"GITHUB_REF": "refs/heads/other"},
            {"GITHUB_REF": "refs/tags/main"},
        ]:
            self.assertEqual(release.select(ENV | change), "")
            with self.assertRaises(ValueError):
                release.publish(ENV | change, OUTPUT)

    def test_manual(self):
        """Even a matching edition cannot publish on dispatch."""
        env = ENV | {"GITHUB_EVENT_NAME": "workflow_dispatch"}
        self.assertEqual(release.select(env), "v0.2.0")
        self.assertEqual(
            release.select(env | {"REQUESTED": "v1.0.0"}), "v1.0.0"
        )
        with self.assertRaises(ValueError):
            release.publish(env, OUTPUT)
        for bad in ("v1.02.3", "v1.2.3\nedition=yes", "v1.2.3-rc", "v١.2.3"):
            with self.assertRaises(ValueError):
                release.select(env | {"REQUESTED": bad})
            release.VERSION.write_text(bad)
            with self.assertRaises(ValueError):
                release.select(ENV)

    def build(self):
        """Simulate distinct books and private verification reports."""
        combined = Path("combined")
        combined.mkdir()
        (combined / "cover.png").write_bytes(b"cover")
        for suffix in "all i ii iii iv v vi vii".split():
            source = combined
            if suffix != "all":
                source = Path("volumes") / ("part-" + suffix)
                source.mkdir(parents=True)
                base = "https://particula.science/theory/editions/v0.2.0/"
                (source / "volume.json").write_text(
                    json.dumps({"identifier": base + source.name})
                )
            (source / "particula-handbook.pdf").write_text(suffix + "pdf")
            uid = "https://particula.science/theory/editions/v0.2.0"
            if suffix != "all":
                uid += "/" + source.name
            with ZipFile(source / "particula-handbook.epub", "w") as book:
                book.writestr(
                    "book.opf", f'<dc:identifier id="uid">{uid}</dc:identifier>'
                )

    def test_mixed(self):
        """Reject stale or misplaced editions even with a complete set."""
        self.build()
        with ZipFile("combined/particula-handbook.epub", "w") as book:
            book.writestr("book.opf", "old edition")
        with self.assertRaisesRegex(ValueError, "Wrong EPUB"):
            release.package("v0.2.0", OUTPUT)

    def test_complete(self):
        """Only the 16 books, combined cover and manifest are public."""
        self.build()
        release.package("v0.2.0", OUTPUT)
        expected = {"cover.png", "SHA256SUMS"}
        for ext in ("pdf", "epub"):
            expected.add("particula-handbook." + ext)
            for part in "i ii iii iv v vi vii".split():
                expected.add(f"particula-handbook-part-{part}.{ext}")
        self.assertEqual(set(release.inventory(OUTPUT)), expected)
        with self.assertRaises(FileExistsError):
            release.package("v0.2.0", OUTPUT)
        (OUTPUT / "volume.json").touch()
        with self.assertRaises(ValueError):
            release.inventory(OUTPUT)
        (OUTPUT / "volume.json").unlink()
        (OUTPUT / "cover.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            release.inventory(OUTPUT)

    def test_partial(self):
        """Missing files must stop packaging."""
        self.build()
        Path("volumes/part-iv/particula-handbook.pdf").unlink()
        with self.assertRaises(FileNotFoundError):
            release.package("v0.2.0", OUTPUT)

    def test_collision(self):
        """Copies of the same volume under two names are invalid."""
        self.build()
        Path("volumes/part-iv/particula-handbook.pdf").write_text("ipdf")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            release.package("v0.2.0", OUTPUT)

    def test_draft_refused(self):
        """A refused draft POST must be the only attempted write."""
        self.build()
        release.package("v0.2.0", OUTPUT)
        responses = [[], [], RuntimeError("403 draft refused")]
        with patch.object(release, "api", side_effect=responses) as api:
            with self.assertRaisesRegex(RuntimeError, "403 draft refused"):
                release.publish(ENV, OUTPUT)
        self.assertEqual(len(api.call_args_list), 3)
        refs, releases, draft = api.call_args_list
        self.assertEqual(refs.args, ("git/matching-refs/tags/" + TAG,))
        self.assertEqual(releases.args, ("releases?per_page=100&page=1",))
        self.assertEqual(draft.args[:2], ("releases", "POST"))
        self.assertTrue(draft.args[2]["draft"])
        self.assertEqual(draft.args[2]["target_commitish"], ENV["GITHUB_SHA"])

    def test_publish(self):
        """Only a complete, matching draft can be promoted by ID."""
        self.build()
        release.package("v0.2.0", OUTPUT)
        for fault in (
            "tag",
            "draft",
            "upload",
            "missing",
            "digest",
            "race",
            "denied",
            "wrong_sha",
            "wrong_ref",
            "promotion",
            None,
        ):
            with self.subTest(fault=fault):
                self.stage(fault)

    def stage(self, fault):
        """Record writes and vary remote responses."""
        events = []
        assets = []
        draft = {"id": 5, "prerelease": False, "assets": assets}

        def fake(path, method="GET", data=None):
            if path == "git/matching-refs/tags/" + TAG:
                self.assertEqual(method, "GET")
                suffix = "" if fault == "tag" else "1"
                return [{"ref": "refs/tags/" + TAG + suffix}]
            if path.startswith("releases?"):
                self.assertEqual(method, "GET")
                return [{"tag_name": TAG}] if fault == "draft" else []
            if path == "git/refs":
                events.append("reserve")
                return self.reserve(method, data, fault)
            if method == "GET":
                self.assertEqual(path, "releases/5")
                events.append("inspect")
                return draft
            if method == "PATCH":
                events.append("promote")
                self.assertEqual(path, "releases/5")
                self.assertEqual(data, {"draft": False, "make_latest": "false"})
                if fault == "promotion":
                    raise RuntimeError("promotion failed")
                return
            self.assertEqual(method, "POST")
            if path == "releases":
                events.append("draft")
                self.assertTrue(data["draft"])
                self.assertEqual(data["target_commitish"], ENV["GITHUB_SHA"])
                self.assertEqual(data["tag_name"], TAG)
                draft.update(data)
                return draft
            self.assertTrue(path.startswith("releases/5/assets?name="))
            events.append("upload")
            self.upload(path, data, fault, assets)

        with patch.object(release, "api", fake):
            if fault:
                with self.assertRaises((ValueError, RuntimeError)):
                    release.publish(ENV, OUTPUT)
            else:
                release.publish(ENV, OUTPUT)
        self.check_order(events, fault)

    def check_order(self, events, fault):
        """Failed requests leave all remote records intact."""
        checked = ["draft"] + ["upload"] * 18 + ["inspect"]
        if fault in ("tag", "draft"):
            self.assertEqual(events, [])
        elif fault == "upload":
            self.assertEqual(events, ["draft"] + ["upload"] * 3)
        elif fault in ("missing", "digest"):
            self.assertEqual(events, checked)
        elif fault in ("race", "denied", "wrong_sha", "wrong_ref"):
            self.assertEqual(events, checked + ["reserve"])
        else:
            self.assertEqual(events, checked + ["reserve", "promote"])

    def reserve(self, method, data, fault):
        """Model a competing tag, insufficient permission or a bad response."""
        ref = "refs/tags/" + TAG
        sha = ENV["GITHUB_SHA"]
        self.assertEqual(method, "POST")
        self.assertEqual(data, {"ref": ref, "sha": sha})
        if fault == "race":
            raise RuntimeError("422 Reference already exists")
        if fault == "denied":
            raise RuntimeError("403 Resource not accessible by integration")
        return {
            "ref": ref + "-other" if fault == "wrong_ref" else ref,
            "object": {
                "type": "commit",
                "sha": "b" * 40 if fault == "wrong_sha" else sha,
            },
        }

    @staticmethod
    def upload(path, data, fault, assets):
        """Simulate the asset endpoint."""
        if fault == "upload" and len(assets) == 2:
            raise RuntimeError("interrupted")
        if fault == "missing" and assets:
            return
        raw = data.read()
        value = hashlib.sha256(raw).hexdigest()
        assets.append(
            {
                "name": path.split("?name=")[1],
                "digest": "bad" if fault == "digest" else "sha256:" + value,
                "size": len(raw),
                "state": "uploaded",
            }
        )

    def test_upload_transport(self):
        """Stream the actual bytes to the asset host with a known length."""
        path = Path("asset")
        path.write_bytes(b"book")
        with (
            patch.dict(os.environ, {"GH_TOKEN": "test"}),
            patch("http.client.HTTPSConnection") as connection,
            path.open("rb") as stream,
        ):
            conn = connection.return_value
            conn.getresponse.return_value.status = 201
            conn.getresponse.return_value.read.return_value = b"{}"
            release.api("releases/5/assets?name=asset", "POST", stream)
            self.assertEqual(connection.call_args.args[0], "uploads.github.com")
            args = conn.request.call_args.args
            self.assertIs(args[2], stream)
            self.assertEqual(args[3]["Content-Length"], "4")
