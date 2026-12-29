"""Select, package and stage a Handbook release."""

import base64
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

REPO = "uncscode/particula"
VERSION = Path("website/handbook/VERSION")
PARTS = tuple("part-" + i for i in "i ii iii iv v vi vii".split())
BOOK = "particula-handbook"
FILES = ["cover.png"] + [
    f"{BOOK}{suffix}.{ext}"
    for suffix in ["", *("-" + part for part in PARTS)]
    for ext in ("pdf", "epub")
]
SUMS = "SHA256SUMS"


def version(value):
    """Compare canonical decimal components numerically."""
    if not re.fullmatch(r"v(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}", value):
        raise ValueError("Expected vMAJOR.MINOR.PATCH")
    return tuple(map(int, value[1:].split(".")))


def file_version(raw):
    """Allow a single final line ending in the version file."""
    value = raw.decode("ascii").replace("\r\n", "\n").removesuffix("\n")
    version(value)
    return value


def tracked(path):
    """Read the version from a checked-out revision."""
    return file_version(path.read_bytes())


def check_main(edition):
    """Stop on rollback without retargeting earlier approved builds."""
    entry = api(f"contents/{VERSION}?ref=main")
    if entry["type"] != "file" or entry["encoding"] != "base64":
        raise ValueError("Unreadable Handbook VERSION on main")
    raw = base64.b64decode(entry["content"].replace("\n", ""), validate=True)
    if version(file_version(raw)) < version(edition):
        raise ValueError("Handbook VERSION rolled back on main")


def upstream(env):
    """Restrict writes to the upstream main push event."""
    return (
        env["GITHUB_EVENT_NAME"] == "push"
        and env["GITHUB_REPOSITORY"] == REPO
        and env["GITHUB_REF"] == "refs/heads/main"
    )


def select(env):
    """Manual requests only select a build. Ignore initial version adoption."""
    if env["GITHUB_EVENT_NAME"] == "workflow_dispatch":
        edition = env.get("REQUESTED") or tracked(VERSION)
        version(edition)
        return edition
    current = tracked(VERSION)
    previous = "previous" / VERSION
    if (
        upstream(env)
        and previous.exists()
        and version(current) > version(tracked(previous))
    ):
        return current
    return ""


def digest(path):
    """Stream large files without buffering the entire edition."""
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or invalid asset {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(folder, *, create=False):
    """Recompute the exact allowlist, including distinct book contents."""
    expected = set(FILES) if create else {*FILES, SUMS}
    if {p.name for p in folder.iterdir()} != expected:
        raise ValueError("Unexpected Handbook inventory")
    hashes = {name: digest(folder / name) for name in FILES}
    if len(set(hashes.values())) != len(FILES):
        raise ValueError("Duplicate Handbook files")
    manifest = "".join(
        f"{value}  {name}\n" for name, value in hashes.items()
    ).encode()
    if create:
        (folder / SUMS).write_bytes(manifest)
    hashes[SUMS] = digest(folder / SUMS)
    if (folder / SUMS).read_bytes() != manifest:
        raise ValueError("Incorrect Handbook checksums")
    return {
        name: (value, (folder / name).stat().st_size)
        for name, value in hashes.items()
    }


def package(edition, folder):
    """Flatten only verified outputs, leaving private build reports behind."""
    version(edition)
    volumes = Path("volumes")
    if {p.name for p in volumes.iterdir()} != set(PARTS):
        raise ValueError("Expected seven volumes")
    folder.mkdir()
    for name in ("cover.png", BOOK + ".pdf", BOOK + ".epub"):
        shutil.copyfile(Path("combined") / name, folder / name)
    for part in PARTS:
        source = volumes / part
        report = json.loads((source / "volume.json").read_text())
        identifier = (
            f"https://particula.science/theory/editions/{edition}/{part}"
        )
        if report["identifier"] != identifier:
            raise ValueError(f"Wrong volume report for {part}")
        for ext in ("pdf", "epub"):
            shutil.copyfile(
                source / f"{BOOK}.{ext}", folder / f"{BOOK}-{part}.{ext}"
            )
    for path in folder.glob("*.epub"):
        suffix = path.stem.removeprefix(BOOK).replace("-", "/", 1)
        expected = (
            f"https://particula.science/theory/editions/{edition}{suffix}"
        )
        with ZipFile(path) as archive:
            marker = f'<dc:identifier id="uid">{expected}</dc:identifier>'
            if marker.encode() not in archive.read("book.opf"):
                raise ValueError(f"Wrong EPUB edition in {path}")
    inventory(folder, create=True)


def api(path, method="GET", data=None):
    """Send JSON or a streamed asset to GitHub without following redirects."""
    headers = {
        "User-Agent": "particula-handbook",
        "Authorization": "Bearer " + os.environ["GH_TOKEN"],
    }
    host = "api.github.com"
    if hasattr(data, "read"):
        host = "uploads.github.com"
        asset = Path(data.name)
        headers["Content-Type"] = {
            ".pdf": "application/pdf",
            ".epub": "application/epub+zip",
            ".png": "image/png",
            SUMS: "text/plain",
        }[asset.suffix or asset.name]
        headers["Content-Length"] = str(os.fstat(data.fileno()).st_size)
    elif data is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(data).encode()
    conn = http.client.HTTPSConnection(host, timeout=300)
    try:
        conn.request(method, f"/repos/{REPO}/{path}", data, headers)
        response = conn.getresponse()
        if response.status not in (200, 201):
            raise RuntimeError(f"{method} {path} failed with {response.status}")
        return json.load(response)
    finally:
        conn.close()


def guard(tag):
    """Reject existing tags and releases, including untagged drafts."""
    refs = api(f"git/matching-refs/tags/{tag}")
    if any(item["ref"] == f"refs/tags/{tag}" for item in refs):
        raise ValueError("Edition already tagged")
    page = 1
    while True:
        releases = api(f"releases?per_page=100&page={page}")
        if any(item["tag_name"] == tag for item in releases):
            raise ValueError("Existing release or draft requires inspection")
        if len(releases) < 100:
            return
        page += 1


def publish(env, folder):
    """Only promote the newly created draft after verifying every upload."""
    if not upstream(env) or tracked(VERSION) != env["EDITION"]:
        raise ValueError("Unauthorized edition")
    sha = env["GITHUB_SHA"]
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Expected full source SHA")
    files = inventory(folder)
    tag = "handbook-" + env["EDITION"]
    guard(tag)
    print(f"Source {sha}, {SUMS} SHA-256 {files[SUMS][0]}", flush=True)
    check_main(env["EDITION"])
    draft = api(
        "releases",
        "POST",
        {
            "tag_name": tag,
            "target_commitish": sha,
            "name": "The Particula Handbook · " + env["EDITION"],
            "body": f"Handbook and Parts I–VII in PDF and EPUB from {sha}.",
            "draft": True,
        },
    )
    endpoint = f"releases/{draft['id']}"
    print(f"Staging {tag} at {endpoint}", flush=True)
    for name in files:
        with (folder / name).open("rb") as stream:
            api(f"{endpoint}/assets?name={name}", "POST", stream)
    remote = api(endpoint)
    assets = remote["assets"]
    actual = {
        a["name"]: (a["digest"], a["size"])
        for a in assets
        if a["state"] == "uploaded"
    }
    expected = {
        name: ("sha256:" + value, size) for name, (value, size) in files.items()
    }
    if (
        remote["draft"] is not True
        or remote["prerelease"] is not False
        or remote["tag_name"] != tag
        or remote["target_commitish"] != sha
        or len(assets) != len(files)
        or actual != expected
    ):
        raise ValueError("Draft verification failed")
    # GitHub ignores target_commitish for an existing tag. Create the ref
    # atomically so a competing tag cannot silently select another commit.
    ref = f"refs/tags/{tag}"
    check_main(env["EDITION"])
    created = api("git/refs", "POST", {"ref": ref, "sha": sha})
    if (
        created["ref"] != ref
        or created["object"]["type"] != "commit"
        or created["object"]["sha"] != sha
    ):
        raise ValueError("Reserved tag does not match the verified commit")
    # REST equivalent of gh release edit --draft=false --latest=false.
    api(endpoint, "PATCH", {"draft": False, "make_latest": "false"})


if __name__ == "__main__":
    output = Path("editions")
    match sys.argv[1]:
        case "select":
            print("edition=" + select(os.environ))
        case "package":
            package(os.environ["EDITION"], output)
        case "publish":
            publish(os.environ, output)
        case _:
            raise SystemExit("Expected select, package or publish")
