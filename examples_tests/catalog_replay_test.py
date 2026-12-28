"""Check the catalog guide from the offline selection through CPU endpoints."""

import json
import os
import re
import runpy
import shlex
import socket
import subprocess
import sys
from math import exp
from pathlib import Path
from shutil import copyfile, which

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog.cli import main
from scipy.integrate import solve_ivp
from scripts.assess_chemical_catalog import assess_soap

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/guide/processes/gas-chemistry.md"
STUDY = ROOT / "docs/studies/validation/condensation/gas-chemistry.md"


@pytest.fixture
def replay_setup():
    """Read the complete Bash block, including its Python heredoc."""
    section = GUIDE.read_text().split("## Replay catalog 1.0.0 offline")[1]
    return section.split("```bash")[1].split("```")[0]


def _run_setup(tmp_path, script):
    """Run the guide in ordinary Bash with errexit off."""
    bash = which("bash")
    if not bash:
        pytest.skip("This guide requires Bash")
    return subprocess.run(  # noqa: S603 - tracked guide in an isolated directory
        [bash, "--noprofile", "--norc", "+e", "-c", script],
        cwd=tmp_path,
        env={"PATH": os.environ.get("PATH", os.defpath)},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("existing", [False, True])
def test_setup_stops_on_failure(replay_setup, existing, tmp_path):
    """A failed install or mkdir must stop ordinary Bash before cd and cp."""
    replay = tmp_path / ".artifacts/replay"
    if existing:
        replay.mkdir(parents=True)
        (replay / "daylight.txt").write_text("previous run")
    # Trace the commands that must be skipped without installing a catalog.
    script = """
python() { echo install; return 23; }
cd() { echo cd; builtin cd "$@"; }
cp() { echo copy; }
"""
    result = _run_setup(tmp_path, script + replay_setup)
    assert result.returncode == (1 if existing else 23)
    assert result.stdout.splitlines() == ([] if existing else ["install"])
    if existing:
        assert (replay / "daylight.txt").read_text() == "previous run"


def test_setup_ignores_cdpath(replay_setup, tmp_path):
    """Keep the copied inputs beside the new catalog despite Bash CDPATH."""
    previous = tmp_path / "elsewhere/.artifacts/replay"
    previous.mkdir(parents=True)
    (previous / "daylight.txt").write_text("previous run")
    data = Path("docs/data/gas-chemistry")
    (tmp_path / data).mkdir(parents=True)
    names = ("daylight.txt", "oh-targets.json")
    for name in names:
        copyfile(ROOT / data / name, tmp_path / data / name)
    script = """
export CDPATH="$PWD/elsewhere"
python() { : > "$PARTICULA_CHEM_CATALOG"; }
"""
    result = _run_setup(tmp_path, script + replay_setup)
    assert result.returncode == 0, result.stderr
    assert (previous / "daylight.txt").read_text() == "previous run"
    assert not (previous / "oh-targets.json").exists()
    replay = tmp_path / ".artifacts/replay"
    assert (replay / "catalog.sqlite3").is_file()
    for name in names:
        assert (replay / name).read_bytes() == (ROOT / data / name).read_bytes()


@pytest.fixture
def offline_catalog(tmp_path, monkeypatch, replay_setup):
    """Run the guide's local installation with network access disabled."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "db"))

    def offline(*args, **kwargs):
        pytest.fail("offline example requested the network")

    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.setattr(socket.socket, "connect", offline)
    install = replay_setup.split("<<'PY'\n")[1].split("\nPY\n")[0]
    exec(compile(install, str(GUIDE), "exec"), {})  # noqa: S102
    return json.loads(Path("release.json").read_text())["snapshots"]


def test_waccm_python_export(offline_catalog, tmp_path, monkeypatch, capsys):
    """Select from the local manifest, then replay with only the lock."""
    snapshot = offline_catalog["waccm"]
    section = GUIDE.read_text().split("#### Export WACCM offline in Python")[1]
    select, replay = re.findall(
        r"```python\n(.*?)```", section.split("#### ")[0], re.S
    )
    exec(compile(select, str(GUIDE), "exec"), {})  # noqa: S102
    expected = snapshot["id"] + "/NO_O3"
    lock = Path("ozone-loss-python.lock.json")
    selection = json.loads(lock.read_text())
    assert [row["id"] for row in selection["reactions"]] == [expected]
    assert selection["close_oxygen"] is False

    Path("release.json").unlink()
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "absent"))
    capsys.readouterr()
    exec(compile(replay, str(GUIDE), "exec"), {})  # noqa: S102
    source = snapshot["source_snapshot"] + "/NO_O3"
    assert capsys.readouterr().out.strip() == source
    native = json.loads(Path("ozone-loss-python.json").read_text())
    assert [row["id"] for row in native["reactions"]] == [source]


def test_mcm_oxygen_diagnosis(offline_catalog, capsys):
    """Equal oxygen differences leave different options for the reader."""
    section = GUIDE.read_text().split("### Check an MCM oxygen budget")[1]
    code = section.split("```python")[1].split("```")[0]
    scope = {}
    exec(compile(code, str(GUIDE), "exec"), scope)  # noqa: S102
    assert scope["snapshot"] == offline_catalog["mcm-full"]
    output = capsys.readouterr().out
    inspect = scope["inspect_channel"]
    for held, admitted, amount in (("11918", "16373", -1), ("14963", "11", 1)):
        blocked, supported = inspect(held), inspect(admitted)
        for channel in (blocked, supported):
            assert channel["source_atom_delta"] == {"O": -2 * amount}
            assert "atom_residual" in channel["blockers"]
        assert "reservoir_option" not in blocked
        term = supported["reservoir_option"]["declaration"]
        assert term["stoichiometry"] == amount and term["kinetic_order"] == 0
        if admitted == "16373":
            assert f"{held} {blocked['equation']}" in output
            assert f"{admitted} {supported['equation']}" in output
            assert str(term) in output
            assert supported["reservoir_option"]["inputs"] in output


def test_reservoir_example(offline_catalog):
    """Run the guide with the released MCM data and no network access."""
    section = GUIDE.read_text().split("### Account for oxygen from MCM 14")[1]
    code = section.split("```python")[1].split("```")[0]
    scope = {}
    exec(compile(code, str(GUIDE), "exec"), scope)  # noqa: S102
    oxygen = scope["oxygen"]
    assert oxygen["chemistry"]["mol"] == pytest.approx(7.60e-8, rel=5e-4, abs=0)
    assert oxygen["replacement"]["mol"] == -oxygen["chemistry"]["mol"]
    assert oxygen["final"] == oxygen["initial"]

    # Continue with the second radical in a fresh, evolving box.
    follow = section.split("### Choose a radical and ozone source")[1]
    code = follow.split("```python")[1].split("```")[0]
    exec(compile(code, str(GUIDE), "exec"), scope)  # noqa: S102
    assert scope["rid"] == offline_catalog["camx"]["id"] + "/13"
    species = scope["species"]
    assert species["O3"]["chemistry"]["mol"] == pytest.approx(
        -3.00e-9, rel=0.002, abs=0
    )
    produced = species["O2"]["chemistry"]["mol"]
    assert produced == pytest.approx(5.99e-9, rel=0.001, abs=0)
    assert produced == -2 * species["O3"]["chemistry"]["mol"]
    assert species["O2"]["replacement"]["mol"] == 0


def test_peroxy_example(offline_catalog):
    """Replay the 15% OH branch independently of its hydroperoxide sibling."""
    section = GUIDE.read_text().split(
        "### Track oxygen from one MCM peroxy branch"
    )[1]
    code = section.split("```python")[1].split("```")[0]
    scope = {}
    exec(compile(code, str(GUIDE), "exec"), scope)  # noqa: S102
    assert scope["rid"] == offline_catalog["mcm"]["id"] + "/122"
    species = scope["report"]["species"]
    for name in ("O2", "CH3COCH2O", "OH"):
        assert species[name]["chemistry"]["mol"] == pytest.approx(
            1.88367e-10, rel=5e-4, abs=0
        )
    assert species["O2"]["replacement"]["mol"] == 0


def test_nitrate_example(offline_catalog):
    """NO2 controls NO3 decay while the box returns every NO2 molecule."""
    section = GUIDE.read_text().split("### Keep NO2 in the rate for MCM 11")[1]
    code = section.split("```python")[1].split("```")[0]
    scope = {}
    exec(compile(code, str(GUIDE), "exec"), scope)  # noqa: S102
    rid = offline_catalog["mcm"]["id"] + "/11"
    report = scope["report"]
    assert report["channels"][rid]["orders"] == {"gas:NO2": 1, "gas:NO3": 1}
    k = 4.50e-14 * exp(-1260 / 298) * 6.02214076e17
    expected = 0.25 * 1e-7 * (1 - exp(-k * 1e-6 * 600))
    for name, sign in (("NO2", 0), ("NO3", -1), ("NO", 1), ("O2", 1)):
        assert report["species"][name]["chemistry"]["mol"] == pytest.approx(
            sign * expected, rel=1e-7, abs=0
        )


def test_oxygen_uptake_example(offline_catalog):
    """Returned OH fixes the first-order decay rate for this one branch."""
    heading = "### Supply oxygen when OH returns in MCM 16373"
    code = (
        GUIDE.read_text()
        .split(heading)[1]
        .split("```python")[1]
        .split("```")[0]
    )
    scope = {}
    exec(compile(code, str(GUIDE), "exec"), scope)  # noqa: S102
    rid = offline_catalog["mcm-full"]["id"] + "/16373"
    report = scope["report"]
    assert report["channels"][rid]["orders"] == {
        "gas:OH": 1,
        "gas:C5HPALD1": 1,
        "gas:O2": 0,
    }
    k = 5.20e-11 * 0.359 * 6.02214076e17
    extent = 0.25 * 1e-7 * (1 - exp(-k * 1e-9 * 20))
    for name, sign in (
        ("OH", 0),
        ("C5HPALD1", -1),
        ("C4MALOHOOH", 1),
        ("O2", -1),
    ):
        assert report["species"][name]["chemistry"]["mol"] == pytest.approx(
            sign * extent, rel=1e-6, abs=0
        )
    assert scope["oxygen"]["replacement"]["mol"] == pytest.approx(
        extent, rel=1e-6, abs=0
    )


def test_methane_example(offline_catalog):
    """Check that oxygen import offsets the guide's molecular extent."""
    section = GUIDE.read_text().split(
        "### Supply oxygen for WACCM methane oxidation"
    )[1]
    code = section.split("```python")[1].split("```")[0]
    scope = {}
    exec(compile(code, str(GUIDE), "exec"), scope)  # noqa: S102
    oxygen = scope["oxygen"]
    assert oxygen["chemistry"]["mol"] == pytest.approx(
        -9.20e-9, rel=5e-4, abs=0
    )
    assert oxygen["replacement"]["mol"] == -oxygen["chemistry"]["mol"]
    assert oxygen["final"] == oxygen["initial"]


def test_methylperoxy_example(offline_catalog):
    """Equal net reactions keep the source rates, here at 298 K for 2 s."""
    section = GUIDE.read_text().split(
        "### Compare methylperoxy loss in two host models"
    )[1]
    code = section.split("```python")[1].split("```")[0]
    scope = {}
    exec(compile(code, str(GUIDE), "exec"), scope)  # noqa: S102
    for key, a, c in (("waccm", 5e-13, -424), ("e3sm", 9.5e-14, 390)):
        rate = a * exp(c / 298) * 6.02214076e17
        extent = 5e-7 * (1 - 1 / (1 + 2 * rate * 1e-6 * 2))
        assert scope["oxygen"][key] == pytest.approx(-extent, rel=1e-5)


def test_replay(offline_catalog, tmp_path, monkeypatch, capsys):
    """Use the published locks, reject conflicts and compare source extents."""
    snapshots = offline_catalog
    text = GUIDE.read_text()
    section = text.split("## Replay catalog 1.0.0 offline")[1].split(
        "## Write and bind a mechanism"
    )[0]
    _, commands, errors = re.findall(r"```bash\n(.*?)```", section, re.S)
    source = text.split("### Bind and replay a closed gas box")[1]
    Path("inputs.json").write_text(source.split("```json")[1].split("```")[0])
    for line in commands.splitlines()[1:]:
        main(shlex.split(line.replace("$W", snapshots["waccm"]["id"]))[1:])
    code = re.findall(r"```python\n(.*?)```", section, re.S)[-1]
    scope = {}
    exec(compile(code, str(GUIDE), "exec"), scope)  # noqa: S102
    capsys.readouterr()
    for line, reason in zip(
        errors.splitlines(),
        ("close-oxygen", "overlapping", "gas:NO3"),
        strict=True,
    ):
        with pytest.raises(SystemExit) as failure:
            main(shlex.split(line)[1:])
        assert failure.value.code == 2
        assert reason in json.loads(capsys.readouterr().err)["error"]

    # Replay without the original catalog. Work in µmol/m³ and seconds.
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "absent"))
    advance = scope["advance"]
    for lock, inputs, a, activation in (
        ("ozone-loss.lock.json", "box.json", 3e-12, 1500),
        ("oxygen.lock", "inputs.json", 1.4e-12, 1310),
    ):
        result = advance(lock, inputs)
        remaining = 1 / (1 + 60 * a * exp(-activation / 298) * 6.02214076e11)
        assert result == pytest.approx(
            dict(
                NO=remaining, O3=remaining, NO2=1 - remaining, O2=1 - remaining
            ),
            rel=2e-8,
            abs=0,
        )

    def rates(time, extents):
        first, second = extents
        ozone = 1 - first - second
        return (
            6.02214076e11
            * ozone
            * np.array(
                [
                    3e-12 * exp(-1500 / 298) * (1 - first),
                    1.2e-13 * exp(-2450 / 298) * (first - second),
                ]
            )
        )

    reference = solve_ivp(
        rates, (0, 60), [0, 0], method="DOP853", rtol=1e-12, atol=1e-16
    )
    assert reference.success
    first, second = reference.y[:, -1]
    pair = advance("pair.lock", scope["network"])
    assert pair == pytest.approx(
        dict(
            NO=1 - first,
            NO2=first - second,
            NO3=second,
            O2=first + second,
            O3=1 - first - second,
        ),
        rel=2e-8,
        abs=0,
    )
    assert pair["NO"] + pair["NO2"] + pair["NO3"] == pytest.approx(1, abs=1e-12)


def test_soap_yields(monkeypatch):
    """Reconstruct the PAR branching and the different CNSB aging gains."""
    monkeypatch.chdir(ROOT)
    demo = runpy.run_path(
        str(ROOT / "docs/studies/examples/custom-processes/soap_yields.py")
    )
    report = demo["calculate"]()
    for weight, raw, scaled in report["yields"]:
        expected = (1 - weight) * 0.0046 + weight * 0.0023
        assert raw == pytest.approx(expected)
        assert scaled == pytest.approx(1.4 * expected)
    assessment = assess_soap()
    for (loss, gain), factor, scheme in zip(
        report["aging"],
        (1.075, 1),
        ("pmcamx-soap", "pmcamx-soap-alt"),
        strict=True,
    ):
        assert loss == pytest.approx(0.2984995842, abs=1e-7)
        assert gain == pytest.approx(loss * factor)
        # The audit starts with one thousandth of the worked example's dose.
        case = assessment[scheme]
        initial = case["synthetic_input"]["bins"]["CNSB2"]
        assert initial == 0.001
        saved = case["diagnostic"]["bins_ppm"]["CNSB2"]["aging_loss"]
        assert saved == pytest.approx(initial * loss, rel=1e-9, abs=0)


def test_organic_guide(tmp_path, monkeypatch, capsys):
    """Exercise the guide's two SOAP limits and the 30 s lamp update."""
    section = GUIDE.read_text().split("### Inspect organic gas production")[1]
    missing, cold, lamp = re.findall(
        r"```python\n(.*?)```",
        section.split("### Bind and replay a closed gas box")[0],
        re.S,
    )
    monkeypatch.chdir(tmp_path)
    for path in (
        "chemistry_catalog/snapshots.json",
        "chemistry_catalog/pmcamx-soap.jsonl",
        "docs/studies/examples/coupled-populations/radiation/soap_transfer.py",
    ):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / path, path)
    report = Path(".artifacts/replay/soap.json")
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(assess_soap()))
    with pytest.raises(ValueError, match=r"expected exactly \(54, 55, 68,"):
        exec(compile(missing, str(GUIDE), "exec"), {})  # noqa: S102
    values = [float(v) for v in capsys.readouterr().out.split()]
    assert values == pytest.approx([0.001, 0.000298499584], abs=1e-9)
    with pytest.raises(ValueError, match="Recompute saturation and transport"):
        exec(compile(cold, str(GUIDE), "exec"), {})  # noqa: S102
    scope = {}
    exec(compile(lamp, str(GUIDE), "exec"), scope)  # noqa: S102
    assert 0 < scope["updated"] < scope["old"]
    assert scope["updated"] != pytest.approx(scope["old"], rel=1e-9, abs=0)


@pytest.mark.parametrize(
    ("matches", "mismatch", "error"),
    [
        (1, None, None),
        (0, None, "not enough values"),
        (2, None, "too many values"),
        (1, "revision", "different source records"),
        (1, "source_id", "different source records"),
    ],
)
def test_study_lookup(matches, mismatch, error, tmp_path, monkeypatch, capsys):
    """Join one pinned ID and reject ambiguous or inconsistent reports."""
    code = (
        STUDY.read_text().split("python - mcm 7 <<'PY'\n")[1].split("\nPY\n")[0]
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["-", "mcm", "7"])
    manifest = Path("chemistry_catalog/snapshots.json")
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({"mcm": {"id": "fixture"}}))
    record = {"id": "fixture/7", "source_id": "source/7", "revision": "v1"}
    inputs = {"id": record["id"], "dependencies": ["O2"]}
    result = {**record, "integration": "passed"}
    if mismatch:
        result[mismatch] = "other"

    def write_rows(name, rows):
        path = Path(f".artifacts/{name}.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as stream:
            for row in [{"id": "fixture/70"}, *rows]:
                print(json.dumps(row), file=stream)

    write_rows("first/pathways", [inputs])
    write_rows("first/records", [record])
    write_rows("singletons/singletons", [result] * matches)
    snippet = compile(code, str(STUDY), "exec")
    if error:
        with pytest.raises(ValueError, match=error):
            exec(snippet, {})  # noqa: S102
    else:
        exec(snippet, {})  # noqa: S102
        assert json.loads(capsys.readouterr().out) == {
            "inputs": inputs,
            "singleton": result,
        }


def test_ho2_self_example(offline_catalog):
    """Replay both EAM terms and check the reported HO2 loss."""
    section = GUIDE.read_text().split("## Run the E3SM HO2 self-reaction")[1]
    code = section.split("```python")[1].split("```")[0]
    scope = {}
    exec(compile(code, str(GUIDE), "exec"), scope)  # noqa: S102
    channels = scope["report"]["channels"]
    assert len(channels) == 2
    total = sum(row["extent_mol_m3"] for row in channels.values())
    air = 101325 / (1.38065e-17 * 298)
    factor = 1 + 1.4e-21 * 3.8e17 * exp(2200 / 298)
    k = factor * (2.1e-33 * air * exp(920 / 298) + 3e-13 * exp(460 / 298))
    expected = (1e9 - 1e9 / (1 + 2 * k * 1e9 * 100)) / 2
    assert total * 6.02214076e17 == pytest.approx(expected, rel=2e-8)
