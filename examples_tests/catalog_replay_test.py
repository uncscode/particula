"""Check the catalog guide from the offline selection through CPU endpoints."""

import json
import re
import runpy
import shlex
import socket
from math import exp
from pathlib import Path

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog.cli import main
from scipy.integrate import solve_ivp
from scripts.assess_chemical_catalog import assess_soap

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/guide/processes/gas-chemistry.md"


def test_replay(tmp_path, monkeypatch, capsys):
    """Use the published locks, reject conflicts and compare source extents."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "db"))

    def offline(*args, **kwargs):
        pytest.fail("offline example requested the network")

    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.setattr(socket.socket, "connect", offline)
    text = GUIDE.read_text()
    section = text.split("## Replay catalog 1.0.0 offline")[1].split(
        "## Write and bind a mechanism"
    )[0]
    setup, commands, errors = re.findall(r"```bash\n(.*?)```", section, re.S)
    install = setup.split("<<'PY'\n")[1].split("\nPY\n")[0]
    exec(compile(install, str(GUIDE), "exec"), {})  # noqa: S102
    snapshots = json.loads(Path("release.json").read_text())["snapshots"]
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
