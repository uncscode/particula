"""Fast controls for the analytical study, without running the ensembles."""

import shutil
import subprocess
import sys
from io import StringIO
from itertools import combinations, permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from particula.particles.particle_data_initialization import (
    create_resolved_particle_data,
)
from scripts.super_droplet_study import development as dev
from scripts.super_droplet_study import pairing, protocol
from scripts.super_droplet_study import reference as ref
from scripts.super_droplet_study.audit import audit, verify_inventories
from scripts.super_droplet_study.table import write_table


@pytest.mark.parametrize("law", ref.TARGETS)
def test_continuum_and_overflow(law):
    """Check the zero-time limit and detect loss of the open upper bin."""
    np.testing.assert_allclose(
        ref.verify(law, 0)[0], -np.diff(np.exp(-ref.EDGES)), atol=1e-14
    )
    assert ref.density(law, 0, 0) == 1
    actual = ref.verify(law, ref.TARGETS[law])
    truncated = actual.copy()
    truncated[:, -1] = 0
    assert actual[2, -1] > 0.02
    assert abs(ref.errors(truncated, actual)[2]) > 1
    assert (
        abs(ref.errors(ref.spectrum(law, 2 * ref.TARGETS[law]), actual)[0]) > 1
    )


def test_observer_retains_overflow():
    """Keep all four moments from three members above the last finite edge."""
    box = create_resolved_particle_data(
        masses=np.array([1.0, 27.0]) * (1000 * ref.X0),
        density=1000,
        population=[5, 3],
        volume=1,
        charge=0,
    )
    np.testing.assert_allclose(
        dev.observe(box)[:, -1] * ref.N0,
        [3, 27, 81, 2187],
        rtol=2e-15,
        atol=0,
    )


def test_split_same_inventory():
    """Compare integer group totals, not just the number of occupied slots."""
    reference = dev.initial(512)
    for n in (2048, 4096):
        box = dev.initial(n)
        np.testing.assert_array_equal(
            box.population.reshape(512, -1).sum(axis=1), reference.population[0]
        )
        np.testing.assert_array_equal(
            box.masses.ravel(), np.repeat(reference.masses.ravel(), n // 512)
        )
        np.testing.assert_allclose(
            dev.observe(box), dev.observe(reference), rtol=2e-14, atol=0
        )
    with pytest.raises(ValueError):
        dev.initial(513)


class _Match(np.random.Generator):
    """Select one exact matching and force positive tickets to succeed."""

    order = (0, 1, 2)

    def permutation(self, values):
        return values[list(self.order)]

    def random(self, size):
        return np.zeros(size)


def _expanded(box, law):
    """Count every physical unordered pair directly, including siblings."""
    w = box.population[0].astype(int)
    y = box.masses[0, :, 0] / (1000 * ref.X0)
    within = cross = 0
    for i, j in combinations(np.repeat(np.arange(len(w)), w), 2):
        kernel = 1 if law == "constant" else y[i] + y[j]
        if i == j:
            within += kernel
        else:
            cross += kernel
    assert dev.omitted(law, w, y) == pytest.approx(within / (within + cross))
    return cross


@pytest.mark.parametrize("law", ref.TARGETS)
def test_frozen_loss_and_hidden_pairs(law):
    """Integrate the native pass over every ordering, then audit a split."""
    rng = _Match(np.random.PCG64(11))
    box = create_resolved_particle_data(
        masses=np.array([1, 2, 4]) * 1000 * ref.X0,
        density=1000,
        population=[6, 6, 3],
        volume=1,
        charge=0,
    )
    expected = _expanded(box, law) * 0.001
    losses = []
    for order in permutations(range(3)):
        rng.order = order
        result = dev.propose(box, rng, law, 0.001 / ref.K, 1)
        d = result.diagnostics
        losses.append(d.max_probability * d.represented_loss)
        if order[:2] == (0, 1):
            np.testing.assert_array_equal(
                result.particle.population, [[3, 3, 3]]
            )
            _expanded(result.particle, law)
    assert np.mean(losses) == pytest.approx(expected, rel=1e-14, abs=0)
    assert dev.omitted(law, np.array([7]), np.array([1])) == 1
    assert dev.omitted(law, np.array([1]), np.array([1])) is None


def test_seven_three():
    """The frozen finite rate includes 24 partners hidden inside slots."""
    box = create_resolved_particle_data(
        masses=[1e-12, 2e-12],
        density=1000,
        population=[7, 3],
        volume=1,
        charge=0,
    )
    rng = _Match(np.random.PCG64(11))
    rng.order = (0, 1)
    d = dev.propose(box, rng, "constant", 0.01 / ref.K, 1).diagnostics
    assert d.max_probability == pytest.approx(0.07)
    assert d.max_probability * d.represented_loss == pytest.approx(0.21)
    assert _expanded(box, "constant") == 21
    assert dev.omitted("constant", box.population[0], None) == pytest.approx(
        24 / 45
    )
    with pytest.raises(ValueError, match="ticket spacing"):
        dev.propose(box, rng, "constant", 1e-20 / ref.K, 1)


def test_work_cap(monkeypatch):
    """Keep a completed pass on cap exhaustion, without replaying collisions."""

    def identity(box, *_):
        diagnostics = SimpleNamespace(
            members=ref.N0,
            represented_loss=0,
            deficit=0,
            splits=0,
            probability_bound=0.0,
        )
        return SimpleNamespace(particle=box, diagnostics=diagnostics)

    monkeypatch.setattr(dev, "propose", identity)
    monkeypatch.setattr(dev, "MAX_PASSES", 1)
    start = dev.initial(512)
    row = dev.trajectory(start, 0, "constant", 2, 1)
    assert row["failure"] == "work cap" and row["done"] == 1
    good = dev.trajectory(start, 1, "constant", 1, 1)
    summary, errors = dev.summarize([row, good], None)
    assert errors is None and "mean_bins" not in summary


def test_composition_swap():
    """Bulk checks miss a full species CDF error at the small radius."""
    mass = np.array([[1, 0], [1, 0], [0, 2]]) * 1e-18

    def box(values):
        return create_resolved_particle_data(
            masses=values,
            density=[1000, 1000],
            population=[1, 1, 1],
            charge=[0, 0, 0],
            volume=1,
        )

    first, second = box(mass), box(mass[:, ::-1])
    for field in ("radii", "population", "charge", "species_mass_inventory"):
        np.testing.assert_array_equal(
            getattr(first, field), getattr(second, field)
        )

    def profile(particle):
        masses = particle.masses[0] * particle.population[0, :, None]
        return masses[particle.radii[0] <= 64e-9].sum(axis=0) / masses.sum(
            axis=0
        )

    np.testing.assert_array_equal(abs(profile(first) - profile(second)), [1, 1])


def test_reserved_design_limits():
    """Exercise planning only, without producing a qualification stream."""
    cells = list(protocol.cells())
    assert len(set(cells)) == len(cells) == 60
    assert protocol.sample_size(0) == 128
    assert protocol.sample_size(4) == 1024
    with pytest.raises(ValueError, match="inconclusive"):
        protocol.sample_size(4.01)


def _band(samples):
    mean = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    return dict(mean=mean, se=se, worst=float(np.max(abs(mean) + 2 * se)))


def _evidence(offsets):
    """Vary all endpoint columns without drawing tickets or resampling."""
    cells, rows = [], []
    references = {law: ref.verify(law, t) for law, t in ref.TARGETS.items()}
    blocks = {}
    for index, (law, slots, ceiling, steps) in enumerate(dev.designs()):
        design = dict(
            law=law,
            slots=slots,
            ceiling=ceiling,
            steps=steps,
            h=ref.TARGETS[law] / ref.CLOCK / steps,
        )
        reference = references[law]
        bins = np.repeat(reference[None], len(dev.SEEDS), axis=0)
        noise = np.linspace(-1, 1, len(dev.SEEDS)) * steps / 1e6
        bins[:, :, 0] += noise[:, None]
        bins[:, 2, -1] -= noise
        bins[:, 0] *= 1 + offsets.get(index, 0) / 100
        samples = np.stack([ref.errors(b, reference) for b in bins])
        blocks[law, slots, ceiling, steps] = samples
        cells.append(
            dict(
                **design,
                passes=steps * len(dev.SEEDS),
                failures={},
                max_bound=ceiling,
                omitted=0.01,
                absolute=_band(samples),
                mean_bins=bins.mean(axis=0),
                min_effective=slots,
                drift=0,
            )
        )
        for seed, b in zip(dev.SEEDS, bins, strict=True):
            rows.append(
                dict(
                    **design,
                    seed=seed,
                    done=steps,
                    bins=b,
                    peak_drift=0,
                    max_bound=ceiling,
                    omitted=0.01,
                    effective=slots,
                )
            )
    for cell, (key, samples) in zip(cells, blocks.items(), strict=True):
        finest = max(k for k in blocks if k[:3] == key[:3])
        if key != finest:
            cell["time"] = _band(samples - blocks[finest])
    return dict(
        cells=cells, critical=2.0, selected=1.0, reference=references
    ), rows


@pytest.fixture
def evidence():
    """A passing synthetic archive, complete down to individual seeds."""
    return _evidence({})


def test_complete_decision(evidence):
    """Check the largest passing ceiling and the case with no survivor."""
    report, rows = evidence
    assert sum("time" in c for c in report["cells"]) == 24
    audit(report, reversed(rows))
    # Each absolute band passes, but their paired difference is 1.5%.
    report, rows = _evidence({12: 0.75, 15: -0.75})
    with pytest.raises(ValueError, match="selection"):
        audit(report, rows)
    report["selected"] = 0.5
    audit(report, rows)
    report, rows = _evidence({i: 1.25 for i in (0, 4, 8, 12)})
    report["selected"] = None
    audit(report, rows)


def test_final_pass_rejection(evidence):
    """Only the inventory check can fail after the final pass is counted."""
    report, rows = evidence
    cell = report["cells"][15]
    failed = rows[15 * len(dev.SEEDS)]
    failed["failure"] = "inventory or deficit"
    failed["peak_drift"] = cell["drift"] = 0.001
    failed.pop("bins")
    cell["failures"] = {"inventory or deficit": 1}
    for name in ("mean_bins", "min_effective", "omitted", "absolute"):
        cell.pop(name)
    for other in report["cells"][12:15]:
        other.pop("time")
    with pytest.raises(ValueError, match="selection"):
        audit(report, rows)
    report["selected"] = 0.5
    output = StringIO()
    write_table(report, rows, output)
    fields = output.getvalue().splitlines()[16].split(",")
    assert fields[6] == "1" and fields[8:] == [""] * 9
    cell["max_bound"] = 0.5
    with pytest.raises(ValueError, match="max_bound"):
        audit(report, rows)
    cell["max_bound"] = 1.0
    failed["peak_drift"] = cell["drift"] = 0.0
    failed["failure"] = "work cap"
    cell["failures"] = {"work cap": 1}
    with pytest.raises(ValueError, match="failure position"):
        audit(report, rows)


def test_success_requires_conservation_throughout(evidence):
    """A matching summary cannot excuse excessive drift on an earlier pass."""
    report, rows = evidence
    cell = report["cells"][0]
    rows[0]["peak_drift"] = cell["drift"] = 2e-12
    audit(report, rows)
    rows[0]["peak_drift"] = cell["drift"] = np.nextafter(2e-12, np.inf)
    with pytest.raises(ValueError, match="peak drift"):
        audit(report, rows)


def test_copied_seed_bins(evidence):
    """Duplicated spectra invalidate a cohort even with unique seed IDs."""
    report, rows = evidence
    assert [r["seed"] for r in rows[:2]] == [121600, 121601]
    rows[0]["bins"] = rows[1]["bins"].copy()
    with pytest.raises(ValueError, match="mean_bins"):
        audit(report, rows)
    # Updating the bin summary alone must still leave the stale band invalid.
    report["cells"][0]["mean_bins"] = np.mean(
        [r["bins"] for r in rows[: len(dev.SEEDS)]], axis=0
    )
    with pytest.raises(ValueError, match="absolute mean"):
        audit(report, rows)


def test_mispaired_rows(evidence):
    """Swapping two outcomes keeps marginal bands but changes paired SEs."""
    report, rows = evidence
    rows[0]["bins"], rows[1]["bins"] = rows[1]["bins"], rows[0]["bins"]
    with pytest.raises(ValueError, match="time SE"):
        audit(report, rows)


@pytest.mark.parametrize("name", ["absolute", "time"])
@pytest.mark.parametrize("field", ["mean", "se"])
def test_stale_interval(evidence, name, field):
    """Rewriting the worst endpoint cannot hide a stale mean or SE."""
    report, rows = evidence
    band = report["cells"][0][name]
    band[field][0] += 0.01
    band["worst"] = float(np.max(abs(band["mean"]) + 2 * band["se"]))
    with pytest.raises(ValueError, match=f"inconsistent {name}"):
        audit(report, rows)


@pytest.mark.parametrize("field", ["omitted", "max_bound", "reference"])
def test_stale_diagnostics(evidence, field):
    """Compare the table diagnostics and both independent reference inputs."""
    report, rows = evidence
    if field == "reference":
        report["reference"]["golovin"][2, -1] += 0.01
    else:
        report["cells"][0][field] /= 2
    with pytest.raises(ValueError, match=field):
        audit(report, rows)


@pytest.mark.parametrize(
    "field", ["peak_drift", "effective", "omitted", "max_bound"]
)
def test_nonfinite_diagnostic(evidence, field):
    """A minimum or maximum over seeds can conceal a nonfinite value."""
    report, rows = evidence
    rows[1][field] = float("nan")
    with pytest.raises(ValueError, match="invalid"):
        audit(report, rows)


@pytest.mark.parametrize(
    "bad", [np.zeros((4, 8)), np.full((4, 9), np.nan), -np.ones((4, 9))]
)
def test_malformed_bins(evidence, bad):
    """Malformed trajectory spectra cannot participate in a decision."""
    report, rows = evidence
    rows[0]["bins"] = bad
    with pytest.raises(ValueError, match="trajectory bins"):
        audit(report, rows)


@pytest.mark.parametrize("name", ["absolute", "time"])
def test_missing_band_blocks_table(evidence, name):
    """A missing contrast must stop output even for a nonwinning ceiling."""
    report, rows = evidence
    del report["cells"][0][name]
    output = StringIO()
    with pytest.raises(ValueError, match=f"missing {name}"):
        write_table(report, rows, output)
    assert output.getvalue() == ""


@pytest.mark.parametrize("fault", ["summary", "se", "unexpected", "partial"])
def test_inconsistent_evidence(evidence, fault):
    """Reject stale summaries, truncated samples and malformed bands."""
    report, rows = evidence
    cell = report["cells"][0]
    if fault == "summary":
        cell["absolute"]["worst"] = 0
    elif fault == "se":
        cell["time"]["se"][2] = float("nan")
    elif fault == "unexpected":
        report["cells"][3]["time"] = cell["absolute"]
    else:
        rows[0]["done"] -= 1
    with pytest.raises(ValueError):
        audit(report, rows)


@pytest.mark.parametrize("kind", ["design", "seed"])
@pytest.mark.parametrize("duplicate", [True, False])
def test_incomplete_grid(evidence, kind, duplicate):
    """Check identities, including replacement by a duplicate at fixed size."""
    report, rows = evidence
    items = rows if kind == "seed" else report["cells"]
    items.pop()
    if duplicate:
        items.append(items[-1])
    with pytest.raises(ValueError, match=kind):
        audit(report, rows)


@pytest.mark.parametrize("name", ["absolute", "time"])
def test_constant_columns(evidence, name, monkeypatch):
    """Catch repeated 0.1 before centering, despite positive reported SE."""
    report, rows = evidence
    if name == "absolute":
        monkeypatch.setattr(ref, "errors", lambda *_: np.full(20, 0.1))
    else:
        # Pair the first level with its finest copy, giving exact zero.
        for field in ("mean_bins", "absolute"):
            report["cells"][0][field] = report["cells"][3][field]
        for i in range(len(dev.SEEDS)):
            rows[i]["bins"] = rows[3 * len(dev.SEEDS) + i]["bins"]
    with pytest.raises(ValueError, match=f"constant {name}"):
        audit(report, rows)


@pytest.mark.parametrize("phase", ["pilot", "score"])
def test_pairing_coordinates(phase):
    """Check symbolic identities without creating any streams."""
    cell = ("binary", 10000, 128, "tail")
    base = pairing.coordinates(phase, cell, 0)
    for variant in (
        ("binary", 10000, 512, "tail"),
        ("binary", 10000, 128, "skew"),
    ):
        other = pairing.coordinates(phase, variant, 0)
        assert [k for k in base if base[k] != other[k]] == ["proposal"]
    assert len(set(base.values())) == 5
    another = pairing.coordinates(phase, cell, 1)
    assert [k for k in base if base[k] == another[k]] == ["bootstrap"]
    for variant in (
        ("broad", 10000, 128, "tail"),
        ("binary", 100000, 128, "tail"),
    ):
        other = pairing.coordinates(phase, variant, 0)
        assert set(base.values()).isdisjoint(other.values())
    other = pairing.coordinates(
        "score" if phase == "pilot" else "pilot", cell, 0
    )
    assert set(base.values()).isdisjoint(other.values())
    with pytest.raises(ValueError, match="replicate"):
        pairing.coordinates(phase, cell, 32 if phase == "pilot" else 1024)


def test_inventory_mismatch(monkeypatch, tmp_path):
    """A change in the initialized arrays stops replay before collisions."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dev, "inventory", lambda _: "0" * 64)
    with pytest.raises(ValueError, match="inventory mismatch for 512"):
        verify_inventories()


REPLAY_STAGES = [
    "manifest",
    "inputs",
    "runtime",
    "pytest",
    "inventories",
    "worker",
    "audit",
    "diff",
]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux replay")
@pytest.mark.parametrize("stop", REPLAY_STAGES)
def test_replay_stops_at_failure(tmp_path, stop):
    """Run the published subshell with no interpreter or study on PATH."""
    page = (
        Path(__file__).resolve().parents[2]
        / "docs/studies/validation/coagulation/native-sampling/super-droplet.md"
    )
    code = page.read_text().split("```bash\n", 1)[1].split("```", 1)[0]
    for name in ("mkdir", "mktemp"):
        (tmp_path / name).symlink_to(shutil.which(name))
    # The mock worker fails as if exclusive creation failed. No test path
    # can dispatch a Python process, even if the example later changes.
    mocks = r"""
record() {
  echo "$1" >> calls
  [[ "$1" != "$stop" ]] || return 42
}
sha256sum() {
  if [[ "$2" = '-' ]]; then
    read -r manifest_line
    record manifest
  else
    record inputs
  fi
}
git() {
  [[ "$1" = diff && "$2" = --exit-code && "$3" = 83c5b5898062ad429fc71856d9c76a292b0f751b ]] || return 8
  record runtime
}
python() {
  if [[ "$2" = pytest ]]; then
    [[ "$*" == *--no-cov* ]] || return 3
    record pytest
  elif [[ "$3" = scripts.super_droplet_study.audit ]]; then
    record inventories
  else
    [[ "$2" = scripts.super_droplet_study.table && "$3" = "$out/results.json" ]] || return 4
    record audit
  fi
}
timeout() {
  [[ "$1" = --signal=KILL && "$2" = 1800s && "$6" = scripts.super_droplet_study.development ]] || return 5
  [[ "$7" = "$out" && -d "$out" && ! -e "$out/results.json" ]] || return 6
  [[ "$(ulimit -v)" = 2097152 && "$(ulimit -f)" = 349525 ]] || return 7
  record worker
}
diff() { record diff; }
"""
    result = subprocess.run(  # noqa: S603 -- fixed Bash, isolated command stubs
        [shutil.which("bash"), "-c", mocks + code],
        env={"PATH": str(tmp_path), "stop": stop},
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 42
    assert (tmp_path / "calls").read_text().splitlines() == REPLAY_STAGES[
        : REPLAY_STAGES.index(stop) + 1
    ]


def test_all_rejected_table(evidence):
    """No confidence multiplier exists if every cohort was rejected."""
    report, rows = evidence
    report["critical"] = None
    with pytest.raises(ValueError, match="confidence multiplier"):
        audit(report, rows)
    report["selected"] = None
    for cell in report["cells"]:
        cell.update(
            failures={"work cap": len(dev.SEEDS)}, passes=0, max_bound=0.0
        )
        for name in (
            "absolute",
            "time",
            "omitted",
            "mean_bins",
            "min_effective",
        ):
            cell.pop(name, None)
    for row in rows:
        row.update(failure="work cap", done=0, max_bound=0.0)
        row.pop("bins")
        row.pop("omitted", None)
    output = StringIO()
    write_table(report, rows, output)
    rejected = output.getvalue().splitlines()[1:]
    assert len(rejected) == 36
    for line in rejected:
        fields = line.split(",")
        assert int(fields[6]) == len(dev.SEEDS)
        assert fields[8:] == [""] * 9
    report["critical"] = 1.0
    with pytest.raises(ValueError, match="confidence multiplier"):
        audit(report, rows)
