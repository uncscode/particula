"""Selection controls for ion coefficients and bounded alternatives."""

import numpy as np
import pytest
from particula import citations, particles
from particula.dynamics.ions.attachment import attachment_coefficient
from particula.dynamics.ions.attachment_table import centered_attachment_tables
from particula.dynamics.ions.mobility_attachment import (
    get_ion_attachment_coefficient_via_mobility as mobility,
)
from particula.util.lf2013_coagulation import lf2013_coag_full


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("policy", ["lower", "upper"])
def test_returned_fit_and_bound(polarity, policy):
    """The row minimum counts, the next float below it is only a bound."""
    with citations.collect() as setup:
        row = centered_attachment_tables()[int(polarity > 0), 100 + polarity]
    assert not setup.cite().snapshots()
    low, high = row[-2:]
    omitted = np.nextafter(low, 0)
    with citations.collect() as bounds:
        value = attachment_coefficient(
            omitted, polarity, polarity, omitted=policy
        )
    assert value == (0 if policy == "lower" else 1e-15)
    assert "LopezYglesias2013Flux" not in bounds.cite().data()["works"]
    radii = [omitted, low, high]
    expected = attachment_coefficient(radii, polarity, polarity, omitted=policy)
    with citations.collect() as mixed:
        actual = attachment_coefficient(
            radii, polarity, polarity, omitted=policy
        )
    np.testing.assert_array_equal(actual, expected)
    assert "LopezYglesias2013Flux" in mixed.cite().data()["works"]
    assert set(mixed.cite().snapshots()[0].data()["observed"]) == {
        "ion.attachment.bound",
        "ion.attachment.lf2013.centered",
    }


def test_rejection_and_empty_calls():
    """An invalid row rejects the entire array, including valid lanes."""
    with citations.collect() as run:
        with pytest.raises(ValueError, match="omitted"):
            attachment_coefficient([50e-9, 1.5e-9], 1, 1)
        attachment_coefficient([], 0, 1)
        lf2013_coag_full(radius_vals=20e-6, charge_vals=[0])
    assert not run.cite().snapshots()


@pytest.mark.parametrize(
    "ion, particle, t, p",
    [
        ("air", "conductive", 298.15, 101325),
        ("water", "conductive", 298.15, 101325),
        ("air", "conductive", 218.15, 4480),
        ("water", "conductive", 218.15, 4480),
        ("air", "polystyrene", 298.15, 101325),
    ],
)
def test_legacy_flux_tables(ion, particle, t, p):
    """Qualify selected coefficients from each legacy table pair."""
    with citations.collect() as run:
        rates = lf2013_coag_full(ion, particle, t, p, [0], 1e-6)
    assert np.all(np.isfinite(rates))
    assert run.cite().snapshots()[0].data()["observed"] == [
        "ion.attachment.lf2013.raw"
    ]
    assert "LopezYglesias2013Flux" in run.cite().data()["works"]


def test_mobility_selection():
    """A cutoff discards the fitted kernel and gas transport calculation."""
    inputs = (50e-9, 5e-19, 0, 298.15, 101325, 2e-25, 1.4e-4, 1)
    expected = mobility(*inputs)
    with citations.collect() as run:
        assert mobility(*inputs) == expected
    report = run.cite()
    assert "LopezYglesias2013Flux" not in report.data()["works"]
    assert "Stow2017Mobility" in report.data()["works"]
    assert {
        "gas.mean_free_path",
        "gas.viscosity.sutherland.numpy",
        "particle.coulomb.continuum",
        "coagulation.charged.hard_sphere",
    } <= set(report.snapshots()[0].data()["observed"])
    with citations.collect() as cutoff:
        assert mobility(1e-9, 1e-23, 10, *inputs[3:]) == 0
    assert set(cutoff.cite().snapshots()[0].data()["observed"]) == {
        "particle.coulomb.potential",
        "particle.coulomb.kinetic",
        "coagulation.charged.cutoff",
    }


def test_failed_mobility_does_not_leak_slip(monkeypatch):
    """A late failure cannot publish the previously computed slip factor."""

    def fail(_):
        raise ValueError("after slip")

    monkeypatch.setattr(particles, "get_coulomb_kinetic_limit", fail)
    with citations.collect() as run:
        with pytest.raises(ValueError, match="after slip"):
            mobility(50e-9, 5e-19, 0, 298.15, 101325, 2e-25, 1.4e-4, 1)
    assert not run.cite().snapshots()


def test_legacy_polystyrene_requires_both_reference_conditions():
    """Keep the legacy result, but exclude a single mismatched condition."""
    with citations.collect() as run:
        rates = lf2013_coag_full("air", "polystyrene", 298.15, 4480, [0], 1e-6)
    assert np.all(np.isfinite(rates))
    assert not run.cite().snapshots()


def test_export_selected_rates(tmp_path):
    """Both ion models can share a classic BibTeX bibliography."""
    with citations.collect() as run:
        attachment_coefficient(50e-9, 0, 1)
        mobility(50e-9, 5e-19, 0, 298.15, 101325, 2e-25, 1.4e-4, 1)
    path = tmp_path / "rates.bib"
    run.cite().export(path, format="bibtex")
    text = path.read_text(encoding="ascii")
    assert "LopezYglesias2013Flux" in text
    assert "Stow2017Mobility" in text


def test_legacy_non_native_inputs():
    """Overloaded dispatch, charge offsets or radii cannot prove fit use."""

    class Label(str):
        pass

    class Radius(np.ndarray):
        pass

    class Charge(int):
        pass

    with citations.collect() as run:
        lf2013_coag_full(Label("air"), charge_vals=[0], radius_vals=1e-6)
        lf2013_coag_full(charge_vals=[Charge(0)], radius_vals=1e-6)
        lf2013_coag_full(
            charge_vals=[0], radius_vals=np.array([1e-6]).view(Radius)
        )
    assert not run.cite().snapshots()


def test_legacy_charge_offset_overflow():
    """The +100 offset for charge 50 fits in int16 but wraps in int8."""
    with citations.collect() as wrapped:
        rates = lf2013_coag_full(
            charge_vals=np.array([50], dtype=np.int8), radius_vals=1e-6
        )
    assert np.all(np.isfinite(rates))
    assert not wrapped.cite().snapshots()

    with citations.collect() as valid:
        lf2013_coag_full(
            charge_vals=np.array([50], dtype=np.int16), radius_vals=1e-6
        )
    assert valid.cite().snapshots()[0].data()["observed"] == [
        "ion.attachment.lf2013.raw"
    ]


def test_mobility_unsafe_arithmetic():
    """Withhold evidence for Boolean sums and integer wraparound."""
    with citations.collect() as run:
        for charge in (np.uint8(2), np.int8(-128), np.array([])):
            mobility(1e-9, 1e-23, charge, 298.15, 101325, 2e-25, 1.4e-4, 1)
        flags = np.ones(1, dtype=bool)
        mobility(flags, 5e-19, 0, 298.15, 101325, 2e-25, 1.4e-4, 1, flags)
        mobility(1e-9, flags, 0, 298.15, 101325, flags, 1.4e-4, 1)
        large, small = np.uint8(200), np.uint8(100)
        mobility(large, 1e-23, 0, 298.15, 101325, 2e-25, 1.4e-4, 1, small)
        mobility(1e-9, large, 0, 298.15, 101325, small, 1.4e-4, 1)
    assert not run.cite().snapshots()


def test_mobility_mixed_cutoff_and_replaced_law(monkeypatch):
    """A mixed result uses both branches only under native transport."""
    args = (1e-9, 1e-23, np.array([10, 0]), 298.15, 101325, 2e-25, 1.4e-4, 1)
    with citations.collect() as run:
        guarded, retained = mobility(*args)
    assert guarded == 0 < retained
    assert {
        "coagulation.charged.cutoff",
        "ion.attachment.mobility.numpy",
    } <= set(run.cite().snapshots()[0].data()["observed"])
    original = particles.get_cunningham_slip_correction
    monkeypatch.setattr(
        particles, "get_cunningham_slip_correction", lambda kn: original(kn)
    )
    with citations.collect() as replaced:
        np.testing.assert_array_equal(mobility(*args), [guarded, retained])
    assert not replaced.cite().snapshots()
