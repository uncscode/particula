"""Synthetic checks of the handbook's flux, filter and elastic lidar examples."""

from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

THEORY = Path(__file__).resolve().parents[2] / "docs" / "theory"


def test_canopy_mass_per_ground_area():
    """Compare a still settling column with nonsettling eddy transport."""
    page = (THEORY / "agriculture/canopy-exchange.md").read_text()
    assert r"J=-F+v_s c" in page
    assert r"F-v_s c" in page
    assert r"Q=-\int_0^T S\,dt" in page
    assert r"0.000020\times86{,}400=1.728" in page
    concentration = 10 / 1000  # mg/m³
    storage = (8 - 3) * 2 / 1000  # mg/m²
    for upward_flux, speed in [(0, 0.002), (-0.00002, 0)]:
        downward = -upward_flux + speed * concentration
        assert downward * 86400 == pytest.approx(1.728)
        delivered = downward * 86400 * 10
        assert delivered == pytest.approx(17.28)
        assert delivered - storage == pytest.approx(17.27)
        duration = 86400 * 10
        source = upward_flux - speed * concentration + storage / duration
        assert -source * duration == pytest.approx(17.27)
    assert "17.28-0.01=17.27" in page
    # Steady air and no settling. Gross capture includes returned particles.
    gross, returned = 30, 10  # ng/m²/s
    turbulent = returned - gross
    assert -turbulent == 20 < gross
    grass = (THEORY / "clouds/dry-deposition.md").read_text()
    assert "dye retained until washing" in grass
    assert "tracer loss before recovery is negligible" in grass


def test_filter_loss_timing():
    """Even identical A and E can hide different original deposits."""
    page = (THEORY / "measurements/mass-closure.md").read_text()

    def observations(salt_at_weighing, water):
        initial = salt_at_weighing + water
        after_first = after_second = 0  # all remaining salt and water leave
        ion_difference = (after_second - 20) * 62 / 80
        return initial - after_first, after_first - after_second, ion_difference

    assert observations(0, 0) == (0, 0, -15.5)
    assert observations(20, 0) == observations(0, 20) == (20, 0, -15.5)
    assert observations(20, 10) == (30, 0, -15.5)
    assert "−15.5 µg of nitrate ion" in page
    assert "30 then 0 µg" in page
    assert 427 - 33 - 392 == 2
    assert round(-36 * 80 / 62) == -46
    assert r"\sqrt{2}\times3.55" in page
    ion_error = np.hypot(3.55, 3.55)
    assert round(ion_error) == 5
    assert round(ion_error * 80 / 62) == 6
    assert "−46 ± 6 µg" in page


def test_preweighing_loss_limits():
    """Salt lost in either drying cannot exceed its total mass decrease."""
    page = (THEORY / "measurements/mass-closure.md").read_text()
    assert r"\max(0,L-D)" in page
    assert "3 and 2 µg" in page
    for first, second, minimum in [
        (0, 0, 20),
        (3, 2, 15),
        (20, 0, 0),
        (30, 0, 0),
    ]:
        # Enumerate all whole-microgram splits between salt and other losses.
        early = [
            20 - a - b
            for a in range(first + 1)
            for b in range(second + 1)
            if a + b <= 20
        ]
        assert (min(early), max(early)) == (minimum, 20)
    # With all water removed, the signed net survives any salt loss split.
    water, deficit = 10, 20
    for early_loss in (0, 5, 20):
        drying = water + (deficit - early_loss)
        assert drying - deficit == water - early_loss
    assert "30-20=10" in page


def test_negative_residual_drying_report():
    """Check one possible history and propagate the shared middle weighing."""
    page = (THEORY / "measurements/mass-closure.md").read_text()
    assert "0 ± 7 µg and 1 ± 7 µg" in page
    masses = np.array([347, 347, 346])
    assert masses[0] - 392 == -45
    assert list(-np.diff(masses)) == [0, 1]
    assert round((392 - masses[-1]) * 62 / 80) == 36
    differences = np.array([[1, -1, 0], [0, 1, -1]])
    covariance = differences @ (5**2 * np.eye(3)) @ differences.T
    assert covariance[0, 1] == -25
    assert covariance.sum() == 50
    salt_error = np.hypot(3.55, 3.55) * 80 / 62
    combined = np.sqrt(salt_error**2 + covariance.sum())
    lower = 36 * 80 / 62 - (masses[0] - masses[-1])
    assert round(lower) == 45 and round(combined) == 10
    assert round(lower - 2 * combined) == 26
    assert "26 µg" in page


def test_nitrate_loss_bounds():
    """Reject excessive losses in salt units before attributing timing."""
    page = (THEORY / "measurements/mass-closure.md").read_text()
    decision = page.split("12. Decide.")[1].split("\n")[0]
    assert "[−92, 0] µg" in decision
    assert "−120 ± 6 µg" in decision
    assert "28 µg" in decision
    assert "−46 ± 6 µg" in decision
    for salt, feasible in [(-120, False), (-46, True), (20, False)]:
        distance = max(-92 - salt, salt, 0)
        assert (distance <= 2 * 6) == feasible


def test_lidar_fitted_column():
    """Keep overlap-corrected bins inside the fitted optical depth."""
    page = (THEORY / "measurements/elastic-lidar.md").read_text()
    closing = page.split("**With a sun photometer**")[1].split("\n- ")[0]
    assert "outside the fitted range" in closing
    assert "that trial’s extinction" in closing
    graph = (THEORY.parent / "images/elastic-lidar/graph.svg").read_text()
    assumption = "clean reference above and a constant ratio assumed"
    assert assumption in graph and assumption in page
    assert ">clean reference, constant S<" in graph
    assert ">effective S = 50 ± 3.5 sr<" in graph
    assert "below full overlap" not in closing
    assert "one average $S$" not in page
    assert "average lidar ratio" not in page.lower()
    assert "clean molecular reference" in closing
    assert "independent calibration" in closing
    assert "constant $S$" in closing
    assert "one compatible extinction profile" in closing
    lowest, top, extinction = 0.60, 2.0, 0.100  # km, km, km⁻¹
    fitted = (top - lowest) * extinction
    assert f"{lowest:.2f} km" in closing
    assert f"0.200-0.060={fitted:.3f}" in closing


def test_lidar_upward_instructions():
    """Both the derivation and the worked example orient two integrals."""
    page = (THEORY / "measurements/elastic-lidar.md").read_text()
    for anchor in ("theory-10.27.2-p9", "theory-10.27.2-p17"):
        paragraph = page.split(f'id="{anchor}"></a>\n')[1].split("\n\n")[0]
        assert "both" in paragraph.lower()
        assert "$Z$" in paragraph and "denominator" in paragraph
        assert "printed limits" in paragraph
        assert "the integral changes sign and is subtracted" not in paragraph


def _fernald(height, molecular, record, reference, start, ratio):
    """Return numerator and denominator separately to detect poles."""
    molecular_ratio = 8 * np.pi / 3

    def oriented(values):
        integral = cumulative_trapezoid(values, height, initial=0)
        return integral[reference] - integral

    adjusted = record * np.exp(
        2 * (ratio - molecular_ratio) * oriented(molecular)
    )
    boundary = record[reference] / start
    return adjusted, boundary + 2 * ratio * oriented(adjusted)


def test_photometer_extrapolation():
    """Refit the same return with two assumptions below the usable bins."""
    page = (THEORY / "measurements/elastic-lidar.md").read_text()
    assert "above the 4 km reference" in page
    assert "between 2 and 4 km also changes" in page
    assert "full profile from the ground to 2 km" in page
    lower, step = 0.60, 0.0001  # km
    height = np.arange(lower, 4, step) + step / 2
    molecular = 0.0132 * np.exp(-height / 8.4) / (8 * np.pi / 3)
    depth = 0.0132 * 8.4 * (1 - np.exp(-height / 8.4))
    layer = height < 2
    record = (molecular + np.where(layer, 0.002, 0)) * np.exp(
        -2 * (depth + 0.1 * np.minimum(height, 2))
    )

    def residual(ratio, fixed, target):
        adjusted, denominator = _fernald(
            height, molecular, record, -1, molecular[-1], ratio
        )
        assert np.all(denominator > 0)
        extinction = ratio * (adjusted / denominator - molecular)
        unseen = 0.060 if fixed else lower * extinction[0]
        return unseen + step * extinction[layer].sum() - target

    for target, extrapolated, fixed in [
        (0.190, 46.69, None),
        (0.200, 50, 50),
        (0.210, 53.43, 54.57),
        (0.212, 54.13, 55.50),
    ]:
        for hold, expected in [(False, extrapolated), (True, fixed)]:
            if expected is None:
                continue
            fitted = brentq(residual, 30, 70, args=(hold, target))
            assert fitted == pytest.approx(expected, abs=0.005)
            if target != 0.200:
                assert f"{fitted:.2f}" in page


def test_fernald_oriented_integrals():
    """Invert an analytic return from both ends of a lofted layer."""
    page = (THEORY / "measurements/elastic-lidar.md").read_text()
    height = np.linspace(0, 4, 40001)  # km
    molecular_ratio = 8 * np.pi / 3
    molecular = 0.0132 * np.exp(-height / 8.4) / molecular_ratio
    molecular_depth = 0.0132 * 8.4 * (1 - np.exp(-height / 8.4))
    extinction = np.where((height >= 1) & (height < 3), 0.1, 0)
    total = molecular + extinction / 50
    depth = molecular_depth + 0.1 * np.clip(height - 1, 0, 2)
    signal = total * np.exp(-2 * depth)

    def retrieve(reference, ratio):
        adjusted, denominator = _fernald(
            height, molecular, signal, reference, total[reference], ratio
        )
        assert np.all(denominator > 0)
        return adjusted / denominator

    for reference in (0, -1):
        # Half a bin at each sharp edge contributes quadrature error.
        np.testing.assert_allclose(retrieve(reference, 50), total, rtol=3e-5)
    assert retrieve(0, 25)[-1] < molecular[-1]
    assert retrieve(-1, 25)[0] > molecular[0]
    # Invert two distinct ratios as one constant fitted to the column.
    ratios = np.where(height < 1, 22, 70)
    layered = molecular + np.where(height < 2, 0.1 / ratios, 0)
    two_way = np.exp(-2 * (molecular_depth + 0.1 * np.minimum(height, 2)))
    step = height[1] - height[0]

    def layer_depths(ratio):
        adjusted, denominator = _fernald(
            height, molecular, layered * two_way, -1, molecular[-1], ratio
        )
        assert np.all(denominator > 0)
        fitted = ratio * (adjusted / denominator - molecular)
        return (
            np.array(
                [
                    fitted[height < 1].sum(),
                    fitted[(height >= 1) & (height < 2)].sum(),
                ]
            )
            * step
        )

    target = 0.100 + 0.100
    effective = brentq(lambda ratio: layer_depths(ratio).sum() - target, 22, 70)
    assert effective == pytest.approx(31.16, abs=0.02)
    lower, upper = layer_depths(effective)
    assert f"{lower:.3f}" in page and f"{upper:.3f}" in page
    assert [lower, upper] == pytest.approx([0.151, 0.049], abs=0.0005)

    # Thick haze ends at 2 km. Locate the first pole before any division.
    haze = molecular + np.where(height < 2, 1 / 50, 0)
    haze_depth = np.minimum(height, 2)
    record = haze * np.exp(-2 * (molecular_depth + haze_depth))
    _, denominator = _fernald(height, molecular, record, 0, 1.05 * haze[0], 50)
    first = np.flatnonzero(denominator <= 0)[0]

    # Independently, the 5% high start fails at exp(-2 ∫SY) = 1/21.
    optical_path = haze_depth + 50 / molecular_ratio * molecular_depth
    pole = np.interp(np.log(21) / 2, optical_path, height)
    assert height[first - 1] < pole <= height[first]
    assert round(pole, 2) == 1.42
    assert f"{pole:.2f} km" in page
