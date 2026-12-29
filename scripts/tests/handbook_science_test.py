"""Synthetic checks of the handbook's flux, filter and elastic lidar examples."""

from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

THEORY = Path(__file__).resolve().parents[2] / "docs" / "theory"


def test_canopy_mass_per_ground_area():
    """Compare a still settling column with nonsettling eddy transport."""
    page = (THEORY / "agriculture/canopy-exchange.md").read_text()
    assert r"J=-F+v_s c" in page
    assert r"F-v_s c" in page
    assert r"Q=-\int_0^T S\,dt" in page
    concentration = 10 / 1000  # mg/m³
    storage = (8 - 3) * 2 / 1000  # mg/m²
    for upward_flux, speed in [(0, 0.002), (-0.00002, 0)]:
        downward = -upward_flux + speed * concentration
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
    assert round(5 * 80 / 62) == 6
    assert "−46 ± 6 µg" in page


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
        def oriented(values):
            integral = cumulative_trapezoid(values, height, initial=0)
            return integral[reference] - integral

        adjusted = signal * np.exp(
            2 * (ratio - molecular_ratio) * oriented(molecular)
        )
        boundary = signal[reference] / total[reference]
        return adjusted / (boundary + 2 * ratio * oriented(adjusted))

    for reference in (0, -1):
        # Half a bin at each sharp edge contributes quadrature error.
        np.testing.assert_allclose(retrieve(reference, 50), total, rtol=3e-5)
    assert retrieve(0, 25)[-1] < molecular[-1]
    assert retrieve(-1, 25)[0] > molecular[0]
    assert 0.100 + 0.100 == pytest.approx(0.151 + 0.049)
    assert "0.151" in page and "0.049" in page

    # A 5% high start makes the denominator vanish at exp(-2 ∫SY) = 1/21.
    optical_path = height + 50 / molecular_ratio * molecular_depth
    pole = np.interp(np.log(21) / 2, optical_path, height)
    assert round(pole, 2) == 1.42
    assert f"{pole:.2f} km" in page
