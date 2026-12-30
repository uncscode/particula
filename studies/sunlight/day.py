"""Replay the original optical fixture at the frozen KLAM clock."""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import pairwise
from math import cos, radians
from pathlib import Path

import numpy as np
from particula.optics.column import SpectralColumn
from particula.optics.radiative_transfer import solve_shortwave
from particula.optics.solar import SolarInput, solar_position
from particula.optics.surface import lambertian_surface
from scipy.optimize import brentq
from studies.sunlight.spectral import Quadrature, Spectrum, integrate, load_case

OPTICS_SHA256 = (
    "0e1c42f7246e686e75a9e6cbcda27e159058ab2b0b8099b48ea6ee185384ccd3"
)


@dataclass(frozen=True)
class Settings:
    """Independent refinement settings and optional boundary controls."""

    cadence_s: float = 75
    streams: int = 8
    layers: int = 8
    subdivisions: int = 4
    aerosol: bool = False
    cutoff_deg: int = 0

    def __post_init__(self):
        """Limit runs to the frozen levels and one extra refinement."""
        if type(self.cadence_s) not in (int, float) or self.cadence_s not in (
            300,
            150,
            75,
            37.5,
        ):
            raise ValueError("unsupported cadence")
        for value, levels in (
            (self.streams, (2, 4, 8, 16)),
            (self.layers, (2, 4, 8, 16)),
            (self.subdivisions, (1, 2, 4, 8)),
            (self.cutoff_deg, (0, 1, 5)),
        ):
            if type(value) is not int or value not in levels:
                raise ValueError("unsupported optical resolution or cutoff")
        if type(self.aerosol) is not bool:
            raise ValueError("expected aerosol flag")


def _inputs(case, settings):
    """Construct the common quadrature and integrate linear layer profiles."""
    raw = Path(__file__).with_name("optics-v1.md").read_bytes()
    if sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != OPTICS_SHA256:
        raise ValueError("optical fixture changed")
    n = settings.subdivisions
    cells = tuple(
        Quadrature(
            a,
            b,
            tuple(a + (i + 0.5) * (b - a) / n for i in range(n)),
            ((b - a) * 1e-9 / n,) * n,
        )
        for a, b in pairwise(case["fixture"]["vacuum_edges_nm"])
    )
    nm = np.array([node for cell in cells for node in cell.nodes_nm])
    x = (nm - 350) / 6
    z = np.linspace(1, 0, settings.layers + 1)
    mid = (z[:-1] + z[1:])[:, None] / 2
    gas = (0.18 + 0.06 * x) * (1.5 - mid) / settings.layers
    scattering = (0.12 - 0.04 * x) * (0.5 + mid) / settings.layers
    overlap = -np.diff(np.minimum(z, 0.25))[:, None]
    extra = settings.aerosol * 4 * overlap * 0.16 * (1 - x / 2)
    depth = gas + scattering + extra
    wave = nm * 1e-9
    ground = case["ground_m_asl"]
    column = SpectralColumn(
        wave,
        ground + (120000 - ground) * z,
        depth,
        (scattering + 0.75 * extra) / depth,
        np.ones((*depth.shape, 1)),
        sources=("original synthetic optics v1",),
    )
    surface = lambertian_surface(
        wave, 0.1, source="original synthetic optics v1"
    )
    return cells, column, surface, 1e8 * (1 + x**2)


def _solve(inputs, streams, mu, distance):
    cells, column, surface, beam = inputs
    sun = SolarInput(
        column.wavelength_m,
        mu,
        beam / distance**2 if mu > 0 else 0,
        0,
        [w for cell in cells for w in cell.weights_m],
        source="original synthetic optics v1",
    )
    return solve_shortwave(column, sun, surface, streams=streams, delta_m=False)


def _clock(case, settings):
    """Locate the two center crossings and southward meridian passage."""
    origin = datetime.fromisoformat(case["utc"][0])

    def position(t):
        return solar_position(
            case["latitude_deg_north"],
            case["longitude_deg_east"],
            origin + timedelta(seconds=float(t)),
        )

    def crossings(angle):
        def difference(t):
            return 90 - position(t).zenith_deg - angle

        return (brentq(difference, 0, 43200), brentq(difference, 43200, 86400))

    rise, setting = crossings(0)
    transit = brentq(lambda t: position(t).azimuth_deg - 180, rise, setting)
    step = settings.cadence_s
    times = {i * step for i in range(int(86400 / step) + 1)}
    times.add(transit)
    for event in (rise, setting):
        times.update(event + i for i in range(-300, 301, 10))
    start, end = rise, setting
    if settings.cutoff_deg:
        start, end = crossings(settings.cutoff_deg)
        times.update((start, start + 1, end - 1, end))
    events = dict(
        rise=rise, transit=transit, setting=setting, start=start, end=end
    )
    return events, tuple(sorted(times)), position


DEFAULT = Settings()


def run_day(settings: Settings = DEFAULT) -> dict:
    """Return JSON-ready spectra, diagnostics and a SUN-02 light history.

    All times are SI seconds since case midnight. Ground flux is 4π
    spectral actinic flux per vacuum metre in W m⁻² m⁻¹. Closure is
    the largest absolute spectral irradiance imbalance in those units.

    Raises:
        ValueError: Invalid settings, changed case or optical fixture,
            failed spectral energy balance or invalid spectrum or history.
    """
    if type(settings) is not Settings:
        raise ValueError("expected frozen day settings")
    case = load_case()
    inputs = _inputs(case, settings)
    cells, column, _, beam = inputs
    events, times, position = _clock(case, settings)
    rows = []
    geometry = []
    closure = 0.0
    minimum = np.inf
    for t in times:
        pos = position(t)
        geometry.append((pos.zenith_deg, pos.azimuth_deg, pos.distance_au))
        if not events["start"] < t < events["end"]:
            rows.append((0.0,) * beam.size)
            continue
        mu = cos(radians(pos.zenith_deg))
        result = _solve(inputs, settings.streams, mu, pos.distance_au)
        down = result.direct_down[-1] + result.diffuse_down[-1]
        incident = mu * beam / pos.distance_au**2
        residual = (
            incident - result.up[0] - result.absorption.sum(axis=0) - 0.9 * down
        )
        if not np.all(abs(residual) <= 1e-12 * incident) or not np.all(
            result.absorption >= 0
        ):
            raise ValueError("invalid spectral energy balance")
        closure = max(closure, float(np.max(abs(residual))))
        minimum = min(minimum, float(result.absorption.min()))
        rows.append(tuple(map(float, result.actinic_flux[-1, :])))
    spectrum = Spectrum(
        cells=cells,
        source="original-synthetic",
        coordinates="vacuum-nm",
        angular_basis="actinic-4pi-at-box",
        temperature_k=case["temperature_K"],
        pressure_pa=case["pressure_Pa"],
        branching_included=False,
        kind="density",
        units="W/m^2/m",
        times_s=times,
        flux=tuple(rows),
    )
    evidence = integrate(spectrum)
    values = evidence.history["series"]["values"]
    return dict(
        optics_sha256=OPTICS_SHA256,
        settings=asdict(settings),
        heights_m_asl=column.interface_height_m.tolist(),
        events_s=events,
        zenith_deg_azimuth_deg_distance_au=geometry,
        spectrum=asdict(spectrum),
        **asdict(evidence),
        max_closure_W_m2_m=closure,
        min_layer_absorption_W_m2_m=minimum,
        dose=float(np.trapezoid(values, times)),
        peak_per_s=max(values),
        peak_s=times[values.index(max(values))],
    )
