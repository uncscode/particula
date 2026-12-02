"""Conservative transport on an offset, refined doubly periodic EAMxx plane.

This small-domain reference replicates the grid on each participating rank.
Horizontal donor-cell fluxes use midpoint winds, with a depth-integrated
pressure correction. Vertical air transfers follow discrete layer continuity.
"""

import numpy as np

from particula.coupling.eamxx import GRAVITY, TRACERS, advance_ratios


def overlap(count, refinement, offset):
    """Return host-to-fine overlap fractions of each fine cell in one axis."""
    width = 1 / refinement
    starts = (np.arange(count * refinement) + offset) * width
    left = np.floor(starts).astype(int)
    other = np.clip((starts + width - (left + 1)) / width, 0, 1)
    weights = np.zeros((len(starts), count))
    rows = np.arange(len(starts))
    weights[rows, left % count] = 1 - other
    weights[rows, (left + 1) % count] += other
    return weights


def project(weights_x, weights_y, field):
    """Apply two separable periodic overlap matrices to an intensive field."""
    return np.einsum(
        "ai,bj,ij...->ab...", weights_x, weights_y, field, optimize=True
    )


def air_transfers(before, after, winds, spacing, dt):
    """Return signed right, north and downward face transfers (kg/interval)."""
    mean_air = (before + after) * 0.5
    horizontal = []
    for axis in (0, 1):
        momentum = mean_air * winds[..., axis]
        horizontal.append(
            (momentum + np.roll(momentum, -1, axis))
            * (dt / (2 * spacing[axis]))
        )
    convergence = sum(np.roll(f, 1, i) - f for i, f in enumerate(horizontal))
    # Correct column convergence with a minimum-gradient periodic flux.
    # The global mean pressure change is carried through the lower boundary.
    residual = (after - before - convergence).sum(axis=2)
    nx, ny = residual.shape
    eigen = (4 * np.sin(np.pi * np.fft.fftfreq(nx)) ** 2)[:, None] + (
        4 * np.sin(np.pi * np.fft.fftfreq(ny)) ** 2
    )[None, :]
    eigen[0, 0] = 1
    potential = np.fft.ifft2(
        np.fft.fft2(residual - residual.mean()) / eigen
    ).real
    for axis, flux in enumerate(horizontal):
        weights = mean_air + np.roll(mean_air, -1, axis)
        flux += (
            (np.roll(potential, -1, axis) - potential)[..., None]
            * weights
            / weights.sum(axis=2, keepdims=True)
        )
    convergence = sum(np.roll(f, 1, i) - f for i, f in enumerate(horizontal))
    downward = np.cumsum(convergence - (after - before), axis=2)
    return *horizontal, downward


def advect(ratios, before, after, fluxes):
    """Advect ratios and return signed lower-boundary gains."""
    east, north, down = fluxes
    outflow = sum(
        np.maximum(f, 0) + np.maximum(-np.roll(f, 1, i), 0)
        for i, f in enumerate((east, north))
    )
    outflow += np.maximum(down, 0)
    outflow[:, :, 1:] += np.maximum(-down[:, :, :-1], 0)
    nsteps = max(
        1, int(np.ceil((outflow / np.minimum(before, after)).max() / 0.8))
    )
    extensive = ratios * before[..., None]
    boundary = np.zeros(ratios.shape[-1])
    for step in range(nsteps):
        air = before + (step / nsteps) * (after - before)
        q = extensive / air[..., None]
        change = np.zeros_like(q)
        for axis, flux in enumerate((east, north)):
            moved = flux[..., None] * np.where(
                flux[..., None] >= 0, q, np.roll(q, -1, axis)
            )
            change += np.roll(moved, 1, axis) - moved
        internal = down[:, :, :-1, None]
        moved = internal * np.where(internal >= 0, q[:, :, :-1], q[:, :, 1:])
        change[:, :, :-1] -= moved
        change[:, :, 1:] += moved
        surface = down[:, :, -1, None] * q[:, :, -1]
        change[:, :, -1] -= surface
        boundary -= surface.sum(axis=(0, 1)) / nsteps
        extensive += change / nsteps
    return extensive / after[..., None], boundary


class PeriodicPlane:
    """Keep the periodic aerosol grid across atmosphere calls."""

    def __init__(self, comm, x, y, refinement, offset):
        """Bind EAMxx column coordinates and the conservative overlap maps."""
        self.comm = comm
        # The DP plane stores x in longitude and y in latitude, in metres.
        locations = np.concatenate(comm.allgather(np.column_stack((x, y))))
        axes = [np.unique(np.round(locations[:, d], 4)) for d in (0, 1)]
        for axis in axes:
            # A spherical grid can carry equally spaced degrees. Require the
            # cell centres in metres of this experiment's 50 km DP plane.
            centres = (np.arange(len(axis)) + 0.5) * (50000 / len(axis))
            if len(axis) < 2 or not np.allclose(
                axis, centres, rtol=0, atol=1e-4
            ):
                raise ValueError(
                    "Particula requires the 50 km Cartesian DP fixture"
                )
        ix, iy = (
            np.searchsorted(axis, np.round(locations[:, d], 4))
            for d, axis in enumerate(axes)
        )
        if refinement < 1 or not 0 <= offset < 1:
            raise ValueError(
                "invalid Particula periodic mesh refinement or offset"
            )
        self.axes = axes
        self.offset = offset
        self.shape = tuple(len(axis) for axis in axes)
        ids = np.ravel_multi_index((ix, iy), self.shape)
        if not np.array_equal(np.sort(ids), np.arange(np.prod(self.shape))):
            raise ValueError("duplicate or missing EAMxx plane columns")
        self.order = np.argsort(ids)
        self.local = tuple(
            np.searchsorted(axis, np.round(v, 4))
            for axis, v in zip(axes, (x, y), strict=True)
        )
        self.refinement = refinement
        self.weights = tuple(overlap(n, refinement, offset) for n in self.shape)
        self.spacing = [np.diff(axis)[0] / refinement for axis in axes]
        self.ratios = None

    def gather(self, local):
        """Collect owned columns into physical x, y order."""
        values = np.concatenate(
            self.comm.allgather(np.ascontiguousarray(local))
        )
        return values[self.order].reshape((*self.shape, *values.shape[1:]))

    def fine(self, host):
        """Average a host field onto the Particula grid."""
        return project(*self.weights, host)

    def coarse(self, fine):
        """Average a Particula field over EAMxx cell footprints."""
        return project(*(w.T / self.refinement for w in self.weights), fine)

    def step(self, fields, dt, rate, diagnose):
        """Transport fine inventories, advance uptake and aggregate feedback."""
        dp = self.gather(fields["pseudo_density"])
        area = np.prod(self.spacing)
        air = self.fine(dp) * (area / GRAVITY)
        winds = self.fine(self.gather(fields["horiz_winds"].swapaxes(1, 2)))
        reference = self.gather(np.stack([fields[k] for k in TRACERS], axis=-1))
        if self.ratios is None:
            ratios = (
                self.fine(reference * dp[..., None]) / self.fine(dp)[..., None]
            )
            boundary = np.zeros(3)
        else:
            flux = air_transfers(
                self.air, air, (self.winds + winds) / 2, self.spacing, dt
            )
            ratios, boundary = advect(self.ratios, self.air, air, flux)
        mass, gas = advance_ratios(*np.moveaxis(ratios, -1, 0), rate, dt)
        ratios = np.stack((ratios[..., 0], mass, gas), axis=-1)
        shape = air.shape
        inputs = {
            k: self.fine(self.gather(fields[k])).reshape(-1, shape[2])
            for k in (
                "T_mid",
                "p_mid",
                "qv",
                "pseudo_density",
                "pseudo_density_dry",
            )
        }
        inputs.update(
            {
                k: ratios[..., i].reshape(-1, shape[2])
                for i, k in enumerate(TRACERS)
            }
        )
        props = diagnose(inputs)

        def host(k):
            return props[k].reshape(*shape[:2], *props[k].shape[1:])

        dry = inputs["pseudo_density_dry"].reshape(shape)
        tau = self.coarse(host("aero_tau_sw"))
        sca = self.coarse(host("aero_tau_sw") * host("aero_ssa_sw"))
        first = self.coarse(
            host("aero_tau_sw") * host("aero_ssa_sw") * host("aero_g_sw")
        )
        returned = {
            "nccn": self.coarse(host("nccn") * dry)
            / self.gather(fields["pseudo_density_dry"]),
            "aero_tau_sw": tau,
            "aero_ssa_sw": np.divide(
                sca, tau, out=np.ones_like(tau), where=tau > 0
            ),
            "aero_g_sw": np.divide(
                first, sca, out=np.zeros_like(sca), where=sca > 0
            ),
            "aero_tau_lw": self.coarse(host("aero_tau_lw")),
        }
        self.ratios, self.winds, self.air = ratios, winds, air
        self.boundary = boundary
        return {k: v[self.local] for k, v in returned.items()}
