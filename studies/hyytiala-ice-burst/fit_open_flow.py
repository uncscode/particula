"""Fit local-yield and incoming-ice pulses with open boundaries."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import warp as wp
from scipy.optimize import minimize, nnls

F = wp.float64
GATE = 408.84942626953125
FIRST = 870
STOP = 1075
HORIZONS = {
    "decline": (1000, 1010),
    "quiet": (1030, 1075),
}


@wp.kernel
def _pulse_kernel(
    par: wp.array(dtype=F),
    source_time: wp.array(dtype=F),
    pulse: wp.array(dtype=F),
):
    j = wp.tid()
    center = wp.float64(870.0) + wp.float64(130.0) * par[2]
    width = wp.float64(60.0) * par[3]
    if par.shape[0] == 5 and source_time[j] > center:
        width = wp.float64(60.0) * par[4]
    offset = (source_time[j] - center) / width
    pulse[j] = par[1] * wp.exp(-wp.float64(0.5) * offset * offset)


@wp.kernel
def _arrivals(
    response: wp.array2d(dtype=F),
    pulse: wp.array(dtype=F),
    arrivals: wp.array(dtype=F),
):
    i, j = wp.tid()
    wp.atomic_add(arrivals, i, response[i, j] * pulse[j])


@wp.kernel
def _camera_kernel(
    par: wp.array(dtype=F),
    background: wp.array(dtype=F),
    arrivals: wp.array(dtype=F),
    observed: wp.array(dtype=F),
    weight: wp.array(dtype=F),
    loss: wp.array(dtype=F),
):
    i = wp.tid()
    pred = par[0] * background[i] + arrivals[i]
    residual = pred - observed[i]
    wp.atomic_add(loss, 0, weight[i] * residual * residual)


def camera_inputs(root, minutes, persist_parents=False):
    """Aggregate downward flux and infer parent crossings at 409 m."""
    with np.load(root / "camera.npz") as camera:
        time = camera["time"].astype("datetime64[us]")
        time = (time - np.datetime64("2024-02-16")).astype(
            "timedelta64[s]"
        ).astype(float) / 60 - 0.5
        np.testing.assert_array_equal(time[: len(minutes)], minutes + 0.5)
        width = camera["right"].astype(float) - camera["left"].astype(float)
        speed = camera["hemisphere_v"].astype(float)
        pair = camera["hemisphere"].astype(float) * width * speed / 2
        i, j = np.where((speed > 0) & (pair > 0))
        crossing = time[i] - GATE / speed[i, j] / 60
        keep = (crossing >= minutes[0]) & (crossing < minutes[-1] + 1)
        if persist_parents:
            keep &= time[i] < 1000
        supply = np.bincount(
            np.floor(crossing[keep] - minutes[0]).astype(int),
            weights=pair[i[keep], j[keep]],
            minlength=len(minutes),
        )
        obs = np.nansum(
            camera["sip"].astype(float)
            * width
            * np.maximum(0, camera["sip_v"].astype(float)),
            axis=1,
        )
    if persist_parents:
        # Omit the last ten source minutes before cutoff to reduce incomplete
        # parent transits. Extend the preceding 20-minute mean.
        supply[minutes >= 990] = supply[
            (minutes >= 970) & (minutes < 990)
        ].mean()
    return supply, obs[: len(minutes)].reshape(-1, 5).mean(axis=1)


class PulseFit:
    """Fit two source amplitudes and a Gaussian pulse using Warp."""

    def __init__(
        self,
        background,
        response,
        observed,
        minute,
        train,
        device,
        asymmetric=False,
    ):
        """Scale calibration data and move fixed arrays to the device."""
        self.asymmetric = asymmetric
        self.device = device
        self.background = background
        self.response = response
        self.minute = minute + 0.5
        self.observed = observed
        self.train = train
        self.scale_y = max(observed[train].max(), 1.0)
        # Scale amplitudes using calibration data for conditioning only.
        self.scales = self.scale_y / np.array(
            [
                max(background[train].max(), 1e-12),
                max(response[train].sum(1).max(), 1e-12),
            ]
        )
        self.fixed = [
            wp.array(np.ascontiguousarray(x), dtype=F, device=device)
            for x in (
                self.minute,
                background * self.scales[0] / self.scale_y,
                response * self.scales[1] / self.scale_y,
                observed / self.scale_y,
                train.astype(float) / train.sum(),
            )
        ]

    def evaluate(self, x):
        """Evaluate normalized mean squared error and its Warp gradient."""
        p = wp.array(x, dtype=F, device=self.device, requires_grad=True)
        pulse = wp.zeros(
            len(self.minute), dtype=F, device=self.device, requires_grad=True
        )
        arrivals = wp.zeros(
            len(self.observed), dtype=F, device=self.device, requires_grad=True
        )
        loss = wp.zeros(1, dtype=F, device=self.device, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(
                _pulse_kernel,
                len(self.minute),
                [p, self.fixed[0], pulse],
                device=self.device,
            )
            wp.launch(
                _arrivals,
                self.response.shape,
                [self.fixed[2], pulse, arrivals],
                device=self.device,
            )
            wp.launch(
                _camera_kernel,
                len(self.observed),
                [
                    p,
                    self.fixed[1],
                    arrivals,
                    self.fixed[3],
                    self.fixed[4],
                    loss,
                ],
                device=self.device,
            )
        tape.backward(loss)
        return loss.numpy().item(), p.grad.numpy().copy()

    def basis(self, center, width, fall=None):
        """Return background and transient ground flux per unit amplitude."""
        if fall is not None:
            width = np.where(self.minute <= center, width, fall)
        g = np.exp(-0.5 * ((self.minute - center) / width) ** 2)
        return np.column_stack((self.background, self.response @ g))

    def _timing_starts(self):
        # Profile both amplitudes by independent CPU NNLS on a coarse timing
        # grid. Use separated timing seeds and verify the final AD gradient.
        seeds = []
        for center in np.arange(870, 1001, 5):
            for width in (3.0, 6.0, 12.0, 24.0, 40.0, 60.0):
                matrix = self.basis(center, width)[self.train] * self.scales
                amplitudes, residual = nnls(
                    matrix / self.scale_y,
                    self.observed[self.train] / self.scale_y,
                )
                seeds.append((residual, center, width, amplitudes))
        seeds.sort(key=lambda s: s[0])
        starts = []
        for _, center, width, amplitudes in seeds:
            if any(
                abs(center - c) < 12 and abs(np.log(width / h)) < 0.8
                for c, h, _ in starts
            ):
                continue
            starts.append((center, width, amplitudes))
            if len(starts) == 6:
                break
        return starts, seeds[0][0] ** 2 / self.train.sum()

    def fit(self):
        """Refine six timing starts and check the best against CPU solutions."""
        starts, grid_loss = self._timing_starts()
        outcomes = []
        bounds = [(0, None), (0, None), (0, 1), (0.05, 1)]
        if self.asymmetric:
            bounds.append((0.05, 1))
        for center, width, amplitudes in starts:
            x = np.r_[amplitudes, (center - FIRST) / 130, width / 60]
            if self.asymmetric:
                x = np.r_[x, x[-1]]
            opt = minimize(
                self.evaluate,
                x,
                jac=True,
                bounds=bounds,
                method="L-BFGS-B",
                options={
                    "ftol": 1e-14,
                    "gtol": 1e-10,
                    "maxiter": 300,
                    "maxls": 60,
                },
            )
            if not opt.success:
                raise RuntimeError(opt.message)
            outcomes.append(opt)
        best = min(outcomes, key=lambda o: o.fun)
        p = best.x
        _, jac = self.evaluate(p)

        def loss(x):
            pred = self.basis(FIRST + 130 * x[2], 60 * x[3], 60 * x[-1]) @ (
                self.scales * x[:2]
            )
            return np.mean(
                ((pred[self.train] - self.observed[self.train]) / self.scale_y)
                ** 2
            )

        eye = np.eye(len(p)) * 1e-6
        fd = np.array(
            [(loss(p + step) - loss(p - step)) / 2e-6 for step in eye]
        )
        np.testing.assert_allclose(fd, jac, atol=1e-7, rtol=1e-5)
        center, width = FIRST + 130 * p[2], 60 * p[3]
        matrix = self.basis(center, width, 60 * p[-1])
        params = p[:2] * self.scales
        oracle, _ = nnls(
            matrix[self.train] / self.scale_y,
            self.observed[self.train] / self.scale_y,
        )
        np.testing.assert_allclose(
            matrix @ params, matrix @ oracle, rtol=1e-5, atol=0.03
        )
        if best.fun > grid_loss + 1e-10:
            raise RuntimeError("Refined solution missed a better CPU grid fit")
        return dict(
            background_yield=params[0],
            amplitude=params[1],
            center_utc_min=center,
            sigma_min=width,
            fall_sigma_min=60 * p[-1],
            gradient_max_error=max(abs(fd - jac)),
            converged_starts=len(starts),
            start_rmse=[np.sqrt(o.fun) * self.scale_y for o in outcomes],
        ), matrix @ params


def summarize(pred, observed, starts, train):
    """Score the observed five-minute intervals in physical flux units."""
    result = {
        "calibration_rmse": np.sqrt(
            np.mean((pred[train] - observed[train]) ** 2)
        )
    }
    for name, (lo, hi) in {
        **HORIZONS,
        "peak": (950, 960),
        "future": (1000, 1075),
    }.items():
        sel = (starts >= lo) & (starts < hi)
        result[name + "_mean"] = pred[sel].mean()
        result[name + "_rmse"] = np.sqrt(
            np.mean((pred[sel] - observed[sel]) ** 2)
        )
    return result


def plot_archive(file, starts, observed, predictions):
    """Save the four displayed flux series in one compact archive."""
    file.parent.mkdir(parents=True, exist_ok=True)
    data = io.StringIO(newline="")
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(["start_utc_min", "camera", *predictions])
    writer.writerows(zip(starts, observed, *predictions.values(), strict=True))
    with ZipFile(file, "w") as z:
        info = ZipInfo("open-flow-flux.csv", (1980, 1, 1, 0, 0, 0))
        info.external_attr = 0o100644 << 16
        z.writestr(
            info, data.getvalue(), compress_type=ZIP_DEFLATED, compresslevel=9
        )


def fate_budget(operator, rates, inlet, minutes):
    """Close integrated inventories over the full event and the quiet window."""
    with np.load(operator) as z:
        result = {}
        quiet = minutes >= HORIZONS["quiet"][0]
        for model in ("constant", "local", "patch"):
            parts = {}
            for channel, key in (("local", "local"), ("boundary", inlet)):
                n = (
                    rates[model + "_" + channel]
                    * 60
                    * float(z[key + "_source_area_m2"])
                )
                fate = z[key + "_fate_fraction"] @ n
                events = z[key + "_event_fraction"]
                q = events[:, quiet, :].sum(1) @ n
                arrived = (
                    z[key + "_event_fraction"][:, ~quiet, :].sum((0, 1)) @ n
                )
                airborne_start = n[~quiet].sum() - arrived
                report = np.r_[n.sum(), fate, airborne_start, n[quiet].sum(), q]
                np.testing.assert_allclose(
                    fate.sum(), n.sum(), atol=1e-5, rtol=1e-12
                )
                np.testing.assert_allclose(
                    airborne_start + n[quiet].sum(),
                    q.sum() + fate[-1],
                    atol=0.05,
                    rtol=1e-10,
                )
                parts[channel] = report
            parts["total"] = parts["local"] + parts["boundary"]
            keys = (
                "injected",
                "camera",
                "other_ground",
                "exported",
                "airborne_end",
                "airborne_at_quiet_start",
                "injected_during_quiet",
                "quiet_camera",
                "quiet_other_ground",
                "quiet_exported",
            )
            result[model] = {
                k: dict(zip(keys, v, strict=True)) for k, v in parts.items()
            }
    return result


def run(
    root,
    operator,
    out,
    device,
    plotfile,
    inlet="boundary",
    asymmetric=False,
    persist_parents=False,
):
    """Fit both source families and check their complete particle budgets."""
    out.mkdir(parents=True, exist_ok=True)
    with np.load(operator) as z:
        minute = z["source_minute_utc"]
        np.testing.assert_array_equal(minute, np.arange(FIRST, STOP))
        np.testing.assert_array_equal(z["arrival_minute_utc"], minute)
        local = z["local"].copy()
        boundary = z[inlet].copy()
    supply, observed = camera_inputs(root, minute, persist_parents)
    starts = minute[::5]
    reports = {}
    predictions = {}
    budget_inputs = {}
    for gap in (False, True):
        train = (starts >= 890) & (starts < 1000)
        if gap:
            train &= ~((starts >= 950) & (starts < 960))
        bg_response = (local * supply).reshape(len(starts), 5, -1).mean(1)
        bg = bg_response.sum(1)
        if not gap:
            reports["measured"] = summarize(observed, observed, starts, train)
            scale = max(
                0,
                np.dot(bg[train], observed[train])
                / np.dot(bg[train], bg[train]),
            )
            predictions["constant"] = bg * scale
            reports["constant"] = {
                "background_yield": scale,
                **summarize(bg * scale, observed, starts, train),
            }
            budget_inputs["constant_local"] = supply * scale
            budget_inputs["constant_boundary"] = np.zeros(len(supply))
        for model, resp in [
            ("local", bg_response),
            ("patch", boundary.reshape(len(starts), 5, -1).mean(1)),
        ]:
            fit = PulseFit(
                bg, resp, observed, minute, train, device, asymmetric
            )
            params, pred = fit.fit()
            name = model + ("_peak_gap" if gap else "")
            reports[name] = {
                **params,
                **summarize(pred, observed, starts, train),
            }
            if not gap:
                predictions[name] = pred
                transient = params["amplitude"] * np.exp(
                    -0.5
                    * (
                        (minute + 0.5 - params["center_utc_min"])
                        / np.where(
                            minute + 0.5 <= params["center_utc_min"],
                            params["sigma_min"],
                            params["fall_sigma_min"],
                        )
                    )
                    ** 2
                )
                budget_inputs[model + "_local"] = supply * (
                    params["background_yield"]
                    + (transient if model == "local" else 0)
                )
                budget_inputs[model + "_boundary"] = (
                    transient if model == "patch" else np.zeros(len(supply))
                )
    budgets = fate_budget(operator, budget_inputs, inlet, minute)
    with np.load(operator) as z:
        camera_area = float(z["camera_area_m2"])
    for model, budget in budgets.items():
        np.testing.assert_allclose(
            predictions[model].sum() * 300 * camera_area,
            budget["total"]["camera"],
            rtol=1e-11,
        )
    (out / "budgets.json").write_text(
        json.dumps(budgets, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(out / "rates.npz", **budget_inputs)
    (out / "fits.json").write_text(
        json.dumps(
            dict(device=str(wp.get_device(device).name), fits=reports),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if plotfile:
        plot_archive(plotfile, starts, observed, predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("operator", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--inlet",
        choices=["boundary", "boundary_low", "boundary_high"],
        default="boundary",
    )
    parser.add_argument(
        "--asymmetric",
        action="store_true",
        help="Fit rise and fall widths independently",
    )
    parser.add_argument(
        "--persist-parents",
        action="store_true",
        help=(
            "Hold the 16:10–16:30 source mean from 16:30 onward, "
            "using only parents observed by 16:40"
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plot-zip", type=Path)
    args = parser.parse_args()
    run(
        args.replay,
        args.operator,
        args.output,
        args.device,
        args.plot_zip,
        args.inlet,
        args.asymmetric,
        args.persist_parents,
    )
