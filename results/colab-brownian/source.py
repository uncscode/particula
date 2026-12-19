# %% [markdown]
# # Check a Particula simulation on Google Colab
#
# How many particles disappear through [Brownian collisions](../../../theory/dynamics/brownian-coagulation.md)
# in ten seconds? First run a small box on your computer. Then use the same
# two input files to check a Colab result against all eleven local readings.
# The graph here comes from the local CPU calculation.
#
# Download and extract the ZIP so that `brownian_recipe.py` is beside
# `example.py`. In that directory, run
# `python example.py` with Python 3.12+ and a Particula installation that
# includes Compute. Install Matplotlib for the graph. This default run uses
# temporary files and needs no Google account. The optional commands below
# use a POSIX workstation to control an experimental Colab runtime.
#
# ## Prepare the two files that define the experiment
#
# Reuse the [two-volume tutorial](brownian_recipe.py) at 0.25 m³. Each bin
# holds a particle count. The particles have a single material and collide
# in air at 298.15 K. No material enters or leaves the box. Declare the exact
# initial state and recipe bytes so Compute can detect a changed input.

# %%
import hashlib
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from brownian_recipe import RECIPE, initial_state
from particula.execution.analysis_io import load_analysis
from particula.recipes import run_simulation, save_aerosol
from particula.remote import ComputeClient


def declare(path, kind):
    data = path.read_bytes()
    return {
        "file": path.name,
        "type": kind,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def prepare(case):
    files = case / "files"
    files.mkdir(parents=True)
    source = files / "simulation.json"
    source.write_text(RECIPE, encoding="utf-8")
    initial = files / "initial.aerosol"
    save_aerosol(initial_state(0.25), initial)
    job = {
        "schema_version": "1",
        "submission_id": "brownian-" + uuid4().hex,
        "kind": "recipe",
        "recipe": declare(source, "simulation"),
        "inputs": {"aerosol": declare(initial, "aerosol")},
        "resources": {
            "backend": "cpu_native",
            "cpus": 1,
            "memory_mib": 1024,
            "walltime_s": 60,
        },
        "outputs": ["history.analysis", "summary.json"],
    }
    (case / "job.json").write_text(json.dumps(job), encoding="utf-8")
    run_simulation(
        source.read_bytes(), aerosol=initial, output=case / "local.analysis"
    )
    return read_history(case / "local.analysis")


# %% [markdown]
# ## Establish the local comparison
#
# We take 100 steps of 0.1 s and record every second, including time zero.
# Divide the summed counts by the air volume to recover number density in
# m⁻³. Check that conversion against the recorded density before plotting
# the loss. Query the Colab capabilities offline to confirm that this recipe
# can request a CPU. It cannot select an L4. Save the comparison function
# for the optional export check at the end.


# %%
def read_history(path):
    arrays = load_analysis(path).arrays
    np.testing.assert_array_equal(arrays["time"], np.arange(11))
    np.testing.assert_array_equal(arrays["volume"], 0.25)
    number = arrays["particle_population"][:, 0, :].sum(axis=1) / 0.25
    np.testing.assert_allclose(
        number, arrays["number_density"][:, 0], rtol=1e-14, atol=0
    )
    assert np.all(np.diff(number) < 0)
    return {"time_s": arrays["time"].tolist(), "number_m3": number.tolist()}


def compare(folder):
    local = read_history(Path("case/local.analysis"))
    hosted = read_history(folder / "history.analysis")
    np.testing.assert_allclose(
        hosted["number_m3"], local["number_m3"], rtol=1e-10, atol=0
    )
    print("All 11 number densities agree.")


def plot_results(report):
    import matplotlib.pyplot as plt

    number = np.array(report["number_m3"])
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ax.plot(report["time_s"], (number[0] - number) / 1e6, "o-", color="#155e75")
    ax.set(
        xlabel="Time (s)",
        ylabel="Number lost per cm³",
        title="Brownian coagulation in the local CPU run",
    )
    ax.grid(alpha=0.2)
    plt.show()


def run_example():
    capabilities = ComputeClient().request("capabilities", target="colab")
    assert capabilities["ok"] and "CPU" in capabilities["result"]["devices"]
    with TemporaryDirectory() as directory:
        report = prepare(Path(directory))
    number = report["number_m3"]
    print(f"Final number density = {number[-1]:.8g} m⁻³")
    print(f"Number lost per cm³ = {(number[0] - number[-1]) / 1e6:.4f}")
    if find_spec("matplotlib") is not None:
        plot_results(report)
    return report


if __name__ == "__main__":
    report = run_example()

# %% [markdown]
# Collisions reduce the particle count by about 0.72 per cm³ from an initial
# 10,000 per cm³. The small difference is easier to see than the change in
# total density. This calculation is small enough to finish locally. Use a
# hosted run only if you need to test the transfer and the remote environment.
#
# ## Plan a Colab run offline
#
# Keep a fresh private case, reference and persistent store. The second
# command runs the same local calculation once and saves the two inputs.
# Keep the submission ID in `case/job.json` for recovery.
#
# ```sh
# umask 077
# python -c 'from pathlib import Path; from example import prepare; prepare(Path("case"))'
# export ROOT="$PWD/store" PROFILE="$PWD/pilot/profile.json"
# ```
#
# Follow [the CPU wheel and profile instructions](../../../guide/getting-started/colab-compute.md#prepare-an-offline-plan)
# to create `pilot/wheels/` and `pilot/profile.json` for this existing case.
# Match the VM's Linux x86-64 Python patch and wheel ABI. Leave `attach`
# null. Use a private profile and the approved account fingerprint.
# Check that the plan lists the two files, CPU backend, wheel hashes,
# upload size, output directory and automatic release.
#
# ```sh
# particula-compute plan case/job.json --target colab --root "$ROOT" --profile "$PROFILE"
# ```
#
# Budget for the entire reservation. For example, 3 compute units per hour
# for 1,800 seconds gives 1.5 units at that ceiling. A budget of 2 leaves
# room in this example. These are illustrative values. Confirm current terms,
# balance and deadline. A rate check cannot guarantee the final bill.
#
# ## Optional paid steps
#
# Review [account, SSH and monitoring requirements](../../../guide/getting-started/colab-compute.md#run-only-after-authorization)
# with the account owner. Use google-colab-cli 0.8.1 in a separate environment on PATH.
# Get approval once for account checks, allocation, cost, upload, execution,
# recovery, full export, shutdown and final usage verification. Check for
# an empty listing, zero idle rate and sufficient balance. Validation
# contacts Google without allocating.
#
# ```sh
# particula-compute sessions --target colab --root "$ROOT" --profile "$PROFILE"
# particula-compute validate case/job.json --target colab --root "$ROOT" --profile "$PROFILE"
# ```
#
# Save the three plan digests and submission ID privately. Confirm the
# attempt still fits the approved scope, remaining time and budget.
# Repeat the plan and compare it with the approved copy. Set `PLAN` to the
# approved `plan_sha256`. Start an independent timer and submit once.
# Keep the terminal open. In a second terminal use the same store and the
# lookup below to monitor the attempt deadline. Leave both the export and
# cleanup reserves intact. Compute has no background timer.
#
# ```sh
# particula-compute submit case/job.json --target colab --root "$ROOT" --profile "$PROFILE" --plan-sha256 "${PLAN:?}"
# ```
#
# Even after an error, check cleanup immediately. For a lost reply, set
# `SUBMISSION` from the saved job and look it up offline. Match the plan
# and both identifiers to the reservation before setting `RUN` and `ATTEMPT`.
#
# ```sh
# particula-compute lookup --submission-id "${SUBMISSION:?}" --target colab --root "$ROOT"
# particula-compute status --run-id "${RUN:?}" --attempt "${ATTEMPT:?}" --target colab --root "$ROOT"
# ```
#
# For a staging error, inspect `staging.step` and any `setup_failure`.
# [Diagnose the transfer or installation](../../../guide/getting-started/colab-compute.md#diagnose-a-setup-failure)
# before considering new work. Never resubmit after a timeout.
# If cleanup is pending, follow [recovery and release](../../../guide/getting-started/colab-compute.md#recover-or-release)
# for the original owned endpoint. Charges may continue. Never stop a
# replacement or an attached runtime.
#
# Require `cleanup: released`. With permission, confirm the original endpoint
# is absent and check the assignment count and rate again. The balance can
# update later. Save the new account reading separately from the immediate
# one, even when both show zero change.
#
# ```sh
# particula-compute sessions --target colab --root "$ROOT" --profile "$PROFILE" --run-id "$RUN" --attempt "$ATTEMPT"
# ```
#
# ## Compare the exported history
#
# Require `state: succeeded`, `retention: verified_local` and a successful
# `outputs` check of both declared files, byte counts and hashes. Compare
# every density to the saved local reference within a relative tolerance
# of 10⁻¹⁰ for this deterministic CPU replay.
#
# Run the comparison only after verifying the export. These two checks
# read local files and can be repeated after shutdown.
#
# ```sh
# particula-compute outputs --target colab --root "$ROOT" --run-id "$RUN" --attempt "$ATTEMPT"
# python -c 'import sys; from pathlib import Path; from example import compare; compare(Path(sys.argv[1]))' "$ROOT/colab/$RUN/attempts/$ATTEMPT/work"
# ```
#
# ## What would agreement tell us?
#
# Agreement would show that the same inputs reproduce the local decline
# in particle number on another CPU. It would leave the approximation of
# collisions on a finite grid untested. As a next experiment, double the
# number of bins locally and compare both number loss and mass drift
# before budgeting another run.
