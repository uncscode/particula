"""Compare dry ammonium sulfate with and without spherical wall loss."""

import particula as par


def chamber():
    """Describe the six-hour comparison without staging or executing it."""
    experiment = par.Experiment(
        name="ammonium_sulfate_study",
        profile="dry_chamber_v1",
        aerosol=par.Lognormal(
            material="ammonium_sulfate",
            median_diameter="100 nm",
            geometric_std=1.5,
            number_density="10000 /cm^3",
        ),
        environment=par.Environment(
            temperature="298.15 K",
            pressure="1 atm",
            relative_humidity="0 %",
        ),
        duration="6 hours",
        time_step="10 s",
        record_every="1 min",
        backend="cpu",
    )
    collisions = par.BrownianCoagulation()
    deposition = par.SphericalWallLoss(
        chamber_radius="0.5 m",
        wall_eddy_diffusivity="0.001 1/s",
    )
    experiment.add_case("coagulation_only", [collisions])
    experiment.add_case("with_wall_loss", [collisions, deposition])
    return experiment


if __name__ == "__main__":
    plan = chamber().plan()
    print(plan.summary)
    if input("Run both local cases? [y/N] ") == "y":
        results = plan.run()
        print(results.summary())
        results.save("chamber-bundle")
