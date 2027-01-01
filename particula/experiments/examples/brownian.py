"""Run the ten-second tutorial in the current private working directory."""

import particula as par


def main():
    """Review one Python description and inspect the reopened observations."""
    experiment = par.Experiment(
        name="brownian_tutorial",
        profile="tutorial-v1",
        aerosol=par.Lognormal(
            median_diameter="160 nm",
            geometric_std=1.5,
            number_density="10000 /cm^3",
        ),
        duration="10 s",
    )
    experiment.add_case("coagulation_only", [par.BrownianCoagulation()])
    plan = experiment.plan()
    print(plan.summary)
    if input("Run this local case? [y/N] ") == "y":
        results = plan.run()
        print(results.summary())
        print(results.history.arrays["time"])


if __name__ == "__main__":
    main()
