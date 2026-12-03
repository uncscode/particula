"""Adapt the Particula experiment modes to EAMxx's external aerosol process."""

from importlib import import_module


def create_provider(context, options):
    """Bind one rank's fields and constructor options to its aerosol model."""
    implementation = import_module(options["implementation"])
    mode = options["mode"]
    coeff = options["coefficient_directory"]
    rate = options["uptake_rate"]
    if mode == "device":
        return implementation.DeviceExchange(coeff, rate, context["device"])

    directory = options["exchange_directory"]
    rank = context["rank"]
    coords = (context["lon"], context["lat"], context["communicator"])
    refinement = options["refinement"]
    feedback = options["feedback"]
    if mode == "split":
        exchange = implementation.ParticleExchange(
            directory,
            rank,
            coeff,
            rate,
            *coords,
            refinement,
            options["seed_number_per_kg"],
            options["trajectory_step"],
            feedback,
            options["split_uptake"],
            options.get("vertical_mixing_seed", -1),
        )
        if "exchange_physics" in options:
            physics = options["exchange_physics"]
            exchange.configure_species(
                ["particula_precursor"],
                physics != "chemistry",
                physics == "wet-optics",
                context.get("cell_area_m2", exchange.area),
                context["latent_heat"],
                context["cp"],
            )
        return exchange

    return implementation.AlignedExchange(
        mode,
        directory,
        rank,
        context["gids"],
        coeff,
        rate,
        *coords,
        refinement,
        options["offset"],
        options.get("pulse_time", ""),
        feedback,
    )
