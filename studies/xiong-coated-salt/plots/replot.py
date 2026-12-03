"""Render all six graphics from the published coordinates."""

import matplotlib

matplotlib.use("Agg")
import cloud
import laboratory
import matplotlib.pyplot as plt
import toc
import transfer


def main():
    """Render the five figures and the graphical abstract."""
    for draw in (
        transfer.main,
        laboratory.activation,
        laboratory.separation,
        laboratory.interface,
        cloud.main,
        toc.main,
    ):
        with plt.rc_context():
            draw()


if __name__ == "__main__":
    main()
