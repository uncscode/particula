"""Draw the observed three-chain activation pattern at gallery size."""

import matplotlib.pyplot as plt
from particula.plotting.toc import add_toc_logo, save_toc_svg

# Support both the gallery's run_module invocation and direct script execution.
if __package__:
    from .tables import IMAGES, table
else:
    from tables import IMAGES, table


def main():
    """Draw the three chain means alongside both modeled trends."""
    measured = table("activation").filter(host="AS", v=0.7).sort("chain")
    phase = table("chain_fit").sort("chain")
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        fig.text(0.09, 0.90, "Cloud droplet activation", size=12, weight="bold")
        fig.text(0.09, 0.82, "70% organic volume on ammonium sulfate", size=8.3)
        ax = fig.add_axes([0.20, 0.245, 0.70, 0.50])
        x = range(len(measured))
        observed = ax.errorbar(
            x,
            measured["target"],
            yerr=measured["sd"],
            fmt="o-",
            color="#243E43",
            ms=4,
            capsize=2,
            lw=1.4,
        )
        (additive,) = ax.plot(
            x,
            measured["published"],
            "s--",
            ms=3.8,
            lw=1,
            color="#A44D21",
            mfc="#FBF2E3",
        )
        (model,) = ax.plot(
            x,
            phase["pred"],
            "^:",
            ms=4.1,
            lw=1.2,
            color="#135963",
            mfc="#FBF2E3",
        )
        ax.set(
            xlim=(-0.23, 2.23),
            ylim=(0.19, 0.53),
            xticks=list(x),
            xticklabels=[f"C{n}" for n in measured["chain"]],
            yticks=[0.2, 0.3, 0.4, 0.5],
            ylabel="Activation-derived κ",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2, labelsize=8.5)
        fig.legend(
            [observed, additive, model],
            ["Measured ± SD", "Additive κ", "Phase-fitted AIOMFAC"],
            loc="lower left",
            bbox_to_anchor=(0.045, 0.025),
            frameon=False,
            ncol=2,
            fontsize=7.5,
            columnspacing=0.8,
            handlelength=1.65,
            handletextpad=0.5,
            borderaxespad=0,
        )
        add_toc_logo(fig, corner="bottom right")
        IMAGES.mkdir(parents=True, exist_ok=True)
        save_toc_svg(
            fig,
            IMAGES / "toc.svg",
            title=(
                "C7 has the lowest mean activation κ of the three "
                "sulfonates at 70% organic volume on sulfate"
            ),
            description=(
                "At 70 percent organic dry volume, measured activation-"
                "derived kappa is 0.46, 0.24 and 0.28 for C2, C7 and C8. "
                "Lower kappa means more supersaturation is needed at a "
                "fixed dry diameter. C2 and C7 activation entered the "
                "phase-model calibration. Both models continue downward "
                "from C7 to C8."
            ),
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
