# %% Hold the dry pulse fixed while changing how freezing proceeds in time.
from kinetic import simulate, ROOT, np, pd

if __name__ == "__main__":
    lut = np.loadtxt(ROOT / "spectral/qext.csv", delimiter=",", skiprows=1).T
    records = []
    for pool in [0, 0.12, 0.3, 1.0]:
        for name in ["dried", "compact"]:
            a, b = simulate(
                name,
                "kinetic" if pool else "threshold",
                pool or 1.0,
                0.0,
                0.5,
                pulse=(0.5, 0.5, 0.5),
                lookup=lut,
            )
            records.append(
                dict(
                    pool=pool,
                    coating=name,
                    entry_N_L=a["matched_number_L"],
                    entry_reff_um=a["matched_reff_um"],
                    entry_pp=a["transmission"],
                    final_pp=b["transmission"],
                    final_N_L=b["ice_L"],
                    final_iwc_mg_m3=b["final_iwc"],
                )
            )
    frame = pd.DataFrame(records)
    frame.to_csv(ROOT / "results/central.csv", index=False)
    print(frame.round(5).to_string(index=False))
