"""ARM aerosol instrument profiles keyed by datastream class and level."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from particula.data.measurement import Measurement


@dataclass(frozen=True)
class Channel:
    """One calibrated ARM field, its quantity, source unit and QC contract."""

    variable: str
    quantity: str
    unit: str
    qc: bool = True
    optional: bool = False

    @property
    def is_spectrum(self) -> bool:
        """Whether this field resolves number by size bin."""
        return self.quantity in (
            "number_per_log10_diameter",
            "number_per_bin",
            "reported_size_resolved_number_concentration",
        )


@dataclass(frozen=True)
class ArmAerosolInstrument:
    """One instrument configuration with its local measurement processing."""

    stream: str
    name: str
    revision: str
    channels: tuple[Channel, ...]
    axis: str = ""
    basis: str = ""

    def read(
        self,
        path: str | Path,
        *,
        keep_indeterminate: bool = False,
        pops_calibration: str | None = None,
    ) -> "Measurement":
        """Read the matching file with ACSM screening or POPS calibration.

        Set keep_indeterminate=True for ACSM to retain flagged readings
        when every set QC bit is assessed as Indeterminate.
        For POPS, select "psl" (default) or "ammonium_sulfate" with
        pops_calibration.
        """
        from particula.instruments.arm_aerosol import read_arm_aerosol

        return read_arm_aerosol(
            path,
            stream=self.stream,
            keep_indeterminate=keep_indeterminate,
            pops_calibration=pops_calibration,
        )


_TOTAL = Channel("total_N_conc", "number_concentration", "1/cm^3")
_CPC = Channel("concentration", "number_concentration", "1/cm^3")
_CAPS_TEMPERATURE = Channel(
    "ambient_temperature", "temperature", "K", qc=False, optional=True
)
_SPECTRUM = Channel("dN_dlogDp", "number_per_log10_diameter", "1/cm^3")
_CCN = (
    Channel("N_CCN", "ccn_number_concentration", "1/cm^3"),
    Channel("supersaturation_calculated", "supersaturation", "%", False),
)
_CIMEL_BANDS_NM = (340, 380, 440, 500, 675, 870, 1020, 1640)
_SPECIES = tuple(
    Channel(species, "mass_concentration", "ug/m^3")
    for species in (
        "total_organics",
        "sulfate",
        "nitrate",
        "ammonium",
        "chloride",
    )
)
_PHOTOMETER = (
    *(
        Channel("transmittance_" + color, "transmittance", "unitless")
        for color in ("blue", "green", "red")
    ),
    Channel("filter_id", "filter_id", "count", qc=False, optional=True),
)


def _neph(condition: str) -> tuple[Channel, ...]:
    return (
        *(
            Channel(
                f"Bs_{color}_{condition}_Neph3W",
                "scattering_coefficient",
                "1/Mm",
            )
            for color in ("B", "G", "R")
        ),
        *(
            Channel(
                f"Bbs_{color}_{condition}_Neph3W",
                "hemispheric_backscattering_coefficient",
                "1/Mm",
                optional=True,
            )
            for color in ("B", "G", "R")
        ),
        Channel(f"RH_Neph_{condition}", "relative_humidity", "%"),
        Channel(
            f"P_Neph_{condition}", "pressure", "hPa", qc=False, optional=True
        ),
        Channel(
            f"T_Neph_{condition}",
            "temperature",
            "degC",
            qc=False,
            optional=True,
        ),
        Channel(
            "density_correction_factor",
            "density_correction_factor",
            "1",
            qc=False,
            optional=True,
        ),
    )


ARM_AEROSOL_INSTRUMENTS = (
    ArmAerosolInstrument(
        "aossmps.b1",
        "Scanning mobility particle sizer",
        "3.0",
        (_SPECTRUM, _TOTAL),
        "diameter_mobility",
        "electrical_mobility",
    ),
    ArmAerosolInstrument(
        "aosnanosmps.b1",
        "Nano scanning mobility particle sizer",
        "1.0",
        (_SPECTRUM, _TOTAL),
        "diameter_mobility",
        "electrical_mobility",
    ),
    ArmAerosolInstrument(
        "aosaps.b1",
        "Aerodynamic particle sizer",
        "1.3",
        (_SPECTRUM, _TOTAL),
        "diameter_aerodynamic",
        "aerodynamic",
    ),
    ArmAerosolInstrument(
        "aosuhsas.b1",
        "Ultra-high sensitivity aerosol spectrometer",
        "1.3",
        (_SPECTRUM, _TOTAL),
        "diameter_optical",
        "optical",
    ),
    ArmAerosolInstrument(
        "microaospops1m.b1",
        "Portable optical particle spectrometer (micro-AOS)",
        "1.0",
        (
            Channel("dN_dlogDp", "number_per_log10_diameter", "1/cm^3", False),
            _TOTAL,
        ),
        "diameter_optical",
        "optical",
    ),
    ArmAerosolInstrument(
        "aafpcasp.b1",
        "Passive cavity aerosol spectrometer probe",
        "1.0",
        (
            Channel("size_distribution", "number_per_bin", "1/cm^3"),
            Channel(
                "total_number_concentration", "number_concentration", "1/cm^3"
            ),
        ),
        "optical_diameter",
        "optical",
    ),
    ArmAerosolInstrument(
        "aosopc.b1",
        "Optical particle counter",
        "1.1",
        (Channel("total_N_conc", "number_concentration", "1/cm^3", False),),
    ),
    ArmAerosolInstrument(
        "aoscpcf.b1", "Fine condensation particle counter", "4.0", (_CPC,)
    ),
    ArmAerosolInstrument(
        "aoscpcuf.b1", "Ultrafine condensation particle counter", "5.2", (_CPC,)
    ),
    ArmAerosolInstrument(
        "aosccn1col.b1",
        "Single-column cloud condensation nuclei counter",
        "3.9",
        _CCN,
    ),
    ArmAerosolInstrument(
        "aosacsm.b1",
        "Quadrupole aerosol chemical speciation monitor",
        "3.5",
        _SPECIES,
    ),
    ArmAerosolInstrument(
        "aosacsmtofspec.b1",
        "Time-of-flight aerosol chemical speciation monitor",
        "1.1",
        _SPECIES,
    ),
    ArmAerosolInstrument(
        "aossp2bc60s.b1",
        "Single-particle soot photometer",
        "1.2",
        (
            Channel(
                "sp2_rbc_conc",
                "refractory_black_carbon_mass_concentration",
                "ng m-3",
            ),
            Channel("sp2_cnts", "number_per_bin", "m-3"),
        ),
        "bin",
    ),
    ArmAerosolInstrument(
        "aosaeth2spot.b1",
        "Dual-spot aethalometer",
        "4.1",
        (
            Channel(
                "equivalent_black_carbon",
                "equivalent_black_carbon_mass_concentration",
                "ng/m^3",
            ),
        ),
    ),
    ArmAerosolInstrument(
        "aosnephdry.b1", "Dry nephelometer", "3.5", _neph("Dry")
    ),
    ArmAerosolInstrument(
        "aosnephwet.b1", "RH-scanning nephelometer", "3.4", _neph("Wet")
    ),
    ArmAerosolInstrument(
        "aoscaps3w.b1",
        "Three-wavelength cavity attenuated phase shift monitor",
        "1.2",
        (
            *(
                Channel(f"Bext_{color}", "extinction_coefficient", "Mm-1")
                for color in ("B", "G", "R")
            ),
            Channel(
                "internal_pressure", "pressure", "torr", qc=False, optional=True
            ),
            _CAPS_TEMPERATURE,
        ),
    ),
    ArmAerosolInstrument(
        "aosclap3w.c1",
        "Continuous light absorption photometer",
        "1.3",
        tuple(
            Channel(f"Ba_{color}_CLAP3W_1", "absorption_coefficient", "1/Mm")
            for color in ("B", "G", "R")
        ),
    ),
    ArmAerosolInstrument(
        "aospsap3w.b1",
        "Particle soot absorption photometer",
        "3.6",
        (
            *_PHOTOMETER,
            Channel(
                "sample_flow_rate", "volumetric_flow", "L/min", optional=True
            ),
            Channel(
                "dilution_correction_factor",
                "dilution_correction_factor",
                "unitless",
                qc=False,
                optional=True,
            ),
        ),
    ),
    ArmAerosolInstrument(
        "aostaprgb.b1",
        "Tricolor absorption photometer",
        "1.1",
        (
            *_PHOTOMETER,
            Channel(
                "sample_flow_rate",
                "volumetric_flow",
                "liter/min",
                optional=True,
            ),
            Channel(
                "active_spot_number",
                "active_spot_number",
                "count",
                qc=False,
                optional=True,
            ),
        ),
    ),
    *(
        ArmAerosolInstrument(
            f"aosccn2col{column}.b1",
            f"Dual-column CCN counter, column {column.upper()}",
            "2.13",
            (
                *_CCN,
                Channel(
                    "temp_unstable", "temperature_instability_flag", "1", False
                ),
                Channel("seconds_after_transition", "elapsed_time", "s", False),
            ),
        )
        for column in ("a", "b")
    ),
    ArmAerosolInstrument(
        "aoshtdmakappa.c1",
        "Humidified tandem differential mobility analyzer",
        "1.0",
        (
            Channel(
                "dry_diameter_setting", "dry_mobility_diameter", "nm", False
            ),
            Channel("dma_rh_avg", "relative_humidity", "%"),
            Channel("growth_factor_calculated", "peak_growth_factor", "1"),
            Channel("kappa_calculated", "hygroscopicity_parameter", "1"),
        ),
    ),
    ArmAerosolInstrument(
        "csphotaodfiltqav3.a1",
        "Cimel sun photometer, AERONET V3 Level 2.0",
        "1.1",
        tuple(
            channel
            for band in _CIMEL_BANDS_NM
            for channel in (
                Channel(f"aod_{band}", "aerosol_optical_depth", "1", False),
                Channel(f"wavelength_{band}", "wavelength", "nm", False),
            )
        ),
    ),
    ArmAerosolInstrument(
        "aoscaps.b1",
        "Single-wavelength CAPS extinction monitor",
        "1.1",
        (
            Channel("Bext_R", "extinction_coefficient", "Mm-1"),
            Channel("impactor_state", "impactor_state", "1"),
            Channel("caps_pressure", "pressure", "Pa", qc=False, optional=True),
            _CAPS_TEMPERATURE,
        ),
    ),
    ArmAerosolInstrument(
        "aaffims.b1",
        "Airborne fast integrated mobility spectrometer",
        "1.0",
        (
            Channel(
                "number_concentration",
                "reported_size_resolved_number_concentration",
                "1/cm^3",
                False,
            ),
            Channel("heated_flag", "heated_sample_flag", "1", False),
        ),
        "geometric_diameter",
        "geometric",
    ),
)
