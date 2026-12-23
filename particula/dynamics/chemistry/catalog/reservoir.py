"""Bind reviewed omitted gas terms to immutable catalog source evidence.

A declaration specifies molecules per reaction event and kinetic order.
The study separately owns concentrations and external exchange.
"""

import hashlib
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

from particula.dynamics.chemistry.binding import CH4_OH_SOURCE
from particula.dynamics.chemistry.mechanism import MCM_SPECIES_PREFIX

RESERVOIR_LOCK_FORMAT = "particula.gas-reservoir-selection/1"
MATERIAL_ISSUE = "source equation requires an external material budget"


@dataclass(frozen=True)
class GasTerm:
    """An omitted material term. Positive coefficients denote production."""

    species: str
    elements: tuple[tuple[str, int], ...]
    stoichiometry: int
    kinetic_order: int
    evidence: tuple[str, ...]
    applicability: str | None = None

    def declaration(self):
        """Return detached, JSON-compatible science for a selection lock."""
        result = dict(
            species=self.species,
            elements=dict(self.elements),
            stoichiometry=self.stoichiometry,
            kinetic_order=self.kinetic_order,
            evidence=list(self.evidence),
        )
        if self.applicability is not None:
            result["applicability"] = self.applicability
        return result


# The evaluations identify the products. Each deck supplies its own rate.
_OH_O3 = GasTerm(
    species="O2",
    elements=(("O", 2),),
    stoichiometry=1,
    kinetic_order=0,
    evidence=(
        "https://iupac-aeris.ipsl.fr/datasheets/pdf/HOx13.pdf",
        "WACCM OH_O3 https://github.com/ESCOMP/CAM/blob/"
        "405a3f21446439d8f952660f0300332d9b860279/src/chemistry/"
        "pp_waccm_tsmlt_mam4/chem_mech.in#L761",
    ),
)
_HO2_O3 = GasTerm(
    species="O2",
    elements=(("O", 2),),
    stoichiometry=2,
    kinetic_order=0,
    evidence=(
        "https://iupac-aeris.ipsl.fr/datasheets/pdf/HOx15.pdf",
        "WACCM HO2_O3 https://github.com/ESCOMP/CAM/blob/"
        "405a3f21446439d8f952660f0300332d9b860279/src/chemistry/"
        "pp_waccm_tsmlt_mam4/chem_mech.in#L755",
    ),
)

# Fingerprint each full catalog 1.0.0 row and snapshot manifest separately.
CH4_OH_ID = (
    CH4_OH_SOURCE.removesuffix("/CH4_OH") + ":catalog@"
    "c1b2d4dc00cb0cce22bda86b5be72a890f7afaffabcf08141c16ad2c5f519557/CH4_OH"
)
_CAMX = (
    "camx:CB6r5@"
    "f1954108b1fc6ad31e0cee504af09d6e79e87ecf4b3446dee86f18d1e1bf08a6"
    ":catalog@"
    "5c406f091c63fb4c42ef103b73c0efd3800a5c0d06e5886eca0c93dfdc7a0fb9"
)
_PMCAMX = (
    "pmcamx:CB05@"
    "91f8df403da9dacb29fc51df1277d6017ad88cb7ae6e5068384962db5a384a7f"
    ":catalog@"
    "4fad7e2367c907d78c3c247d9248ce2e5fa6e30f22975f054691ec1429405f75"
)
_CMAQ = (
    "cmaq:CRACMM2@"
    "f8d9629e85ec86496435697fcaaf4bb707927a860f33a190a8c24bc52aeb6c87"
    ":catalog@"
    "f779eb56f0e5da7a7f5a136fe7e982dbe11b3f80eedd3dfe7fd6d41bdb00404c"
)
_MCM = (
    "mcm:APINENE-inorganic-generic@"
    "12a7c28374b0952b27f4c132fb3761ed85238eb44012882caf7df18b30a9e9c6"
    ":catalog@"
    "ca7b21db1c2a43c6087142d4add30a05179e3dfaf66674e9c9ed7e355a519329"
)
_MCM_FULL = (
    "mcm:complete@"
    "84058353bc3a520f2b3ab1be8e6e3ea8a67218fffa20a2a7cff8f5f53c9ab278"
    ":catalog@"
    "49b25aa46ff7029740a29653afae77d84171bad6e9a48ef78784e8af5cad57ec"
)
_E3SM = (
    "e3sm:chemUCI-Linoz-v3@"
    "79287857e06646c5359ef65103296085845bd1c1e44a291627508dbee24e2b23"
    ":catalog@"
    "22157d9d64456a6f279f4bcd39f4680724fa2a9436ffa3839d3bafd32f04e018"
)
_WRF_CHEM = (
    "wrf-chem:MOZART@"
    "803fbd7ed6a016fdbeeccd2d0ed71add32037cc0b154cf3c071a1c981bd568a5"
    ":catalog@"
    "7a10086e94b8573d2332b96178a9a6dc9171215f43c0364190427a499ab1b43b"
)
_MCM_HASH = "555ff86762121d04db5c1b28cb12878128a8b2e6fb27ce9ab0088adaac395249"
_FULL_HASH = "3efb19dd668507c86f9879b14c3cff7a2693b45ec22cf2c0cfb8082d30a54ebb"
# Source snapshot and provenance manifest fingerprint for each inventory key.
_SNAPSHOTS = {
    "mcm": (_MCM, _MCM_HASH),
    "mcm-full": (_MCM_FULL, _FULL_HASH),
    "camx": (
        _CAMX,
        "00a256ff30e0587b886a8a5bf168e6e855e02041cc32925bd19a425e2c20cf5a",
    ),
    "pmcamx": (
        _PMCAMX,
        "60df6a32f3755bee662e0015e44590c7fef884d908d29581246fefb7047eb8da",
    ),
    "cmaq": (
        _CMAQ,
        "d60e03684e41b0cee960e0600353a98eef11cd50de3ecf0fdee0f029098ea079",
    ),
    "e3sm": (
        _E3SM,
        "63952be86fa8c263a2f28840434bb068090de5800ea8da86bfa61b715fb5b428",
    ),
    "waccm": (
        CH4_OH_ID.removesuffix("/CH4_OH"),
        "0647aea4d90b667c957d80061284a5d7d9849c4a1236ad08bd2e7c8e70f4572d",
    ),
    "wrf-chem": (
        _WRF_CHEM,
        "529f068d4e41f80e163bd0b2b73d97ce50b210ff11be80e41a3500736a4c2dc8",
    ),
}
_REVIEWED = {
    CH4_OH_ID: (
        "c79ea457902c942164d68c885c49dbc9e9672fe525647d549f650555e76f0c06",
        "0647aea4d90b667c957d80061284a5d7d9849c4a1236ad08bd2e7c8e70f4572d",
        GasTerm(
            species="O2",
            elements=(("O", 2),),
            stoichiometry=-1,
            kinetic_order=0,
            evidence=(
                "WACCM CH4_OH https://github.com/ESCOMP/CAM/blob/"
                "405a3f21446439d8f952660f0300332d9b860279/src/chemistry/"
                "pp_waccm_tsmlt_mam4/chem_mech.in#L900",
                "Jacob, Introduction to Atmospheric Chemistry, "
                "11.3.3 R5 and R16 https://projects.iq.harvard.edu/files/"
                "acmg/files/intro_atmo_chem_bookchap11.pdf#page=11",
            ),
            applicability=(
                "Excess O2 throughout. Rapid CH3 + O2 addition to CH3O2 "
                "is lumped into CH4 + OH. No oxygen-limited kinetics."
            ),
        ),
    ),
    # CB6r5 parameters 161–162, lsrxn1.f 41–42 and lsrate1.f.
    _CAMX + "/12": (
        "94338104009808849c66d153ed4abbdf17e7900a499e8bdc5f7dfe9358d637c7",
        "00a256ff30e0587b886a8a5bf168e6e855e02041cc32925bd19a425e2c20cf5a",
        _OH_O3,
    ),
    _CAMX + "/13": (
        "f3d660d79fe31bc7bee41bcbbf02888a36d51a226d2b4664bd259c27426e9ad1",
        "00a256ff30e0587b886a8a5bf168e6e855e02041cc32925bd19a425e2c20cf5a",
        _HO2_O3,
    ),
    # CB05 parameters 200–201, lsrxn7.f 42–43 and lsrate7.f.
    _PMCAMX + "/12": (
        "43dd59985e997bc3d9b45bd6c6cb8936c27710087cf96abb50d57c42833d072a",
        "60df6a32f3755bee662e0015e44590c7fef884d908d29581246fefb7047eb8da",
        _OH_O3,
    ),
    _PMCAMX + "/13": (
        "8349c568487304a3d45c055a00382e3cc336ff4b4cb88187a5f16b9d58dea18e",
        "60df6a32f3755bee662e0015e44590c7fef884d908d29581246fefb7047eb8da",
        _HO2_O3,
    ),
    # CRACMM2 mech_cracmm2.def 210–211. HO denotes OH.
    _CMAQ + "/R034": (
        "e72e68586cce92711dae85c17307499a7721dbed726ef7e5cc24b170ffe2b55a",
        "d60e03684e41b0cee960e0600353a98eef11cd50de3ecf0fdee0f029098ea079",
        _OH_O3,
    ),
    _CMAQ + "/R035": (
        "0d1e3946927575b7eb34160f173675d447246bda3ee24f7c55aa3a504193d153",
        "d60e03684e41b0cee960e0600353a98eef11cd50de3ecf0fdee0f029098ea079",
        _HO2_O3,
    ),
    # MCM 3.3.1 APINENE KPP line 409.
    _MCM + "/14": (
        "76fd7e1d11851953637ba59248eb6bac1d66e90ed0eaaf4e32121a0b8a5e515b",
        _MCM_HASH,
        _OH_O3,
    ),
    # MCM 3.3.1 complete KPP line 6259.
    _MCM_FULL + "/14": (
        "fcef69bad8e827608eb0f091165fbc2111dbbc16806f5e9347f72027c9ecc0a0",
        _FULL_HASH,
        _OH_O3,
    ),
}


# Reviewed against the York KPP, species and constants files. Each line
# pins the complete installed row (including the full ID), grouped by
# snapshot to avoid repeating the long source and provenance digests.
_PEROXY_SHA256 = (
    "7fd236203c25f418b5ede9479928ae7321dca2a4de47e9a1b3b3ae9eafc737d6"
)


@cache
def _peroxy_term(branch: str) -> GasTerm:
    pathway, group = branch.split("-")
    evidence: tuple[str, ...] = (
        "MCM 3.3.1 https://mcm.york.ac.uk/MCM/about/construction",
        f"Jenkin et al. {pathway} https://doi.org/10.5194/acp-19-7691-2019",
    )
    if group == "S":
        evidence += (
            "MCM sulfur peroxy analogy, reactions 73, 74, 78, 91, 92, 96 "
            "https://doi.org/10.5194/acp-24-3329-2024",
        )
    elif group in ("isomer", "pooled"):
        evidence += (
            "Isoprene, including ISOPCO isomerisation and shared "
            "hydroperoxides https://doi.org/10.5194/acp-15-11433-2015",
        )
    return GasTerm("O2", (("O", 2),), 1, 0, evidence)


_PRODUCTS_SHA256 = (
    "4107854e861c533f57c6e810e3fa98715307741e999bea25c9071142a541e220"
)
_IUPAC = "Atkinson et al. https://doi.org/10.5194/acp-4-1461-2004"
_AROMATICS = "Jenkin et al. https://doi.org/10.5194/acp-3-181-2003"
_SULFUR = "Jacob et al. Table A1 https://doi.org/10.5194/acp-24-3329-2024"
_PRODUCT_EVIDENCE = {
    "O-NO2": (f"{_IUPAC} reaction 32",),
    "NO2-O3": (f"{_IUPAC} reaction 58",),
    "NO2-NO3": ("Cantrell et al. https://doi.org/10.1029/JD095iD12p20531",),
    "HO2-NO3": (f"{_IUPAC} reaction 48, OH channel (2)",),
    "phenoxy-O3": (f"{_AROMATICS} reaction (4), phenoxy analogy",),
    "phenoxy-HO2": (
        f"{_AROMATICS} p. 188, trialkylphenol regeneration",
        "Phenoxy H transfer https://doi.org/10.5194/acp-25-199-2025 "
        "section 6.1",
    ),
    "S-loss": (f"{_SULFUR} reverse O2 addition pairs 39/56, 52/79, 70/97",),
    "CH3S-O3": (
        f"{_SULFUR} reaction 38",
        "CH3SO channel https://doi.org/10.5194/acp-11-293-2011",
    ),
    "CH3SO2-O3": (
        f"{_SULFUR} reaction 68",
        "Table 1 https://doi.org/10.5194/acp-3-487-2003",
    ),
    "CH3SO3-HO2": (
        f"{_SULFUR} reaction 82",
        "MSA and O2 https://doi.org/10.1021/cr020529+",
    ),
    "isoprene": (
        "Jenkin et al. Table S1 https://doi.org/10.5194/acp-15-11433-2015",
    ),
}


@cache
def _product_term(branch: str) -> GasTerm:
    evidence = (
        "MCM 3.3.1 https://mcm.york.ac.uk/MCM/about/construction",
        *_PRODUCT_EVIDENCE[branch],
    )
    return GasTerm("O2", (("O", 2),), 1, 0, evidence)


def _mcm_pins(name, expected_hash, term_for):
    return _pins(f"mcm_{name}.tsv", expected_hash, term_for)


def _pins(
    filename, expected_hash, term_for
) -> dict[str, tuple[str, str, GasTerm]]:
    """Read a fixed allowlist independently of any installed catalog."""
    data = files(__package__).joinpath(filename).read_text("ascii")
    if hashlib.sha256(data.encode("ascii")).hexdigest() != expected_hash:
        raise ValueError(f"invalid reservoir inventory {filename}")
    pins = {}
    for line in data.splitlines():
        key, label, branch, digest = line.split("\t")
        snapshot, provenance = _SNAPSHOTS[key]
        pins[f"{snapshot}/{label}"] = digest, provenance, term_for(branch)
    return pins


@cache
def _peroxy_pins() -> dict[str, tuple[str, str, GasTerm]]:
    return _mcm_pins("peroxy", _PEROXY_SHA256, _peroxy_term)


@cache
def _product_pins() -> dict[str, tuple[str, str, GasTerm]]:
    return _mcm_pins("products", _PRODUCTS_SHA256, _product_term)


_UPTAKE_SHA256 = (
    "b5cbed8687a72bcb29fababb12bc92f6d64cbdcf308bfcb7a4fa49fc8f5d5b60"
)
_PROTOCOL = "Saunders et al. https://doi.org/10.5194/acp-3-161-2003"
_UPDATE = "Bloss et al. https://doi.org/10.5194/acp-5-641-2005"
_ISOPRENE = "Jenkin et al. https://doi.org/10.5194/acp-15-11433-2015"
_OXIDE = (
    "Carter, generic RCHOO cleavage analogy B' "
    "https://intra.engr.ucr.edu/~carter/pubs/s99txt.pdf#page=144"
)
# Counts follow the mapped pathway, including O2 incorporated before
# rearrangement. A branch is a single alternative, never a sum of yields.
_UPTAKE: dict[str, tuple[int, str, *tuple[str, ...]]] = {
    "abstraction": (1, "NO3 abstraction and radical capture", _PROTOCOL),
    "formyl": (1, "HCO oxidation (3)", _PROTOCOL),
    "alkene": (1, "OH or NO3 addition and radical capture", _PROTOCOL),
    "enol": (1, "enol addition and hydroxy radical oxidation (6)", _PROTOCOL),
    "alkoxy": (1, "alkoxy scission (22) and O2 trapping (2)", _PROTOCOL),
    "hydroxy": (
        1,
        "scission (22) and hydroxy radical oxidation (6)",
        _PROTOCOL,
    ),
    "acyl-OH": (1, "acyl CO loss and hydroxy radical oxidation (6)", _PROTOCOL),
    "CO": (1, "CO elimination and radical capture (2, 8)", _PROTOCOL),
    "transfer": (1, "1,5 H shift and oxidation (23, 2, 6)", _PROTOCOL),
    "formyl-shift": (
        1,
        "aldehyde H transfer and acyl capture (25, 26) by analogy",
        _PROTOCOL,
        "https://doi.org/10.5194/acp-12-5275-2012",
    ),
    "oxidation": (1, "rapid alkoxy oxidation (21), lumped KDEC", _PROTOCOL),
    "carbonyl-oxide": (1, "OH and CO loss then O2 capture", _OXIDE, _PROTOCOL),
    "CH2OO": (
        1,
        "excited CH2OO to OH and HCO then (3)",
        "https://doi.org/10.1039/D3EA00094J",
        _PROTOCOL,
    ),
    "glyoxal-oxide": (
        1,
        "HCO-CHOO cleavage to OH, CO and HCO, then HCO oxidation (3)",
        "Carter, Table 40 https://intra.engr.ucr.edu/~carter/pubs/s99txt.pdf#page=147",
        _PROTOCOL,
    ),
    "formyl-oxide": (
        1,
        "MGLYOO acetylperoxy formation via CO loss and O2 capture "
        "by analogy to (8). Initial OH formation unresolved.",
        _PROTOCOL,
    ),
    "hydroperoxide": (
        1,
        "carbonyl oxide via vinyl hydroperoxide (18-20)",
        _PROTOCOL,
    ),
    "ozone-retained": (
        1,
        "furanone ozonolysis with OH loss and O2 capture, no CO loss",
        _UPDATE,
        _PROTOCOL,
    ),
    "ozone": (
        1,
        "furanone ozonolysis and radical capture",
        _UPDATE,
        _OXIDE,
        _PROTOCOL,
    ),
    "phenol": (1, "hydroxyarene and HO2", _AROMATICS, _UPDATE),
    "bicyclic": (
        2,
        "O2 bridge formation and second O2 capture",
        _AROMATICS,
        _UPDATE,
    ),
    "epoxide": (
        2,
        "epoxy-oxy route via peroxy and HO2 formation",
        _AROMATICS,
    ),
    "bridge": (1, "peroxide bridge opening to HO2", _AROMATICS, _PROTOCOL),
    "pooled-split": (
        1,
        "representative bicyclic alkoxy splits to HO2",
        _AROMATICS,
        _UPDATE,
    ),
    "anhydride": (
        1,
        "anhydride formation and H or alkyl capture",
        _UPDATE,
        _PROTOCOL,
    ),
    "oxirane": (
        1,
        "epoxyalkyl ring opening and O2 trapping",
        _AROMATICS,
        _PROTOCOL,
    ),
    "oxirane-NO": (
        1,
        "NO propagation (11a), ring scission (22) and (2)",
        _PROTOCOL,
    ),
    "ester": (
        1,
        "methyl formate rearrangement and HCO oxidation",
        "https://doi.org/10.1021/jp0041398",
        _PROTOCOL,
    ),
    "furan": (
        1,
        "3-methylfuran ring opening to dialdehyde and HO2. "
        "Unit model yield may overestimate dialdehyde at high NO (2.2.6).",
        _ISOPRENE,
        "Strollo and Ziemann https://doi.org/10.1016/j.atmosenv.2013.05.033",
    ),
    "sulfone": (
        1,
        "NO propagation then (CH3)2S(OH)O + O2 to DMSO2 and HO2. "
        "MCM assigns this fate to the entire NO channel. Keep KRO2NO.",
        "Chen and Jang, Tables S2 (79) and S1 (6), competing (5) "
        "https://acp.copernicus.org/articles/12/10257/2012/"
        "acp-12-10257-2012-supplement.pdf",
        f"{_SULFUR} reaction 24 (different coefficient)",
    ),
    "methyl-S": (1, "sulfur fragmentation and CH3 capture", _SULFUR, _PROTOCOL),
    "isoprene": (1, "isoprene branches in Table S1", _ISOPRENE),
    "isoprene-double": (2, "successive O2 additions in Figs S1-S2", _ISOPRENE),
    "HPALD": (1, "OH addition and regeneration in Fig. 9", _ISOPRENE),
    "HPALD-NO3": (
        1,
        "NO3 abstraction and acyl pathway of Fig. 9",
        _ISOPRENE,
        _PROTOCOL,
    ),
    "vinylperoxy": (1, "vinylperoxy fragmentation in Fig. 6", _ISOPRENE),
    "vinyl-double": (
        2,
        "vinyl oxidation (7) then formyl or acetyl oxidation",
        _OXIDE,
        _PROTOCOL,
    ),
}


@cache
def _uptake_term(branch: str) -> GasTerm:
    count, pathway, *sources = _UPTAKE[branch]
    return GasTerm(
        species="O2",
        elements=(("O", 2),),
        stoichiometry=-count,
        kinetic_order=0,
        evidence=(
            "MCM 3.3.1 https://mcm.york.ac.uk/MCM/about/construction",
            pathway,
            *sources,
        ),
        applicability=(
            "Excess O2 throughout. Isolated lumped source law with rapid "
            "oxygen chemistry. No oxygen-limited kinetics."
        ),
    )


@cache
def _uptake_pins() -> dict[str, tuple[str, str, GasTerm]]:
    return _mcm_pins("uptake", _UPTAKE_SHA256, _uptake_term)


@cache
def _uptake_sources() -> frozenset[str]:
    """Recover the exact KPP IDs retained by serialized native reactions."""
    return frozenset(
        rid.partition(":catalog@")[0] + "/" + rid.rsplit("/", 1)[1]
        for rid in _uptake_pins()
    )


_HOST_SHA256 = (
    "d73251b9dc84f354e969257cdc0f0e6dae46876bc25eafb2ad2d7496640bc97f"
)
_ORGANIC = "Atkinson et al. https://doi.org/10.5194/acp-6-3625-2006"
_JPL_15 = "JPL 15-10 Table 1-1 https://jpldataeval.jpl.nasa.gov/"
_JPL_92 = "JPL 92-20 https://ntrs.nasa.gov/citations/19930013935"
_CB05 = "CB05 report https://www.camx.com/Files/CB05_Final_Report_120805.pdf"
_THIRD_BODY = (
    "At fixed composition, low-pressure capture slows with pressure squared."
)
# Signed O2 per event for transport model rows outside MCM, then the source
# caveat or the lumped capture step, then evidence. The printed products and
# rate stay with each deck. A term closes atoms, not branching.
_HOST: dict[str, tuple[int, str | None, *tuple[str, ...]]] = {
    "HO2-O": (1, None, f"{_IUPAC} reaction 16"),
    "NO2-O": (1, None, f"{_IUPAC} reaction 32"),
    "NO3-O": (1, None, f"{_IUPAC} reaction 34"),
    "NO2-O3": (1, None, f"{_IUPAC} reaction 58"),
    "NO3-NO3": (1, None, f"{_JPL_15} entry C25"),
    "HO2-NO3-OH": (
        1,
        "Assigns the total rate to OH + NO2 + O2. IUPAC recommends no "
        "branching ratio against HNO3 + O2.",
        f"{_IUPAC} reaction 48, OH channel (2)",
    ),
    "HO2-NO3-HNO3": (
        1,
        "Assigns the total rate to HNO3 + O2. IUPAC recommends no branching "
        "ratio, but the most direct study it cites found almost entirely "
        "OH + NO2 + O2.",
        f"{_IUPAC} reaction 48, HNO3 channel (1)",
    ),
    "NO2-NO3": (
        1,
        "JPL 92-20 calls this channel not firmly established. Its rate is "
        "inferred from N2O5 studies.",
        f"{_JPL_15} entry C24",
        f"{_JPL_92} note C21",
    ),
    "NO3-O3": (
        2,
        "O2 products are inferred, not measured. Given NO2, 2 O2 is the only "
        "exothermic assignment of the other four O atoms. No evaluated "
        "product study was found.",
        f"{_CB05} attributes the rate to Hjorth et al. "
        "https://doi.org/10.1002/kin.550240107",
    ),
    "HCHO-NO3": (
        -1,
        "HCO + O2 forms CO + HO2.",
        f"{_ORGANIC} reactions 71 and 95",
    ),
    "HCHO-O": (
        -1,
        "HCO + O2 forms CO + HO2. JPL 92-20 reports a possible, unconfirmed "
        "30% H + HCO2 channel.",
        f"{_JPL_92} note D22",
        f"{_ORGANIC} reaction 95",
    ),
    "CH3O2-NO": (
        -1,
        "CH3O + O2 forms CH2O + HO2. CH3O + NO can compete near ppm NO.",
        f"{_ORGANIC} reactions 120 and 100",
    ),
    "CH3O2-radical": (
        -1,
        "Self-reaction releases one O2, then each CH3O + O2 forms "
        "CH2O + HO2. Radical branch only.",
        f"{_ORGANIC} reactions 139 and 100",
    ),
    "CH3O2-total": (
        -1,
        "Self-reaction releases one O2, then each CH3O + O2 forms "
        "CH2O + HO2. The source assigns the total rate to this radical "
        "branch. IUPAC gives a 0.37 share at 298 K.",
        f"{_ORGANIC} reactions 139 and 100",
    ),
    "O1D-CH4-OH": (
        -1,
        f"CH3 + O2 + M forms CH3O2. {_THIRD_BODY}",
        f"{_ORGANIC} data sheet II.A1.2 channel (1), reaction 86",
    ),
    "O1D-CH4-H": (
        -1,
        "CH3O or CH2OH + O2 forms CH2O + HO2. The listed H stays separate.",
        f"{_ORGANIC} data sheet II.A1.2 channel (2), reactions 97 and 100",
    ),
    "O1D-H2": (
        -1,
        f"H + O2 + M forms HO2. {_THIRD_BODY}",
        f"{_IUPAC} reactions 18 and 14",
    ),
}


@cache
def _host_term(branch: str) -> GasTerm:
    count, note, *evidence = _HOST[branch]
    if count < 0:
        note = (
            f"Excess O2 throughout, with rapid lumped capture. {note} "
            "No oxygen-limited kinetics."
        )
    return GasTerm("O2", (("O", 2),), count, 0, tuple(evidence), note)


@cache
def _host_pins() -> dict[str, tuple[str, str, GasTerm]]:
    return _pins("host_oxygen.tsv", _HOST_SHA256, _host_term)


@cache
def _host_uptake_sources() -> frozenset[str]:
    """Recover native reaction IDs that need the excess O2 lock."""
    return frozenset(
        rid.partition(":catalog@")[0] + "/" + rid.rsplit("/", 1)[1]
        for rid, (_, _, term) in _host_pins().items()
        if term.stoichiometry < 0
    )


def requires_excess_oxygen(source_id: str) -> bool:
    """Restrict direct binding even when a selection lock is absent."""
    if source_id.startswith(("mcm-correction:", MCM_SPECIES_PREFIX)):
        from particula.dynamics.chemistry.catalog.corrections import (
            uptake_prefixes,
        )

        return source_id.startswith(uptake_prefixes())
    if source_id.startswith("mcm:"):
        return source_id in _uptake_sources()
    return source_id == CH4_OH_SOURCE or (
        source_id.startswith(("cmaq:", "e3sm:", "waccm:", "wrf-chem:"))
        and source_id in _host_uptake_sources()
    )


def oxygen_uptake(selection):
    """Identify negative O2 terms in a validated lock or channel report."""
    term = selection.get("reservoir")
    return (
        term is not None
        and term["species"] == "O2"
        and term["stoichiometry"] < 0
    )


def reviewed_term(record, manifest):
    """Match exact released evidence, never a formula or an atom deficit."""
    from particula.dynamics.chemistry.catalog.store import _fingerprint

    rid = record["id"]
    match = _REVIEWED.get(rid)
    if match is None and isinstance(rid, str):
        if rid.startswith((_MCM + "/", _MCM_FULL + "/")):
            match = (
                _peroxy_pins().get(rid)
                or _product_pins().get(rid)
                or _uptake_pins().get(rid)
            )
        else:
            match = _host_pins().get(rid)
    if match is None:
        return None
    row_hash, snapshot_hash, term = match
    if (
        _fingerprint(record) != row_hash
        or _fingerprint(manifest) != snapshot_hash
    ):
        raise ValueError(
            "reservoir source record or provenance differs from release"
        )
    # A reviewed material term cannot replace a missing source law or
    # override a different conversion policy, even with cached kinetics.
    if (
        record["reason"]
        or record["native_issue"] != MATERIAL_ISSUE
        or record["requires_closed_oxygen"]
        or record["kinetics"] is None
    ):
        return None
    # The first export diagnostic can hide other source dependencies.
    # Inspect the unmodified channel, then check the proposed conversion
    # before offering the term, including when loading an offline lock.
    from particula.dynamics.chemistry.catalog.native import _reservoir_mechanism
    from particula.dynamics.chemistry.catalog.requirements import (
        _material_only,
    )

    if not _material_only(record, manifest):
        return None
    try:
        _reservoir_mechanism(record, term)
    except (ValueError, OverflowError):
        return None
    return term


def discovery(record, manifest):
    """Describe opt-in and required inputs without choosing an owner."""
    term = reviewed_term(record, manifest)
    if term is None:
        return {}
    name = term.species
    extra = ""
    if requires_excess_oxygen(record["source_id"]):
        extra = (
            " Export a lock and set inputs.accept_excess_oxygen=true in "
            "bind_closed_box. Supply more O2 than the maximum demand "
            "from net reactant losses in mol/m³. Only O2 may be maintained. "
            "Keep all O2 targets positive."
        )
    return dict(
        reservoir_option=dict(
            declaration=term.declaration(),
            selection=f"select this channel alone with --reservoir {name}",
            inputs=f"provide {name} initial concentration, molar mass and "
            "saturation ratio. Evolve it or use GasChemistry prescribed "
            "or forcing.targets." + extra,
        )
    )


def select_term(lock, name):
    """Require one eligible channel and one unambiguous material policy."""
    if lock["close_oxygen"] is not False or len(lock["reactions"]) != 1:
        raise ValueError(
            "reservoir requires an isolated channel without --close-oxygen"
        )
    (record,) = lock["reactions"]
    term = reviewed_term(record, lock["snapshots"][record["snapshot"]])
    if term is None or not isinstance(name, str) or name != term.species:
        raise ValueError("no reviewed reservoir for this selection and gas")
    return term


def locked_term(lock):
    """Recompute the scientific declaration even for a rechecksummed lock."""
    from particula.dynamics.chemistry.catalog.store import _json

    if lock["format"] != RESERVOIR_LOCK_FORMAT:
        if "reservoir" in lock:
            raise ValueError("unexpected reservoir in ordinary selection")
        return None
    if (
        set(lock)
        != {
            "format",
            "snapshots",
            "reactions",
            "close_oxygen",
            "reservoir",
            "sha256",
        }
        or not isinstance(lock["reactions"], list)
        or not isinstance(lock["snapshots"], dict)
        or len(lock["snapshots"]) != 1
    ):
        raise ValueError("invalid reservoir selection")
    declaration = lock.get("reservoir")
    if not isinstance(declaration, dict):
        raise ValueError("missing reservoir declaration")
    try:
        term = select_term(lock, declaration.get("species"))
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid reservoir source record") from exc
    if _json(declaration) != _json(term.declaration()):
        raise ValueError("reservoir differs from reviewed declaration")
    return term
