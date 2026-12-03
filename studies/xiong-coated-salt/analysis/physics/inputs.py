"""Custom sulfonate ions on the pinned AIOMFAC methanesulfonate parameter set."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
from particula_aiomfac import AIOMFACModel, MixtureSpec
from particula_aiomfac.model import _tables

RHO = {"AS": 1770.0, "NaCl": 2165.0}
K_SALT = {"AS": 0.56, "NaCl": 1.33}
K_ORG = {2: 0.37, 7: 0.24}
T = 298.15


def prepare(host, chain, tail=1.0, pair_delta=0.0):
    salt = {202: 1, 242: 1} if host == "NaCl" else {204: 2, 261: 1}
    donor = AIOMFACModel.prepare(
        MixtureSpec(
            {"water": {16: 1}, "sodium_sulfonate": {202: 1, 249: 1}, host: salt}
        )
    )
    idx = donor.ions.index(249)
    t = _tables()
    extra = chain - 1
    counts = np.pad(donor.counts, ((0, 0), (0, 1)))
    lane = 1 + idx
    counts[lane, -1] = extra
    q = np.r_[donor.q, t["SR_QQ"][1]]
    volume = donor.volume.copy()
    volume[lane] += extra * t["SR_RR"][1]
    inter = np.pad(donor.interaction, ((0, 1), (0, 1)))
    w, a = t["NKTAB"][15] - 1, t["NKTAB"][1] - 1
    inter[0, -1] = tail * t["ARR"][w, a]
    inter[-1, 0] = tail * t["ARR"][a, w]
    molar_mass = donor.salt_mw + donor.stoich[:, idx] * extra * t["GroupMW"][1] * 0.001
    label = 300 + chain
    bp = tuple(v.copy() for v in donor.bpair)
    bp[0][:, idx - donor.ncation] += pair_delta * extra / 6
    trial = replace(
        donor,
        ions=tuple(label if i == 249 else i for i in donor.ions),
        pairs=tuple((c, label if a == 249 else a) for c, a in donor.pairs),
        estimated_pairs=tuple(
            (c, label if a == 249 else a) for c, a in donor.estimated_pairs
        ),
        counts=counts,
        q=q,
        area=counts @ q,
        volume=volume,
        salt_mw=molar_mass,
        interaction=inter,
        bpair=bp,
    )
    assert np.all(trial.stoich @ trial.charge == 0)
    return trial


def masses(host, v, g, organic_scale=1.0):
    water, org, salt = np.broadcast_arrays(
        997.0 * (np.asarray(g) ** 3 - 1),
        v * 1300.0 * np.asarray(organic_scale),
        RHO[host] * (1 - v),
    )
    return np.stack([water, org, salt], axis=-1)


def log_aw(model, mass, temperature=T):
    res = model.evaluate(mass, temperature)
    return res.neutral_log_coefficients[..., 0] + np.log(
        res.neutral_mole_fractions[..., 0]
    )


def equilibrium(model, mass, temperature):
    # Reciprocal ion-basis conversion indexes pinned masses by numeric ID.
    # Provide the analytical anion mass for our private identifier as well.
    tables = _tables()
    label = next(i for i in model.ions if i > 300)
    mw = model.salt_mw[0] * 1000 - tables["SMWC"][1]
    a = np.pad(
        tables["SMWA"], (0, label - 240 - len(tables["SMWA"])), constant_values=np.nan
    )
    a[label - 241] = mw
    with patch(
        "particula_aiomfac.reciprocal._tables", return_value={**tables, "SMWA": a}
    ):
        return model.phase_equilibrium(mass, temperature, water_index=0)
