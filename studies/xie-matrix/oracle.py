"""Independent standard-library solution for a uniformly loaded sphere.

Solve the continuum diffusion equation in Laplace space with the finite
reservoir boundary condition. No Particula, discrete shells, or eigenvectors.
"""

from cmath import sqrt, tanh
from math import comb, exp, fsum, log, pi


def collision(mass=5.0, radius=1e-7, alpha=1.0, molar_mass=0.16214):
    """Gas transfer coefficient in s^-1 at 298 K and 1013 hPa."""
    speed = (8 * 8.31446261815324 * 298 / (pi * molar_mass)) ** 0.5
    kn = 3e-5 / (speed * radius)
    beta = (1 + kn) / (
        1 + (0.283 / 0.75 + 4 / (3 * alpha)) * kn + 4 * kn**2 / (3 * alpha)
    )
    return 3 * mass * 1e-9 * 1e-5 * beta / (1300 * radius**2)


def invert(transform, t, a=22.0, terms=36, tail=28):
    """Euler-averaged Fourier series on a Bromwich line Re(s) = a/(2t)."""
    sums = []
    total = transform(a / (2 * t)).real / 2
    for j in range(1, terms + tail + 1):
        total += (-1) ** j * transform((a / 2 + 1j * pi * j) / t).real
        if j >= terms:
            sums.append(total)
    return (
        exp(a / 2)
        / t
        * fsum(comb(tail, i) * v for i, v in enumerate(sums))
        / 2**tail
    )


def pulse(
    t,
    c,
    db=None,
    mass=5.0,
    radius=1e-7,
    alpha=1.0,
    loss=0.0,
    molar_mass=0.16214,
    **kwargs,
):
    """Independent gas escape and particle uptake by direct transformation."""
    k = collision(mass, radius, alpha, molar_mass)
    q = c / mass

    def transformed(s, p, g):
        # P = p/s + H(S - p/s), where S is the surface tracer per mass.
        if db is None:
            h = 1.0
        else:
            x = sqrt(s * radius**2 / db)
            h = 3 * (x / tanh(x) - 1) / x**2
        # sP - p = k(G - q S) and (s+loss)G - g = p - sP
        increment = (
            k
            * (g / (s + loss) - q * p / s)
            / (s + k * s / (s + loss) + k * q / h)
        )
        gas = (g - s * increment) / (s + loss)
        return gas if p else increment

    return tuple(
        invert(lambda s: transformed(s, p, 1 - p), t, **kwargs) for p in [1, 0]
    )


def match(c, c_high=13.0, t=900.0, **kwargs):
    """Match continuum escape by independent bisection in log diffusion."""
    target = pulse(t, c, **kwargs)[0]
    left, right = -24.0, -15.0
    for _ in range(55):
        mid = (left + right) / 2
        if pulse(t, c_high, 10**mid, **kwargs)[0] < target:
            left = mid
        else:
            right = mid
    db = 10**mid
    assert abs(pulse(t, c_high, db, **kwargs)[0] - target) < 1e-9
    return db


def exposure(c, mass=10.0, end=1200.0, loss=1 / 600):
    """Mean particle and gas fractions from the two scalar decay rates."""
    from math import expm1

    k = collision(mass)
    back = c * k / mass
    total = k + back + loss
    gap = (total**2 - 4 * loss * back) ** 0.5
    fast = (total + gap) / 2
    slow = loss * back / fast

    def mean(rate):
        return -expm1(-rate * end) / (rate * end) if rate else 1.0

    p = k / gap * (mean(slow) - mean(fast))
    terminal = k / gap * (exp(-slow * end) - exp(-fast * end))
    g = back * p / k + terminal / (k * end)
    return p, g


def retention(c, a, initial, rate=0.43, hours=3.0, pieces=3000):
    """Independent RK4 plume solution, alpha from initial-slope matching."""
    # Match the low-K case by fixing the per-mass gas conductance.
    low = 1 / (1 / c + (1 / a - 1) / 5.0)
    growth = collision(1.0) * low / (a * c)

    def rhs(t, active):
        mass = initial * exp(-rate * t / 3600)
        return growth * (a * mass * (a + c / initial - active) - c * active)

    value = a
    dt = hours * 3600 / pieces
    for i in range(pieces):
        t = i * dt
        k1 = rhs(t, value)
        k2 = rhs(t + dt / 2, value + dt * k1 / 2)
        k3 = rhs(t + dt / 2, value + dt * k2 / 2)
        k4 = rhs(t + dt, value + dt * k3)
        value += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return 1 - a + value


def demonstration():
    """Recompute the reported reversal and assay signal without any dependencies."""
    from statistics import NormalDist

    for low in (10**0.68, 10**0.72):
        a = 1 / (1 + 5 * (1 / low - 1 / 13))
        print("K, mobile fraction", low, a)
        for initial in (5.0, 50.0):
            r1 = retention(low, 1.0, initial)
            r2 = retention(13.0, a, initial)
            print(
                "M0, R(literal), R(blocked), difference",
                initial,
                r1,
                r2,
                r2 - r1,
            )
        p, g = exposure(low)
        sd = (5 * (0.02**2 + 0.05**2 / 8)) ** 0.5
        normal = NormalDist()
        cutoff = 0.01 + normal.inv_cdf(0.96) * sd
        power = normal.cdf((p - g - cutoff) / sd)
        print("mean P, G, score, cutoff, power", p, g, p - g, cutoff, power)


def pressure_test(workbook):
    """Independent hot count using formula strings and column AB, not AA."""
    import re
    from xml.etree import ElementTree
    from zipfile import ZipFile

    with ZipFile(workbook) as z:
        ss = [
            "".join(a.itertext())
            for a in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        data = ElementTree.fromstring(z.read("xl/worksheets/sheet2.xml"))
    seen = 0
    above = 0
    candidates = {"W1c": {}, "F11": {}}
    for row in data.findall(".//{*}row")[1:]:
        raw = {
            cell.get("r").rstrip("0123456789"): cell.findtext("{*}v")
            for cell in row
        }
        if not raw.get("E"):
            continue
        formula = ss[int(raw["E"])]
        if "N" in formula:
            continue
        atoms = {
            a: int(b or 1) for a, b in re.findall(r"([A-Z])([0-9]*)", formula)
        }
        assert set(atoms) <= set("CHO")
        ratio = atoms["C"] + 0.25 * atoms.get("H", 0) - 0.5 * atoms.get("O", 0)
        c = 10 ** float(raw["AB"])
        p = c * 8.314 * 298 / (1e6 * float(raw["J"]))
        t = 1 / (
            1 / 298
            - 8.3145e-3 * log(0.21 * 101325 / (p * ratio)) / float(raw["Z"])
        )
        label = ss[int(raw["B"])]
        if label in candidates and 298 <= t <= 623:
            candidates[label][formula] = c
            if formula == "C7H6O4":
                print(label, row.get("r"), c, t)
        above += int(t > 623)
        seen += 1
    print("Above 623 K and CHO rows", above, seen)
    assert (above, seen) == (251, 1418)
    contrast(*candidates.values())


def contrast(wood, board):
    """Independent check of tracer selection directly from workbook rows."""
    from statistics import median

    shared = sorted(wood.keys() & board.keys())
    assert len(shared) == 45
    q = [abs(log(wood[i] / board[i], 10)) for i in shared if i != "C6H10O5"]
    print(
        "Other shared formulas, median shift, above decade",
        len(q),
        median(q),
        sum(x > 1 for x in q),
    )

    def difference(a, b, m, s):
        return abs(m / (m + a * s) - m / (m + b * s))

    def worst(a, b, m, n):
        # Each curve has an interior maximum. The lower envelope over s
        # of the better measurement occurs at an endpoint or a crossing.
        s = (m * n / (a * b)) ** 0.5
        cases = [0.001, 1.0]
        if 0.001 < s < 1.0:
            cases.append(s)
        return min(max(difference(a, b, h, z) for h in (m, n)) for z in cases)

    ranking = []
    for label in shared:
        a, b = wood[label], board[label]
        # Independent search over a logarithmic grid of attainable loadings.
        masses = [50 ** (i / 100) for i in range(101)]
        first = max(worst(a, b, m, m) for m in masses)
        second = max(
            worst(a, b, m, n) for j, m in enumerate(masses) for n in masses[j:]
        )
        ranking.append((second, first, label))
    print("Two loadings, single, formula", sorted(ranking, reverse=True)[:3])
    a, b = wood["C7H6O4"], board["C7H6O4"]
    print(
        "Ratio, one exact, two rounded",
        b / a,
        worst(a, b, (a * b * 0.001) ** 0.5, (a * b * 0.001) ** 0.5),
        worst(a, b, 2.5, 50),
    )
    assert max(ranking)[2] == "C7H6O4"
    assert (
        abs(b / a - 766.781) < 0.002
        and abs(worst(a, b, 2.5, 50) - 0.7527073) < 1e-6
    )

    def reciprocal(k, board_k, t):
        # Laplace inversion with losses, then independent K limits.
        lower = []
        upper = []
        for m in [2.5, 50.0]:

            def observed(c):
                return pulse(t, c, mass=m, loss=1 / 1800, molar_mass=0.15412)

            e = observed(board_k)[0] - 0.06
            u = observed(k)[1] - 0.06
            lower.append(m * max(e, 0) / (1 - e))
            if u > 0:
                upper.append(m * (1 - u) / u)
        return max(lower) / min(upper) if upper else 0.0

    for t in (600.0, 1200.0):
        result = min(
            reciprocal(a * z, b * z, t)
            for z in (10 ** (-3 + i / 100) for i in range(301))
        )
        print(
            "Time, minimum lower, common K=13 upper",
            t,
            result,
            1 / reciprocal(13.0, 13.0, t),
        )
        assert abs(result - (3.294836 if t == 600 else 1.147471)) < 1e-5


def paired_window(c, mass, wall_minutes, start, end, alpha=1.0):
    """Analytic mean particle signal for a pure particle impulse, times in s."""
    k = collision(mass, alpha=alpha)
    release = k * c / mass

    def average(rate):
        if rate == 0:
            return 1.0
        return (exp(-rate * start) - exp(-rate * end)) / (rate * (end - start))

    if wall_minutes == -1:
        return average(release)
    loss = 1 / (60 * wall_minutes) if wall_minutes else 0
    total = k + release + loss
    fast = 0.5 * (total + (total**2 - 4 * release * loss) ** 0.5)
    slow = release * loss / fast
    weight = (release - slow) / (fast - slow)
    return weight * average(fast) + (1 - weight) * average(slow)


def independent_pulses():
    """Check the release match and opposite-phase predictions at all plot times."""
    from math import expm1

    low = 10**0.68
    mass = 5.0
    a = 1 / (1 + mass * (1 / low - 1 / 13))
    # Matching initial G production fixes the gas conductance in the rival.
    k1 = collision(mass)
    k2 = k1 * low / (13 * a)
    left, right = 0.01, 1.0
    for _ in range(64):
        middle = (left + right) / 2
        if collision(mass, alpha=middle) < k2:
            left = middle
        else:
            right = middle
    assert abs(middle - 0.5458394) < 1.0e-7
    for t in range(901):
        e = low / (low + mass) * -expm1(-k1 * (1 + low / mass) * t)
        f = a * 13 / (a * mass + 13) * -expm1(-k2 * (a + 13 / mass) * t)
        assert abs(e - f) < 1.0e-14
    print(
        "15 min, released from particles and taken up from gas",
        e,
        f,
        e * mass / low,
        f * mass / 13,
    )
    assert (
        abs(e - 0.488852) < 1.0e-6
        and abs(e * mass / low - f * mass / 13 - 0.322658) < 1.0e-6
    )

    # Freeze the slow particles. Integrate the fast population with
    # an integrating factor and Simpson quadrature in physical time.
    b = a * low / 13
    end = 10800.0
    dilution = 0.43 / 3600

    def host(t):
        return mass * exp(-dilution * t)

    def survival(t):
        integral = low * (end - t) + b * (host(t) - host(end)) / dilution
        return exp(-k1 * integral / mass)

    def kernel(t):
        return (k1 / mass) * b * host(t) * survival(t)

    dt = end / 10000
    coeff = (
        dt
        / 3
        * (
            kernel(0)
            + kernel(end)
            + fsum(
                (4 if i % 2 else 2) * kernel(i * dt) for i in range(1, 10000)
            )
        )
    )
    final = 1 - b + b * survival(0) + (b + low / mass) * coeff
    print("Frozen case at common initial G/P", low / mass, final)
    assert abs(final - 0.8507316) < 1.0e-7


def capacity_check():
    """Read the finite-dose means and vary two distinct error budgets."""
    import csv
    import io
    from math import hypot
    from pathlib import Path
    from statistics import NormalDist
    from zipfile import ZipFile

    archive = (
        Path(__file__).resolve().parents[2]
        / "website/public/study-data/xie-matrix/figure-data.zip"
    )
    with ZipFile(archive) as data:
        rows = list(
            csv.DictReader(io.StringIO(data.read("native.csv").decode()))
        )
    c = 11 * (1 / 145 + 0.007 / 18.01528) / (11 / 162.14)
    print("Capacity limit from solvent moles", c)
    for r in rows:
        if float(r["dt"]) != 0.25 or float(r["molar"]) != 0.16814:
            continue
        p, g = float(r["p"]), float(r["g"])
        mu = p - c * g
        for n, shared, bias in [
            (16, 0.01, 0.03),
            (None, 0.01, 0.03),
            (16, 0.005, 0.03),
            (16, 0.01, 0.005),
        ]:
            sd = hypot(shared, 0.05 / n**0.5 if n else 0.0) * hypot(1 + c, c)
            threshold = NormalDist(bias, sd).inv_cdf(0.96)
            power = 1 - NormalDist(mu - bias, sd).cdf(threshold)
            print(r["k"], p, g, n, shared, bias, threshold, power)


if __name__ == "__main__":
    import sys

    independent_pulses()
    capacity_check()
    demonstration()
    if len(sys.argv) == 2:
        pressure_test(sys.argv[1])
