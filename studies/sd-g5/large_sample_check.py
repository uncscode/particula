"""Run the predeclared comparison in large_sample.md on archived paths."""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import four_hour as f
import large_sample as ls
import numpy as np
from metrics_gpu import METRICS
from scipy.stats import beta, binom

SEED = 0x47354E42
WORKERS = 6
BLOCK = 500
FEATURES = None  # Set once per worker process.


def _verified(path, digest):
    """Read the frozen development artifact once and check its identity."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Archive differs: {path.name}")
    return data


def _reference(root):
    """Bind each observed block to the same accepted IDs in all variants."""
    manifest = _verified(
        root.parent / "run.sha256",
        "2f11c3e25b2534f87b9a1e7a9f0eb176f91601471a23dc1d22d09e66d58ef6a1",
    )
    hashes = {
        name: digest
        for digest, name in (
            line.split(maxsplit=1) for line in manifest.decode().splitlines()
        )
    }
    ids, blocks = [], []
    # The growth-only control has no wet base archive.
    for file in sorted(root.glob("*/base_wet.npz")):
        folder = file.parent
        variants = []
        for name in ("base", "growth", "hazard", "grid"):
            log = folder / f"{name}.jsonl"
            data = _verified(log, hashes[f"run/{folder.name}/{log.name}"])
            rows = [json.loads(line) for line in data.splitlines()]
            accepted = [r["path_id"] for r in rows if "accepted" in r]
            (observed,) = [r["observed"] for r in rows if "observed" in r]
            if name == "base":
                baseline = accepted
                ids.extend(accepted)
            if accepted != baseline or len(observed) != len(accepted):
                raise ValueError("Unpaired reference paths")
            variants.append(observed)
        blocks.append(np.stack(variants, axis=1))
    return np.array(ids), np.concatenate(blocks)


def load(s2, candidate):
    """Return IDs and paired tables in scoring group and variant order."""
    ids, reference = _reference(Path(s2))
    manifests, samples = [ids], [reference]
    root = Path(candidate)
    ledger = _verified(
        root / "ledger.jsonl",
        "75055ff29912769fb313ce0b076c42614456c2c8a616e6735b9bdfa06728364c",
    )
    records = [json.loads(x) for x in ledger.splitlines()]
    digests = {r["returned"]: r["sha256"] for r in records if "returned" in r}
    rows = {(*cell, v): [] for cell in f.SHIFTS for v in f.VARIANTS}
    for r in records:
        if r.get("group") not in ("fit", "full", "tail") or "attempt" not in r:
            continue
        file = root / f"{r['attempt']:03}.npz"
        data = file.read_bytes()
        if hashlib.sha256(data).hexdigest() != digests[r["attempt"]]:
            raise ValueError("Candidate archive differs")
        with np.load(file) as archive:
            rows[tuple(r["cell"])].append((archive["ids"], archive["metrics"]))
    for cell in f.SHIFTS:
        ids, values = zip(
            *(
                map(np.concatenate, zip(*rows[(*cell, v)], strict=True))
                for v in f.VARIANTS
            ),
            strict=True,
        )
        if any((x != ids[0]).any() for x in ids):
            raise ValueError("Unpaired candidate paths")
        order = np.argsort(ids[0])
        manifests.append(ids[0][order])
        samples.append(np.stack(values, axis=1)[order])
    if [len(x) for x in samples] != [2063] + [807] * 6:
        raise ValueError("Incomplete archives")
    if len(np.unique(np.concatenate(manifests))) != sum(map(len, manifests)):
        raise ValueError("Duplicate path IDs")
    return manifests, samples


def features(samples):
    """Center and scale each path's columns, then append their products."""
    result = []
    for g, x in enumerate(samples):
        y = ls.columns(x).reshape(len(x), 128)
        shift, size = y.mean(axis=0), y.std(axis=0)
        size[size == 0] = 1
        y = (y - shift) / size
        table = [y, y * y]
        extra = None
        if not g:
            s = ls.scales(x[:, 0])
            low, width = s.mean(axis=0), s.std(axis=0)
            width[width == 0] = 1
            s = (s - low) / width
            table += [s, s * s, y * np.tile(s, 4)]
            extra = low, width
        result.append((np.concatenate(table, axis=1), shift, size, extra))
    return result


def _start(tables):
    global FEATURES
    FEATURES = tables


def simulate(job):
    """Draw path counts, giving means and optionally second moments."""
    sizes, stream, full = job
    rng = np.random.default_rng([SEED, *stream])
    means, variances = [], []
    scale = scale_var = cov = None
    for g, (n, (table, shift, size, extra)) in enumerate(
        zip(sizes, FEATURES, strict=True)
    ):
        paths = len(table)
        counts = rng.multinomial(n, np.full(paths, 1 / paths), size=BLOCK)
        width = table.shape[1] if full else 128
        out = counts.astype(float) @ table[:, :width] / n
        y = out[:, :128]
        means.append((shift + size * y).reshape(BLOCK, 4, 32))
        if not g:
            low, spread = extra
            s = out[:, 256:288] if full else counts @ table[:, 256:288] / n
            scale = low + spread * s
        if full:
            v = np.maximum(out[:, 128:256] - y * y, 0) * size**2
            variances.append(v.reshape(BLOCK, 4, 32))
            if not g:
                spread = extra[1]
                scale_var = np.maximum(out[:, 288:320] - s * s, 0) * spread**2
                cov = (
                    (out[:, 320:] - y * np.tile(s, 4))
                    * size
                    * np.tile(spread, 4)
                ).reshape(BLOCK, 4, 32)
    mean = np.stack(means, axis=1)
    truth = FEATURES[0][1][:32]
    centered = ls.points(mean, scale, truth)
    if not full:
        return centered
    _, half = ls.intervals(
        ls.Moments(mean, np.stack(variances, axis=1), scale, scale_var, cov),
        sizes,
    )
    return centered, half


def _target(samples):
    mean, reference = f.reference()
    sizes = [reference, *(n for _, n, _ in f.candidate(mean))]
    m = ls.moments(samples)
    truth = ls.points(m.mean, m.scale, m.mean[0, 0])
    return sizes, m, truth


def quantiles(pool, sizes, m, truth, held, draws):
    """Compare each analytic end with a simultaneous rank bracket."""
    p = 0.025 / ls.FAMILY
    level = 0.01 / (2 * 2 * ls.FAMILY)
    below = int(binom.ppf(level, draws, p))
    above = int(binom.isf(level, draws, p)) + 1
    keep = above + 1
    low = high = None
    jobs = [(sizes, (1, i), False) for i in _blocks(draws)]
    for x in pool.map(simulate, jobs, chunksize=4):
        a = x if low is None else np.concatenate((low, x))
        b = -x if high is None else np.concatenate((high, -x))
        k = min(keep, len(a)) - 1
        low = np.partition(a, k, axis=0)[: k + 1]
        high = np.partition(b, k, axis=0)[: k + 1]
    low, high = np.sort(low, axis=0), -np.sort(high, axis=0)
    _, half = ls.intervals(m, sizes)
    slack = 0.02 * ls.LIMITS
    # A lower bracket below the first draw is unbounded.
    outer = -np.inf if below < 1 else low[below - 1]
    inner = low[above - 1]
    upper_outer = np.inf if below < 1 else high[below - 1]
    upper_inner = high[above - 1]
    ok = (
        (truth - half >= outer - slack)
        & (truth - half <= inner + slack)
        & (truth + half <= upper_outer + slack)
        & (truth + half >= upper_inner - slack)
    )
    middle = round(p * (draws - 1))
    gap = np.maximum(
        abs(truth - half - low[middle]), abs(truth + half - high[middle])
    )
    print(
        "ranks",
        below,
        above,
        "end misses",
        int((~ok & ~held).sum()),
        "largest gap / limit",
        round(float((gap / ls.LIMITS)[~held].max()), 5),
        "largest gap / half-width",
        round(float((gap[~held] / half[~held]).max()), 5),
        "largest half-width / limit",
        round(float((half / ls.LIMITS)[~held].max()), 4),
    )
    return ok | held


def coverage(pool, sizes, truth, held, trials, stream):
    """Count simulated comparisons with every unheld term covered."""
    inside = 0
    misses = np.zeros((2, 7, 4, 32))
    jobs = [(sizes, (stream, i), True) for i in _blocks(trials)]
    for x, half in pool.map(simulate, jobs, chunksize=4):
        above, below = x - half > truth, x + half < truth
        inside += (~((above | below) & ~held).any(axis=(1, 2, 3))).sum()
        misses += above.sum(axis=0), below.sum(axis=0)
    lower = beta.ppf(0.01, inside, trials - inside + 1)
    worst = np.unravel_index(np.argmax(misses * ~held), misses.shape)
    print(
        "sizes",
        sizes,
        "coverage",
        round(inside / trials, 5),
        "lower 99%",
        round(float(lower), 5),
        "worst one-sided miss / nominal",
        round(float(misses[worst] / trials / (0.025 / ls.FAMILY)), 1),
        worst[1:3],
        METRICS[worst[3]],
    )
    return lower >= 0.95


def skewness(samples, sizes, m, truth):
    """Return each bootstrap end's first correction over the term's limit.

    The bootstrap adds independent path contributions. Their third moment
    shifts both percentiles by SE * skew * (z**2 - 1) / 6.
    """
    allowance = ls.SLOPE * m.scale + ls.OFFSET
    pull = truth * ls.SLOPE
    second, third = np.zeros((2, 7, 4, 32))
    for g, x in enumerate(samples):
        y = ls.columns(x)
        y -= y.mean(axis=0)
        n = sizes[g]
        if g:
            second[g] += (y**2).mean(axis=0) / n
            third[g] += (y**3).mean(axis=0) / n**2
            continue
        s = ls.scales(x[:, 0])
        s -= s.mean(axis=0)
        for h in range(7):
            part = -pull[h] * s[:, None]
            if h:
                part[:, 0] -= y[:, 0]
            else:
                part = part + y
            second[h] += (part**2).mean(axis=0) / n
            third[h] += (part**3).mean(axis=0) / n**2
    ratio = np.divide(third, second, out=np.zeros_like(third), where=second > 0)
    return ratio * (ls.Z**2 - 1) / 6 / allowance / ls.LIMITS


def scorer(manifests, samples, m, held):
    """Compare archived sizes with the packed CUDA scorer."""
    import scoring_gpu as gpu

    tables = [
        gpu.Sample(
            label,
            gpu.CELL if g else gpu.REFERENCE,
            ids.astype(np.int64),
            np.tile(ids.astype(np.int64), (4, 1)),
            np.ones((4, len(ids)), bool),
            np.ascontiguousarray(x),
        )
        for g, (label, ids, x) in enumerate(
            zip(gpu.GROUPS, manifests, samples, strict=True)
        )
    ]
    result = gpu.workload(
        tables, 2_000_001, prefix=SEED, algorithm_mode="packed"
    )
    point, half = ls.intervals(m, [len(x) for x in samples])
    ends = np.stack((point - half, point + half), axis=-1)
    gap = abs(ends - result["percentile"]).max(axis=-1)
    width = np.where(held, 1, half)
    # Four raw variants precede the three paired differences.
    unsupported = result["sparse"] | result["constant"]
    flags = unsupported[:, :4] | result["small"][:, None, None]
    flags[:, 1:] |= unsupported[:, 4:]
    flags |= result["collapsed"]
    print(
        "CUDA points differ by",
        float(abs(point - result["signed"]).max()),
        "same flags",
        bool(np.array_equal(flags, held)),
        "CUDA collapsed outside support holds",
        int((result["collapsed"] & ~held).sum()),
        "largest end gap / half-width",
        round(float((gap / width)[~held].max()), 4),
        "median",
        round(float(np.median((gap / width)[~held])), 4),
    )


def describe(samples, held):
    """Separate exact zeros from columns with a few nonzero paths."""
    exact = np.array([~(ls.columns(x) != 0).any(axis=0) for x in samples])
    empty = exact[:, 0].all(axis=0)
    print(
        "held terms",
        int(held.sum()),
        "exact zero",
        int((held & exact).sum()),
        "empty bins",
        [METRICS[j] for j in np.flatnonzero(empty)],
        "terms in empty bins",
        28 * int(empty.sum()),
        "partly nonzero",
        [
            (int(g), int(v), METRICS[j])
            for g, v, j in zip(*np.nonzero(held & ~exact), strict=True)
        ],
    )


def _blocks(count):
    """Prevent partial batches from changing rank and coverage denominators."""
    if count < BLOCK or count % BLOCK:
        raise ValueError(f"Expected a positive multiple of {BLOCK}")
    return range(count // BLOCK)


def main(mode, s2, candidate, draws="1000000", trials="60000"):
    """Run the scorer or simulated parts of the predeclared check."""
    if mode not in ("scorer", "ends", "coverage"):
        raise ValueError("Expected scorer, ends or coverage")
    manifests, samples = load(s2, candidate)
    sizes, m, truth = _target(samples)
    held = ls.holds(samples) | ls.collapsed(*ls.intervals(m, sizes))
    if mode == "scorer":
        describe(samples, held)
        scorer(manifests, samples, m, held)
        return
    shift = abs(skewness(samples, sizes, m, truth))
    print("largest skew shift / limit", float(shift[~held].max()))
    trials = int(trials)
    with ProcessPoolExecutor(
        WORKERS, initializer=_start, initargs=(features(samples),)
    ) as pool:
        if mode == "ends":
            good = quantiles(pool, sizes, m, truth, held, int(draws)).all()
            print("endpoints pass", bool(good))
        elif mode == "coverage":
            for i, k in ((2, 1), (3, 10), (4, 100)):
                size = [n // k for n in sizes]
                good = coverage(pool, size, truth, held, trials, i)
                print("coverage passes", bool(good))


if __name__ == "__main__":
    main(*sys.argv[1:])
