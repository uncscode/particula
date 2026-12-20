"""Synthetic acceptance boundaries before enrollment of scientific modules."""

import asyncio
import multiprocessing
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import pytest
from particula import citations
from particula.citations._collection import (
    attempt,
    inherit,
    mark,
    successful,
    suppress,
)


@successful("property")
def prop():
    """Return a synthetic property."""
    return 2


@successful("kernel")
def kernel():
    """Evaluate a synthetic kernel."""
    return prop() ** 2


@successful("rate")
def rate():
    """Evaluate a synthetic rate."""
    return kernel() / 2


def leaves(run):
    """Read the accepted scope IDs."""
    return run.cite().snapshots()[0].data()["observed"]


def step(dt):
    """Exercise validation and candidate selection."""
    with attempt() as accept:
        with suppress():
            rate()
        if dt < 0:
            raise ValueError("negative duration")
        if not dt:
            return
        with attempt():
            mark("discarded")
        try:
            with attempt() as select:
                mark("optimized")
                select()
                raise ArithmeticError
        except ArithmeticError:
            mark("reference")
        accept()


def test_staging_and_bounded_collection():
    """Only selected distinct calls survive."""
    with citations.collect() as empty:
        successful("unused")(lambda: 3)
        step(0)
        with pytest.raises(ValueError, match="negative duration"):
            step(-1)
    assert not empty.cite().data()["works"]
    with citations.collect() as run:
        step(1)
        with citations.collect() as nested:
            for _ in range(10000):
                assert rate() == 2
        assert leaves(nested) == ["kernel", "property", "rate"]
        with suppress():
            rate()
        with pytest.raises(RuntimeError):
            run.cite()
    assert leaves(run) == ["reference"]
    assert run.cite() is run.cite()


def worker(name):
    """Produce a report owned by one worker."""
    mark("leak")
    with citations.collect(label=name) as child:
        mark(name)
    return child.cite()


def test_worker_merge_and_explicit_link(tmp_path):
    """Keep worker records independent and preserve linked inputs offline."""
    with citations.collect() as parent:
        with ThreadPoolExecutor() as pool:
            a = pool.submit(copy_context().run, worker, "thread").result()
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            b = pool.apply(worker, ("process",))
        mark("consumer")
    assert leaves(parent) == ["consumer"]
    assert len(citations.combine(a, b, parent.cite()).snapshots()) == 3
    with citations.collect() as consumer:
        mark("consumer")
        with attempt():
            inherit(b)
        inherit(a)
    report = consumer.cite()
    assert len(report.snapshots()) == 2
    current = next(
        s.data()
        for s in report.snapshots()
        if "consumer" in s.data()["observed"]
    )
    assert current["inherited_from"] == list(a.data()["runs"])
    path = tmp_path / "run.json"
    report.save(path)
    assert citations.load(path) == report


def test_interleaved_tasks_and_cancelled_scope():
    """Isolate inherited contexts and discard cancelled scopes."""

    async def scenario():
        ready = asyncio.Event()

        async def child(name):
            mark("leak")
            with citations.collect() as run:
                with attempt() as accept:
                    mark(name)
                    await asyncio.sleep(0)
                    accept()
            return leaves(run)

        async def cancelled():
            with citations.collect() as run:
                aborted.append(run)
                with attempt() as accept:
                    mark("cancelled")
                    accept()
                    ready.set()
                    await asyncio.Event().wait()

        aborted = []
        with citations.collect() as parent:
            mark("parent")
            task = asyncio.create_task(cancelled())
            await ready.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await asyncio.gather(child("one"), child("two")) == [
                ["one"],
                ["two"],
            ]
        with pytest.raises(RuntimeError):
            aborted[0].cite()
        assert leaves(parent) == ["parent"]

    asyncio.run(scenario())


def test_import_without_optional_modules():
    """Import and close an empty scope without optional tools."""
    subprocess.run(  # noqa: S603 -- fixed local interpreter and script
        [
            sys.executable,
            "-c",
            """
import sys
for name in ('warp', 'jsonschema', 'pandoc'):
    sys.modules[name] = None
from particula import citations
with citations.collect() as run:
    pass
assert not run.cite().data()['works']
""",
        ],
        check=True,
    )


def test_vector_selection_and_reused_value():
    """Credit only contributing candidates and explicitly linked inputs."""
    from particula.citations._collection import _current

    def candidate(value, name, mask):
        with attempt() as accept:
            result = [value * 2 for _ in mask]
            mark(name)
            if any(mask):
                accept()
            return [x for x, keep in zip(result, mask, strict=True) if keep]

    with citations.collect() as source:
        value = prop()
    for link in (False, True):
        with citations.collect() as consumer:
            assert candidate(value, "discarded", [False, False]) == []
            for _ in range(10000):
                assert candidate(value, "selected", [True, False]) == [4]
            assert _current().uses == frozenset({"selected"})
            if link:
                inherit(source.cite())
        snaps = consumer.cite().snapshots()
        assert len(snaps) == 1 + link
        assert any(s.data()["observed"] == ["selected"] for s in snaps)


def test_shared_asyncio_context():
    """Overlapping scopes in the same Context can exit in entry order."""

    async def interleave():
        first_entered = asyncio.Event()
        second_entered = asyncio.Event()
        first_finished = asyncio.Event()

        async def first():
            with citations.collect() as run:
                mark("first")
                first_entered.set()
                await second_entered.wait()
                mark("firstFinal")
            first_finished.set()
            return leaves(run)

        async def second():
            await first_entered.wait()
            with citations.collect() as run:
                mark("second")
                second_entered.set()
                await first_finished.wait()
                mark("secondFinal")
            return leaves(run)

        context = copy_context()
        return await asyncio.gather(
            asyncio.create_task(first(), context=context),
            asyncio.create_task(second(), context=context),
        )

    assert asyncio.run(interleave()) == [
        ["first", "firstFinal"],
        ["second", "secondFinal"],
    ]


@pytest.mark.parametrize("self_link", [False, True])
def test_cyclic_provenance(self_link, tmp_path):
    """Reject even content-addressed cycles during selection, save and load."""
    import hashlib
    import json
    from graphlib import CycleError

    a = worker("one")
    b = worker("two")
    data = citations.combine(a, b).data()
    runs = data["runs"]
    for execution, digest in list(runs.items()):
        snap = data["snapshots"].pop(digest)
        snap["inherited_from"] = [
            execution
            if self_link
            else next(key for key in runs if key != execution)
        ]
        payload = json.dumps(snap, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        data["snapshots"][digest] = snap
        runs[execution] = digest
    data["schema_version"] = 2
    report = citations.Report(json.dumps(data, sort_keys=True))
    path = tmp_path / "cycle.json"
    with pytest.raises(CycleError):
        citations.combine(report)
    with pytest.raises(CycleError):
        report.save(path)
    assert not path.exists()
    path.write_text(report.payload)
    with pytest.raises(CycleError):
        citations.load(path)


def test_transitive_provenance(tmp_path):
    """Preserve a shared ancestor once across two inherited branches."""
    a = worker("ancestor")
    with citations.collect(label="b") as b:
        inherit(a)
    with citations.collect(label="c") as c:
        inherit(a)
    with citations.collect(label="d") as d:
        inherit(b.cite())
        inherit(c.cite())
    report = d.cite()
    data = report.data()
    consumer = next(k for k, v in data["labels"].items() if v == "d")
    snap = data["snapshots"][data["runs"][consumer]]
    assert snap["inherited_from"] == sorted(set(data["runs"]) - {consumer})
    path = tmp_path / "linked.json"
    report.save(path)
    assert citations.load(path) == report
