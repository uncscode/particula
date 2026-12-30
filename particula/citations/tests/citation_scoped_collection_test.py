"""Synthetic acceptance boundaries before enrollment of scientific modules."""

import asyncio
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
        # Surface a broken spawn worker instead of waiting for a lost task.
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            b = pool.submit(worker, "process").result()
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
    assert current["inherited_from"] == a.data()["runs"]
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
        source = (
            execution
            if self_link
            else next(key for key in runs if key != execution)
        )
        snap["inherited_from"] = {source: runs[source]}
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
    assert snap["inherited_from"] == {
        k: v for k, v in data["runs"].items() if k != consumer
    }
    path = tmp_path / "linked.json"
    report.save(path)
    assert citations.load(path) == report


@pytest.mark.parametrize("factory", [citations.collect, suppress, attempt])
def test_foreign_close_during_accepted_attempt(factory):
    """A foreign finalizer cannot disturb a worker's accepted work."""
    outer = citations.collect()
    owner = outer.__enter__()
    mark("owner")
    started = factory()
    started.__enter__()

    def finalize():
        with citations.collect() as run:
            with attempt() as accept:
                mark("before")
                accept()
                with pytest.raises(RuntimeError, match="opening owner"):
                    started.__exit__(None, None, None)
                mark("after")
        return leaves(run)

    with ThreadPoolExecutor() as pool:
        assert pool.submit(copy_context().run, finalize).result() == [
            "after",
            "before",
        ]
    started.__exit__(None, None, None)
    outer.__exit__(None, None, None)
    assert leaves(owner) == ["owner"]
    with citations.collect() as fresh:
        mark("fresh")
    assert leaves(fresh) == ["fresh"]


def test_generator_finalization_preserves_caller_rollback():
    """Discard abandoned generator evidence without changing caller scopes."""

    def generate():
        with attempt() as accept:
            mark("abandoned")
            accept()
            yield

    with citations.collect() as outer:
        mark("kept")
        gen = generate()
        next(gen)
        with attempt():
            mark("discarded")
            with citations.collect() as nested:
                mark("nested")
                with pytest.raises(RuntimeError, match="exit in order"):
                    gen.close()
                mark("stillNested")
        mark("alsoKept")
    assert leaves(outer) == ["alsoKept", "kept"]
    assert leaves(nested) == ["nested", "stillNested"]


def test_pinned_sources_and_offline_replay(tmp_path, monkeypatch):
    """Reusing an execution ID cannot substitute later work for an input."""
    from particula.citations import _catalog, _runs
    from particula.citations._catalog import load_catalog

    early = worker("early")
    source = early.snapshots()[0].data()
    late = _runs.capture(
        load_catalog(),
        execution=source["execution"],
        observed=["late_only"],
        boundary="later",
        backend="cpu",
        coverage="open",
        gaps=[],
    )
    with citations.collect() as consumer:
        with attempt() as accept:
            inherit(early)
            mark("consumer")
            accept()
    linked = consumer.cite()
    child = next(s for s in linked.snapshots() if "inherited_from" in s.data())
    for selected in ([child], [child, late]):
        with pytest.raises(ValueError, match="exact inherited snapshot"):
            _runs.combine(selected)
    path = tmp_path / "linked.json"
    linked.save(path)
    monkeypatch.setattr(
        _catalog.resources,
        "files",
        lambda *args: pytest.fail("catalog resource read"),
    )
    assert citations.load(path) == linked


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="requires fork",
)
def test_fork_ownership():
    """A forked worker cannot inherit active collection authority."""
    from particula.citations._collection import _current

    with citations.collect() as parent:
        mark("parent")
        with multiprocessing.get_context("fork").Pool(1) as pool:
            assert pool.apply(_current) is None
            child = pool.apply(worker, ("forked",))
    assert leaves(parent) == ["parent"]
    assert child.snapshots()[0].data()["observed"] == ["forked"]


def test_generator_collection_cannot_capture_nested_caller():
    """An abandoned generator cannot finalize with its caller's frame."""

    def generate():
        with citations.collect() as run:
            mark("abandoned")
            yield run

    gen = generate()
    abandoned = next(gen)
    with citations.collect() as caller:
        mark("caller")
        with pytest.raises(RuntimeError, match="exit in order"):
            next(gen)
        with attempt() as accept:
            mark("accepted")
            accept()
    assert leaves(caller) == ["accepted", "caller"]
    with pytest.raises(RuntimeError, match="did not complete"):
        abandoned.cite()


def test_concurrent_reader_at_completion(monkeypatch):
    """Check a concurrent reader immediately before and after publication."""
    source = worker("source")
    with ThreadPoolExecutor() as pool:
        with citations.collect(label="consumer") as run:
            mark("consumer")
            inherit(source)
            original_setattr = type(run).__setattr__
            reads = []

            def read():
                try:
                    return run.cite().data()
                except RuntimeError as exc:
                    assert "did not complete" in str(exc)
                    return None

            def observe_publication(target, name, value):
                reads.append(pool.submit(read).result(timeout=5))
                original_setattr(target, name, value)
                reads.append(pool.submit(read).result(timeout=5))

            # Install after entry so every exit-time assignment is observed.
            # Only intercept the publisher; the reader may cache its report.
            def intercept(target, name, value):
                if name == "_report":
                    original_setattr(target, name, value)
                else:
                    observe_publication(target, name, value)

            monkeypatch.setattr(type(run), "__setattr__", intercept)

    assert reads[0] is None
    completed = run.cite().data()
    assert completed["schema_version"] == 2
    assert len(completed["runs"]) == 2
    assert reads[-1] == completed
    assert all(record is None or record == completed for record in reads)


@pytest.mark.parametrize("factory", [citations.collect, suppress, attempt])
def test_same_task_copied_context_exit(factory):
    """A context copy cannot publish or restore the opening scope."""
    with citations.collect() as outer:
        mark("before")
        manager = factory()
        manager.__enter__()
        with pytest.raises(RuntimeError, match="opening Context"):
            copy_context().run(manager.__exit__, None, None, None)
        manager.__exit__(None, None, None)
        mark("after")
    assert leaves(outer) == ["after", "before"]


@pytest.mark.parametrize(
    "mode", ["rejected", "accepted", "suppressed", "nested"]
)
def test_opening_owner_continues_after_foreign_exit(mode):
    """The owner can finish its real boundary after another task tries to exit."""

    async def scenario():
        with citations.collect() as outer:
            mark("outer")
            factory = {"suppressed": suppress, "nested": citations.collect}.get(
                mode, attempt
            )
            boundary = factory()
            with boundary as handle:
                mark("before")
                if mode == "accepted":
                    handle()

                async def other():
                    with citations.collect() as child:
                        mark("child")
                        with pytest.raises(RuntimeError, match="opening owner"):
                            boundary.__exit__(None, None, None)
                    return leaves(child)

                assert await asyncio.create_task(other()) == ["child"]
                mark("after")
            if mode == "nested":
                assert leaves(handle) == ["after", "before"]
        return leaves(outer)

    expected = ["after", "before", "outer"] if mode == "accepted" else ["outer"]
    assert asyncio.run(scenario()) == expected


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="requires fork",
)
def test_preconstructed_collector_entered_after_fork():
    """Independent entries on either side of a fork identify distinct runs."""
    ctx = multiprocessing.get_context("fork")
    manager = citations.collect(label="worker")
    reader, writer = ctx.Pipe(duplex=False)

    def child():
        with manager as run:
            mark("child")
        writer.send(run.cite())

    process = ctx.Process(target=child)
    with reader, writer:
        process.start()
        try:
            with manager as parent:
                mark("parent")
            assert reader.poll(10)
            combined = citations.combine(parent.cite(), reader.recv())
            assert sorted(
                s.data()["observed"] for s in combined.snapshots()
            ) == [["child"], ["parent"]]
        finally:
            process.join(10)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()


@pytest.mark.parametrize("factory", [citations.collect, attempt, suppress])
def test_discarded_boundary_preserves_body_exception(factory):
    """Automatic unwinding after a discarded exit leaves the original error."""
    error = LookupError("body failure")
    with citations.collect() as owner:
        boundary = factory()
        with pytest.raises(LookupError) as caught, boundary:
            with citations.collect():
                with pytest.raises(RuntimeError, match="exit in order"):
                    boundary.__exit__(None, None, None)
                raise error
        assert caught.value is error
        mark("owner")
    assert leaves(owner) == ["owner"]


@pytest.mark.parametrize("factory", [citations.collect, attempt, suppress])
@pytest.mark.parametrize("body_fails", [False, True])
def test_caught_discard_rolls_back_remaining_body(factory, body_fails):
    """Continued work after a caught invalid exit cannot credit the parent."""
    source = worker("source")
    with citations.collect() as owner:
        mark("before")
        boundary = factory()
        error = LookupError("body failed")
        expected = LookupError if body_fails else RuntimeError
        with pytest.raises(expected) as caught, boundary:
            with citations.collect():
                with pytest.raises(RuntimeError, match="exit in order"):
                    boundary.__exit__(None, None, None)
            mark("leaked")
            inherit(source)
            if body_fails:
                raise error
        if body_fails:
            assert caught.value is error
        else:
            assert "discarded" in str(caught.value)
        mark("after")
    assert len(owner.cite().snapshots()) == 1
    assert leaves(owner) == ["after", "before"]


def test_multiple_discarded_ancestors_restore_live_checkpoint():
    """An exception through two discards retains its identity and prior source."""
    source = worker("prior")
    unwanted = worker("unwanted")
    error = LookupError("original")
    with citations.collect() as owner:
        mark("before")
        inherit(source)
        first, second = attempt(), attempt()
        with pytest.raises(LookupError) as caught, first, second:
            with citations.collect():
                for manager in (first, second):
                    with pytest.raises(RuntimeError, match="exit in order"):
                        manager.__exit__(None, None, None)
            mark("discarded")
            inherit(unwanted)
            raise error
        assert caught.value is error
        mark("after")
    report = owner.cite()
    assert len(report.snapshots()) == 2
    snap = next(
        s.data() for s in report.snapshots() if "inherited_from" in s.data()
    )
    assert snap["observed"] == ["after", "before"]
    assert snap["inherited_from"] == source.data()["runs"]


def test_foreign_async_generator_finalization():
    """Event-loop cleanup drops the generator attempt without credit."""
    from particula.citations._collection import _current

    async def scenario():
        finalized = asyncio.Event()

        async def generator():
            try:
                with attempt() as accept:
                    mark("abandoned")
                    accept()
                    yield 1
            finally:
                finalized.set()

        with citations.collect() as run:
            mark("before")
            async for _ in generator():
                break
            await asyncio.wait_for(finalized.wait(), timeout=5)
            mark("after")
        assert _current() is None
        assert leaves(run) == ["after", "before"]
        assert worker("fresh").snapshots()[0].data()["observed"] == ["fresh"]

    asyncio.run(scenario())


def test_generator_last_reference_dropped_in_thread():
    """Finalization in another thread leaves the opening thread usable."""
    from particula.citations._collection import _current

    def generator():
        with attempt() as accept:
            mark("abandoned")
            accept()
            yield

    with citations.collect() as run:
        mark("before")
        refs = [generator()]
        next(refs[0])
        with ThreadPoolExecutor() as pool:
            pool.submit(refs.clear).result(timeout=5)
        mark("after")
    assert leaves(run) == ["after", "before"]
    assert _current() is None
