"""Context-local execution evidence for explicitly enrolled call boundaries."""

import asyncio
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from inspect import isasyncgenfunction, iscoroutinefunction, isgeneratorfunction
from uuid import uuid4

from . import _records, _runs
from ._catalog import load_catalog


def _owner() -> tuple:
    try:
        task = asyncio.current_task()
    except RuntimeError:  # Synchronous caller without an event loop.
        task = None
    return os.getpid(), threading.current_thread(), task


@dataclass(frozen=True)
class _Frame:
    owner: tuple
    key: object
    accepted: bool = False
    uses: frozenset[str] = frozenset()
    sources: frozenset[_runs.Report] = frozenset()


_active: ContextVar[_Frame | None] = ContextVar("citation_frame", default=None)


def _current() -> _Frame | None:
    frame = _active.get()
    return frame if frame is not None and frame.owner == _owner() else None


def mark(scope: str) -> None:
    """Record an enrolled result at its successful selection point."""
    frame = _current()
    if frame is not None and scope not in frame.uses:
        _active.set(
            replace(frame, uses=frame.uses | {_records._identifier(scope)})
        )


def inherit(source: _runs.Report) -> None:
    """Link the frozen reports of inputs that contributed to this result."""
    frame = _current()
    if frame is not None and source not in frame.sources:
        _active.set(replace(frame, sources=frame.sources | {source}))


@contextmanager
def suppress() -> Iterator[None]:
    """Mask helpers during validation or execution by an unaudited owner."""
    token = _active.set(None)
    try:
        yield
    finally:
        _active.reset(token)


@contextmanager
def attempt() -> Iterator[Callable[[], None]]:
    """Stage candidate uses. Call the yielded accept function on selection."""
    parent = _current()
    if parent is None:
        yield _noop
        return
    key = object()
    token = _active.set(_Frame(parent.owner, key))

    def accept() -> None:
        frame = _current()
        if frame is None or frame.key is not key:
            raise RuntimeError("Accept inside the owning citation attempt")
        _active.set(replace(frame, accepted=True))

    try:
        yield accept
        staged = _current()
    finally:
        _active.reset(token)
    if staged is not None and staged.accepted:
        _active.set(
            replace(
                parent,
                uses=parent.uses | staged.uses,
                sources=parent.sources | staged.sources,
            )
        )


def successful(scope: str):
    """Enroll a synchronous query for which every normal return contributes."""
    _records._identifier(scope)

    def decorate(func):
        if (
            iscoroutinefunction(func)
            or isgeneratorfunction(func)
            or isasyncgenfunction(func)
        ):
            raise TypeError("Deferred work requires explicit attempt and mark")

        @wraps(func)
        def wrapped(*args, **kwargs):
            if _current() is None:
                return func(*args, **kwargs)
            with attempt() as accept:
                result = func(*args, **kwargs)
                mark(scope)
                accept()
                return result

        return wrapped

    return decorate


def _noop() -> None:
    pass


class Collection:
    """Read a frozen report after a successful collection scope exits."""

    def __init__(self, label: str | None):
        self._label = label
        self._execution = str(uuid4())
        self._completed: _Frame | None = None
        self._report: _runs.Report | None = None

    def cite(self) -> _runs.Report:
        """Resolve accepted calls and explicitly linked inputs once."""
        if self._completed is None:
            raise RuntimeError("Citation collection did not complete")
        if self._report is None:
            from particula import __version__

            from . import combine

            frame = self._completed
            upstream = combine(*frame.sources)
            selected = upstream.data()
            if not frame.uses and not selected["runs"]:
                self._report = upstream
                return self._report
            snap = _runs.capture(
                load_catalog(),
                execution=self._execution,
                boundary="scope exit",
                backend="unspecified",
                observed=frame.uses,
                coverage="open",
                gaps=["Open call scope with incomplete method coverage"],
                version=__version__,
                inherited_from=selected["runs"],
            )
            labels = selected["labels"]
            if self._label is not None:
                labels[self._execution] = self._label
            self._report = _runs.combine(
                [snap, *upstream.snapshots()], labels=labels
            )
        return self._report


@contextmanager
def collect(*, label: str | None = None) -> Iterator[Collection]:
    """Collect successful enrolled calls in an independent task-local scope."""
    run = Collection(None if label is None else _records._text(label))
    token = _active.set(_Frame(_owner(), object()))
    try:
        yield run
        run._completed = _current()
    finally:
        _active.reset(token)
