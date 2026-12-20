"""Context-local execution evidence for explicitly enrolled call boundaries."""

import asyncio
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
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


# Resetting a token checks Context identity, including same-task copies.
# Keep this separate from the owner map shared by interleaved tasks.
_context_check: ContextVar[None] = ContextVar("citation_opening_context")


@dataclass(eq=False)
class _Scope:
    owner: tuple
    parent: "_Frame | None"
    context_token: Token[None]
    closed: bool = False


@dataclass(frozen=True)
class _Frame:
    owner: tuple
    key: _Scope
    masked: bool = False
    accepted: bool = False
    uses: frozenset[str] = frozenset()
    sources: frozenset[_runs.Report] = frozenset()


# Tasks can explicitly share the very same Context. Restore only the
# current owner's entry on exit, preserving every other active owner.
_active: ContextVar[dict[tuple, _Frame]] = ContextVar("citation_frames")


def _top() -> _Frame | None:
    frames = _active.get(None)
    frame = frames.get(_owner()) if frames else None
    # A generator may have been finalized out of order. Skip its abandoned
    # frame when the intervening scopes finally unwind.
    while frame is not None and frame.key.closed:
        frame = frame.key.parent
    return frame


def _current() -> _Frame | None:
    frame = _top()
    return None if frame is None or frame.masked else frame


def _bind(frame: _Frame | None) -> None:
    frames = _active.get({}).copy()
    if frame is None:
        frames.pop(_owner(), None)
    else:
        frames[frame.owner] = frame
    _active.set(frames)


def _open(*, masked: bool = False) -> _Scope:
    key = _Scope(_owner(), _top(), _context_check.set(None))
    _bind(_Frame(key.owner, key, masked=masked))
    return key


def _close(key: _Scope) -> _Frame:
    frame = _top()
    key.closed = True
    if key.owner != _owner() or frame is None or frame.key is not key:
        raise RuntimeError(
            "Citation scopes must exit in order on their opening owner"
        )
    try:
        _context_check.reset(key.context_token)
    except ValueError as exc:
        raise RuntimeError(
            "Citation scopes must exit in their opening Context"
        ) from exc
    parent = key.parent
    while parent is not None and parent.key.closed:
        parent = parent.key.parent
    _bind(parent)
    return frame


def mark(scope: str) -> None:
    """Record an enrolled result at its successful selection point."""
    frame = _current()
    if frame is not None and scope not in frame.uses:
        _bind(replace(frame, uses=frame.uses | {_records._identifier(scope)}))


def inherit(source: _runs.Report) -> None:
    """Link the frozen reports of inputs that contributed to this result."""
    frame = _current()
    if frame is not None and source not in frame.sources:
        _bind(replace(frame, sources=frame.sources | {source}))


@contextmanager
def suppress() -> Iterator[None]:
    """Mask helpers during validation or execution by an unaudited owner."""
    key = _open(masked=True)
    try:
        yield
    finally:
        _close(key)


@contextmanager
def attempt() -> Iterator[Callable[[], None]]:
    """Stage candidate uses. Call the yielded accept function on selection."""
    parent = _current()
    key = _open(masked=parent is None)

    def accept() -> None:
        frame = _current()
        if frame is None or frame.key is not key:
            raise RuntimeError("Accept inside the owning citation attempt")
        _bind(replace(frame, accepted=True))

    try:
        yield _noop if parent is None else accept
    finally:
        staged = _close(key)
    if parent is not None and not parent.key.closed and staged.accepted:
        _bind(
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


@dataclass(frozen=True)
class _Completion:
    uses: frozenset[str]
    sources: frozenset[_runs.Report]


class Collection:
    """Read a frozen report after a successful collection scope exits."""

    def __init__(self, label: str | None):
        self._label = label
        self._execution = str(uuid4())
        self._completion: _Completion | None = None
        self._report: _runs.Report | None = None

    def cite(self) -> _runs.Report:
        """Resolve accepted calls and explicitly linked inputs once."""
        completion = self._completion
        if completion is None:
            raise RuntimeError("Citation collection did not complete")
        if self._report is None:
            from particula import __version__

            from . import combine

            upstream = combine(*completion.sources)
            selected = upstream.data()
            if not completion.uses and not selected["runs"]:
                self._report = upstream
                return self._report
            snap = _runs.capture(
                load_catalog(),
                execution=self._execution,
                boundary="scope exit",
                backend="unspecified",
                observed=completion.uses,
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
    key = _open()
    try:
        yield run
    finally:
        completed = _close(key)
    run._completion = _Completion(completed.uses, completed.sources)
