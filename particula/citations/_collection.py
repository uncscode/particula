"""Context-local execution evidence for explicitly enrolled call boundaries."""

import asyncio
import os
import threading
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from functools import wraps
from inspect import isasyncgenfunction, iscoroutinefunction, isgeneratorfunction
from uuid import uuid4
from weakref import ReferenceType, ref

from particula._citation_guard import seen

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
    boundary: ReferenceType["_Boundary"]
    closed: bool = False


@dataclass(frozen=True)
class _Frame:
    owner: tuple
    key: _Scope
    masked: bool = False
    accepted: bool = False
    uses: frozenset[str] = frozenset()
    sources: frozenset[_runs.Report] = frozenset()
    gaps: frozenset[str] = frozenset()


# Tasks can explicitly share the very same Context. Restore only the
# current owner's entry on exit, preserving every other active owner.
_active: ContextVar[dict[tuple, _Frame]] = ContextVar("citation_frames")


def _live(frame: _Frame | None) -> _Frame | None:
    # Contexts retain evidence, but must not keep an abandoned manager alive.
    while frame is not None and (
        frame.key.closed or frame.key.boundary() is None
    ):
        frame = frame.key.parent
    return frame


def _top() -> _Frame | None:
    frames = _active.get(None)
    frame = frames.get(_owner()) if frames else None
    current = _live(frame)
    if current is not frame:
        _bind(current)
    return current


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
    if not frames:
        seen.set(None)
    elif len(frames) == 1 and frame is not None and frame.key.parent is None:
        # A borrowed root can only disappear, never uncover another frame.
        seen.set(frame.uses)
    else:
        # Shared owners and abandoned nested scopes require a full lookup.
        seen.set(frozenset())


def _open(boundary: "_Boundary", *, masked: bool = False) -> _Scope:
    key = _Scope(_owner(), _top(), _context_check.set(None), ref(boundary))
    _bind(_Frame(key.owner, key, masked=masked))
    return key


class _DiscardedScopeError(RuntimeError):
    """The opening context consumed an out-of-order scope."""


def _check_exit_owner(key: _Scope) -> None:
    if key.owner != _owner():
        raise RuntimeError(
            "Citation scopes must exit in order on their opening owner"
        )
    try:
        _context_check.reset(key.context_token)
    except ValueError as exc:
        raise RuntimeError(
            "Citation scopes must exit in their opening Context"
        ) from exc


def _close(key: _Scope) -> _Frame:
    _check_exit_owner(key)
    frame = _top()
    key.closed = True
    if frame is None or frame.key is not key:
        key.context_token = _context_check.set(None)
        raise _DiscardedScopeError(
            "Citation scopes must exit in order on their opening owner"
        )
    _bind(_live(key.parent))
    return frame


def mark(scope: str) -> None:
    """Record an enrolled result at its successful selection point."""
    frame = _current()
    if frame is not None and scope not in frame.uses:
        _bind(replace(frame, uses=frame.uses | {_records._identifier(scope)}))


def note_gap(message: str) -> None:
    """Stage a coverage limit alongside accepted uses without adding credit."""
    frame = _current()
    if frame is not None and message not in frame.gaps:
        _bind(replace(frame, gaps=frame.gaps | {_records._text(message)}))


def inherit(source: _runs.Report) -> None:
    """Link the frozen reports of inputs that contributed to this result."""
    frame = _current()
    if frame is not None and source not in frame.sources:
        if source.data().get("kind") == "configuration":
            raise ValueError(
                "Cannot inherit a configuration preview as observed evidence"
            )
        _bind(replace(frame, sources=frame.sources | {source}))


class _Boundary:
    """Validate exit before consuming any state needed by the opening owner."""

    def __init__(self):
        self._key: _Scope | None = None
        self._entered = False

    def _enter(self, *, masked: bool = False, optional: bool = False) -> None:
        if self._entered:
            raise RuntimeError("Citation scope already entered")
        self._entered = True
        if not optional or _current() is not None:
            self._key = _open(self, masked=masked)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if not self._entered:
            raise RuntimeError("Citation scope is not active")
        if self._key is None:
            return
        # A generator can receive GeneratorExit in a finalizer task/thread.
        # Leave the opener untouched. Once the generator releases the manager,
        # its weakly held frame is skipped without committing staged evidence.
        if exc_type is GeneratorExit and self._key.owner != _owner():
            return
        if self._key.closed:
            self._finish_discard(self._key, exc_type)
            return
        frame = _close(self._key)
        self._key = None
        if exc_type is None:
            self._commit(frame)

    def _finish_discard(self, key: _Scope, exc_type) -> None:
        # A caught manual exit can leave the lexical body running against
        # its parent. Restore the immutable entry checkpoint on actual exit.
        _check_exit_owner(key)
        parent = _live(key.parent)
        current = _top()
        if current is not None and (
            parent is None or current.key is not parent.key
        ):
            key.context_token = _context_check.set(None)
            raise _DiscardedScopeError(
                "Citation scopes must exit in order on their opening owner"
            )
        if current is not None:
            _bind(parent)
        self._key = None
        if exc_type is None:
            raise _DiscardedScopeError(
                "Citation scope was discarded before its body finished"
            )

    def _commit(self, frame: _Frame) -> None:
        pass


class _Suppression(_Boundary):
    def __enter__(self) -> None:
        self._enter(masked=True, optional=True)


def suppress() -> _Suppression:
    """Mask helpers during validation or execution by an unaudited owner."""
    return _Suppression()


class _Attempt(_Boundary):
    def __enter__(self) -> Callable[[], None]:
        self._enter(optional=True)
        return _noop if self._key is None else self._accept

    def _accept(self) -> None:
        frame = _current()
        if frame is None or frame.key is not self._key:
            raise RuntimeError("Accept inside the owning citation attempt")
        _bind(replace(frame, accepted=True))

    def _commit(self, frame: _Frame) -> None:
        parent = frame.key.parent
        if parent is not None and _live(parent) is parent and frame.accepted:
            _bind(
                replace(
                    parent,
                    uses=parent.uses | frame.uses,
                    sources=parent.sources | frame.sources,
                    gaps=parent.gaps | frame.gaps,
                )
            )


def attempt() -> _Attempt:
    """Stage candidate uses. Call the yielded accept function on selection."""
    return _Attempt()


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
    gaps: frozenset[str]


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
                gaps=[
                    "Open call scope with incomplete method coverage",
                    *completion.gaps,
                ],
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


class _Collector(_Boundary):
    def __init__(self, label: str | None):
        super().__init__()
        self._label = label
        self._run: Collection

    def __enter__(self) -> Collection:
        run = Collection(self._label)
        self._enter()
        self._run = run
        return run

    def _commit(self, frame: _Frame) -> None:
        self._run._completion = _Completion(
            frame.uses, frame.sources, frame.gaps
        )


def collect(*, label: str | None = None) -> _Collector:
    """Collect successful enrolled calls in an independent task-local scope."""
    return _Collector(None if label is None else _records._text(label))
