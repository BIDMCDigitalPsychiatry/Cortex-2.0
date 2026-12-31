"""Attempts of a run, and the one switch that publishes a complete one.

Layout under a workflow's root::

    attempts/<id>.json              what an attempt did and why it stopped
    attempts/<id>/                  output of an attempt that is not published
    generations/<id>/               a complete result
    published -> generations/<id>   the last complete result
    <name> -> published/<name>      one link per published name

An attempt is built under ``attempts/`` and moves only when the caller
publishes it. :meth:`Attempt.publish` works in three parts:

1. *Preparation.* The attempt moves to ``generations/``, every ``<name>`` link is
   made or repaired and results of a version without generations are set aside
   under ``legacy/``. All of it can be undone, and readers go on reading what
   they read before, at the same paths and at every moment. A real folder gives
   its name to a link by :func:`exchange`; where the file system has none, such
   a migration is refused before anything is changed. Where such an entry stands
   beside a published result that has its own ``<name>``, each keeps its content
   under its own path: for this time ``<name>`` leads to ``published/.public/<name>``.
2. *The switch.* One rename of ``published`` changes every file together. It is
   the last thing that can fail, and the caller may tie a last decision to it.
3. *Housekeeping.* Old generations are removed. The result is published by then,
   so a failure here is listed and never raised.

A workflow can also have names outside its root that lead to files of the result
(:class:`Outside`), such as the file names of an earlier version. They are part of
the same preparation: what stood there is set aside, and is read through
``published/.outside/<name>`` until the switch.

An error, or an interruption, before the switch undoes the preparation: links,
earlier results and the attempt are back where they were. If the process is killed
and can undo nothing, every name still shows what it did, partly through the
stand-in; the next publication starts from there.

What must be complete is the caller's rule. :func:`check_files` and
:func:`check_references` prove that what was written reads back unchanged.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import secrets
import shutil
import sys
from collections.abc import Callable, Iterable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from cortex2_engine.canonical.storage import sha256_file
from cortex2_engine.io.products import write_atomic

# Inside a generation, for a name whose content differed from that of the
# generation before. It exists only while such a name is brought over.
_PUBLIC = ".public"
# The same for the names outside the root, all of which are led this way.
_OUTSIDE = ".outside"


def point(link: Path, target: str) -> None:
    """Points a relative link somewhere else in one step."""
    building = link.with_name(f".{link.name}.{os.getpid()}.link")
    building.unlink(missing_ok=True)
    try:
        os.symlink(target, building)
        os.replace(building, link)
    finally:
        building.unlink(missing_ok=True)


def exchange(one: Path, other: Path) -> None:
    """Lets two entries of one file system change places in one step.

    Neither name is missing at any time. macOS and Linux can do this, not on
    every file system; Python has no call for it.

    Raises:
        OSError: It cannot be done here. Nothing has changed.
    """
    a, b = os.fsencode(one), os.fsencode(other)
    library = ctypes.CDLL(None, use_errno=True)
    try:
        if sys.platform == "darwin":
            swap, arguments = library.renamex_np, (a, b, ctypes.c_uint(2))
        elif sys.platform.startswith("linux"):
            here = ctypes.c_int(-100)  # AT_FDCWD: paths as the process sees them
            swap = library.renameat2
            arguments = (here, a, here, b, ctypes.c_uint(2))
        else:
            raise AttributeError
    except AttributeError:
        raise OSError(errno.ENOTSUP, "no atomic exchange on this system") from None
    ctypes.set_errno(0)
    if swap(*arguments) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


@dataclass(frozen=True)
class Outside:
    """Names outside the root that lead to files of the published result.

    Attributes:
        links: link -> the file inside a complete result. Each link lies in a
            folder that also holds the root, so that both can move together.
        aside: What stood under a name goes to ``<aside>/<attempt>/<name>``.
    """

    links: Mapping[Path, str]
    aside: Path

    def check(self, root: Path) -> None:
        names = [link.name for link in self.links]
        if len(set(names)) != len(names):
            raise ValueError("Two links outside the results have one name.")
        if not all(root.is_relative_to(link.parent) for link in self.links):
            raise ValueError("A link outside the results must lie above them.")


def leads_to_result(link: Path, root: Path, inside: str) -> bool:
    """Whether a link outside the root follows the published result.

    A link straight into one generation shows the right file today and an old
    one after the next publication, so it does not count.
    """
    return _target(link) in (
        _from(link, root / inside),
        _from(link, root / "published" / _OUTSIDE / link.name),
    )


def _from(link: Path, target: Path) -> str:
    return os.path.relpath(target, link.parent)


def _make_folders(folder: Path) -> Callable[[], None]:
    """Makes a folder; returns what removes the made ones that are empty."""
    made = [p for p in (folder, *folder.parents) if not p.exists()]

    def remove() -> None:
        for path in made:
            if path.exists() and not any(path.iterdir()):
                path.rmdir()

    folder.mkdir(parents=True, exist_ok=True)
    return remove


def _is_real_folder(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink()


class UnsafeMigrationError(RuntimeError):
    """Folders of an earlier layout cannot be replaced without a gap here."""

    def __init__(self, names: Iterable[str]):
        super().__init__(
            f"The results folder has {sorted(names)} as real folders of an earlier "
            "layout, and this file system cannot exchange a folder and a link in "
            "one step. The earlier results are as they were, and nothing was "
            "published. When nobody reads them, move these folders elsewhere and "
            "run again, or choose another output folder."
        )


def _target(link: Path) -> str | None:
    """Where a link points, or None if it is no link."""
    return os.readlink(link) if link.is_symlink() else None


class Attempt:
    """One run's own folder and its diagnostics.

    Args:
        root: Folder of the workflow's results.
        facts: What is known at the start. Neither these nor any later note
            may hold an identifier or a path.
        names: Files and folders of a complete result that get a link.
        keep: Complete results kept, the published one included.
        switch: Points a link somewhere else in one step.
        outside: Names outside the root that change with the result.

    Attributes:
        set_aside: Names outside the root whose earlier file, folder or link was
            kept beside.
        published: Whether this attempt became the published result.
        problems: What failed without changing the outcome: ``"<step>: <error
            type>"``, without any path. Steps are ``undoing``, ``link``,
            ``bridge`` and ``old generation``.
    """

    def __init__(
        self,
        root: Path,
        facts: dict,
        *,
        names: tuple[str, ...],
        keep: int,
        switch: Callable[[Path, str], None] = point,
        outside: Outside | None = None,
    ):
        if keep < 1:
            raise ValueError("The published result itself is always kept.")
        if outside is not None:
            outside.check(root)
        self.root, self.names, self.keep = root, names, keep
        self._outside = outside
        self._led: list[Path] = []  # links that lead to ``.outside`` meanwhile
        self.set_aside: list[str] = []
        self._switch = switch
        self._staged: str | None = None  # where ``published`` leads meanwhile
        self._apart: set[str] = set()  # names that lead to ``.public`` meanwhile
        self.published = False
        self.problems: list[str] = []
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.id = f"{stamp}-{os.getpid()}-{secrets.token_hex(3)}"
        self.folder = root / "attempts" / self.id
        self.parts = self.folder / ".parts"
        self.record = {"attempt": self.id, "state": "running", **facts}
        self.parts.mkdir(parents=True)
        self.note()

    def note(self, **facts) -> None:
        """Saves what is known now. It holds no identifier and no path."""
        self.record.update(facts)
        write_atomic(
            self.root / "attempts" / f"{self.id}.json",
            lambda path: path.write_text(json.dumps(self.record, indent=2) + "\n"),
        )

    def discard_parts(self) -> None:
        """Removes the unfinished pieces, which can hold one person's tables."""
        shutil.rmtree(self.parts, ignore_errors=True)

    def publish(
        self, deciding: Callable[[], AbstractContextManager] = nullcontext
    ) -> None:
        """Makes this attempt the published result, in one rename.

        Args:
            deciding: Makes the context the switch is carried out in, such as a
                last memory check that no reading may fall behind. It is
                entered after the preparation and left before housekeeping.

        Raises:
            RuntimeError: The attempt lacks one of its named files.
            UnsafeMigrationError: Folders of an earlier layout would be missing
                for a moment on this file system. Nothing was changed.
            Exception: Whatever stopped the preparation or the switch. The
                earlier result is published as before and the attempt is back
                under ``attempts/``.
        """
        own = {} if self._outside is None else self._outside.links
        needed = [*self.names, *own.values()]
        lacking = [n for n in needed if not (self.folder / n).exists()]
        if lacking:
            raise RuntimeError(f"A complete result needs {lacking}.")
        front = self.root / "published"
        before = _target(front)
        real = [n for n in self.names if _is_real_folder(self.root / n)]
        if real:
            self._check_exchange(real, self.root, self._aside("probe"))
        for link in own:
            if _is_real_folder(link):
                aside = self._outside.aside / self.id / ".probe"
                self._check_exchange([link.name], link.parent, aside)
        undo: list[Callable[[], Any]] = []
        try:
            self._prepare(front, before, undo)
            with deciding():
                self._switch(front, f"generations/{self.id}")
        except BaseException:
            self._undo(front, before, undo)
            raise
        self.published = True
        self._clean(before)

    def _try(self, what: str, step: Callable[[], Any]) -> bool:
        try:
            step()
        except OSError as error:
            self.problems.append(f"{what}: {type(error).__name__}")
            return False
        return True

    @property
    def _bridge(self) -> Path:
        return self.root / "generations" / f".bridge-{self.id}"

    def _undo(self, front: Path, before: str | None, names: list) -> None:
        """Takes the preparation back, so that no public path is ever without
        its content.

        First ``published`` leaves the new generation, if it got there. Then the
        names get back what they were. Only when all of them have it does
        ``published`` leave the bridge, which they may still be read through. A
        step that fails is noted, and what it left is still readable.
        """
        new = f"generations/{self.id}"

        def step_back() -> None:
            meanwhile = self._staged or before
            if _target(front) != new:
                return
            if meanwhile is None:  # There was no result, and there is none.
                front.unlink()
            else:
                point(front, meanwhile)

        def restore_front() -> None:
            if before is None:
                front.unlink(missing_ok=True)
            elif _target(front) != before:
                point(front, before)

        def restore_attempt() -> None:
            attempt = self.root / "attempts" / self.id
            for name in (_PUBLIC, _OUTSIDE):
                if (self.folder / name).exists():
                    shutil.rmtree(self.folder / name)
            if self.folder != attempt and self.folder.exists():
                os.replace(self.folder, attempt)
            self.folder = attempt

        back = self._try("undoing", step_back)
        done = [self._try("undoing", step) for step in reversed(names)]
        restored = back and all(done) and self._try("undoing", restore_front)
        if restored and self._bridge.exists():
            self._try("undoing", lambda: shutil.rmtree(self._bridge))
        if _target(front) != new:
            self._try("undoing", restore_attempt)

    def _prepare(self, front: Path, before: str | None, undo: list) -> None:
        """Everything but the switch. ``undo`` gets the way back of each name,
        before the name is touched."""
        target = self.root / "generations" / self.id
        target.parent.mkdir(exist_ok=True)
        attempt, self.folder = self.folder, target
        os.replace(attempt, target)

        wrong = [n for n in self.names if _target(self.root / n) != f"published/{n}"]
        shown = [n for n in wrong if (self.root / n).exists()]
        self._apart, self.set_aside = set(), []
        own = {} if self._outside is None else self._outside.links
        astray = [k for k, v in own.items() if _target(k) != _from(k, self.root / v)]
        # Only a name that shows something has to go on showing it.
        self._led = [link for link in astray if link.exists()]
        if shown or self._led:
            self._make_bridge(front, before, shown)
            self._staged = f"generations/{self._bridge.name}"
            point(front, self._staged)
        for name in wrong:
            link, aside = self.root / name, self._aside(name)
            self._link(link, self._leads_to(name), aside, undo)
        for link in astray:
            self._link_outside(link, undo)
        for name in self.names:
            if _target(self.root / name) != self._leads_to(name):
                raise RuntimeError(f"The link {name} was not made.")
        if not all(leads_to_result(k, self.root, v) for k, v in own.items()):
            raise RuntimeError("A link outside the results was not made.")

    def _leads_to(self, name: str) -> str:
        """Where the link of a name leads at the moment of the switch."""
        inside = f"{_PUBLIC}/{name}" if name in self._apart else name
        return f"published/{inside}"

    def _make_bridge(self, front: Path, before: str | None, names: list[str]) -> None:
        """A stand-in for a generation, that shows what is public now.

        The names become links into ``published`` before the switch. For that
        time ``published`` is a folder of links: to where the content of these
        names is put, and to everything else of the generation before.

        A name can have one content here and another in the generation before.
        ``published/<name>`` is then still that of the generation, and the name
        is read through ``published/.public/<name>``. The new generation has its
        own content under both paths, so the one switch changes both. A name
        outside the root is always read this way, through ``.outside``.
        """
        places = {}
        if before is not None and front.is_dir():
            temporary = (_PUBLIC, _OUTSIDE)
            entries = front.resolve().iterdir()
            places = {p.name: p for p in entries if p.name not in temporary}
        for name in names:
            link = self.root / name
            place = link.resolve() if link.is_symlink() else self._aside(name)
            own = places.get(name)
            if (own is not None and own.resolve() != place) or (
                _target(link) == f"published/{_PUBLIC}/{name}"
            ):
                self._apart.add(name)
                places[f"{_PUBLIC}/{name}"] = place
            else:
                places[name] = place
        for link in self._led:
            place = link.resolve() if link.is_symlink() else self._kept(link)
            places[f"{_OUTSIDE}/{link.name}"] = place
        self._bridge.mkdir()
        if self._led:
            (self._bridge / _OUTSIDE).mkdir()
            (self.folder / _OUTSIDE).mkdir()
            for link in self._led:
                inside = self._outside.links[link]
                os.symlink(f"../{inside}", self.folder / _OUTSIDE / link.name)
        if self._apart:
            (self._bridge / _PUBLIC).mkdir()
            (self.folder / _PUBLIC).mkdir()
            for name in sorted(self._apart):
                os.symlink(f"../{name}", self.folder / _PUBLIC / name)
        for name, place in places.items():
            link = self._bridge / name
            os.symlink(os.path.relpath(place, link.parent.resolve()), link)

    def _aside(self, name: str) -> Path:
        return self.root.resolve() / "legacy" / f"{self.id}.{name}"

    def _kept(self, link: Path) -> Path:
        """Where what stood under a name outside the root is kept."""
        return self._outside.aside.resolve() / self.id / link.name

    def _check_exchange(self, names: list[str], beside: Path, aside: Path) -> None:
        """Refuses, before anything is changed, what cannot be done safely.

        A folder can give its name to a link without a gap only if both change
        places in one step. Two entries of the kinds and places concerned are
        exchanged to see whether the file system does that.
        """
        folder = beside / f".exchange-{self.id}"
        remove: list[Callable[[], None]] = []

        def clear() -> None:
            for path in (folder, aside):
                if path.is_symlink():
                    path.unlink()
                elif path.exists():
                    path.rmdir()
            for step in remove:
                step()

        try:
            remove.append(_make_folders(aside.parent))
            folder.mkdir()
            os.symlink("nowhere", aside)
            exchange(folder, aside)
            if not (folder.is_symlink() and _is_real_folder(aside)):
                raise OSError(errno.ENOTSUP, "nothing was exchanged")
        except OSError as error:
            raise UnsafeMigrationError(names) from error
        finally:
            try:
                clear()
            except BaseException:  # Interrupted: once more, then on with it.
                clear()
                raise

    def _link_outside(self, link: Path, undo: list) -> None:
        """Makes or repairs one link outside the root."""
        target, aside = self.root / self._outside.links[link], self._kept(link)
        if link in self._led:
            target = self.root / "published" / _OUTSIDE / link.name
        old = _target(link)
        if old is not None:
            # The file it leads to stays where it is. A link of someone else's is
            # kept as a link; one into these results, or to what an interrupted
            # attempt set aside, is nobody's.
            place = link.resolve()
            ours = (self.root.resolve(), self._outside.aside.resolve())
            if not any(place.is_relative_to(own) for own in ours):
                remove = _make_folders(aside.parent)

                def restore() -> None:
                    aside.unlink(missing_ok=True)
                    remove()

                undo.append(restore)
                there = os.path.join(link.parent.resolve(), old)
                kept = (
                    old if os.path.isabs(old) else os.path.relpath(there, aside.parent)
                )
                os.symlink(kept, aside)
                self.set_aside.append(link.name)
        elif link.exists():
            self.set_aside.append(link.name)
        self._link(link, _from(link, target), aside, undo)

    def _link(self, link: Path, target: str, aside: Path, undo: list) -> None:
        """Makes or repairs one link; what was there is kept."""
        old = _target(link)
        if old is not None:
            undo.append(lambda: point(link, old))
        elif not link.exists():
            undo.append(lambda: link.unlink(missing_ok=True))
        else:
            remove, folder = _make_folders(aside.parent), link.is_dir()

            def restore() -> None:
                if folder:
                    if link.is_symlink():
                        exchange(link, aside)
                    if aside.is_symlink():
                        aside.unlink()
                elif link.is_symlink():
                    os.replace(aside, link)
                else:
                    aside.unlink(missing_ok=True)  # The file never left its place.
                remove()

            undo.append(restore)
            if folder:
                # In one step the folder is set aside and its name leads there.
                os.symlink(os.path.relpath(aside, link.parent.resolve()), aside)
                try:
                    exchange(link, aside)
                except OSError as error:
                    raise UnsafeMigrationError([link.name]) from error
            else:  # The link replaces the file, which has a second name by then.
                link_or_copy(link, aside)
        self._switch(link, target)

    def _clean(self, before: str | None) -> None:
        """Removes what is no longer needed. The new generation is never touched.

        The generation published before is the last to go, for readers that
        opened it before the switch. The way over ``.public`` is given up once no
        name needs it: both ways lead to the same files by now.
        """
        shortened = [
            self._try("link", lambda n=n: self._switch(self.root / n, f"published/{n}"))
            for n in sorted(self._apart)
        ]
        if self._apart and all(shortened):
            self._try("link", lambda: shutil.rmtree(self.folder / _PUBLIC))
        own = {} if self._outside is None else self._outside.links
        shortened = [
            self._try("link", lambda k=k: self._switch(k, _from(k, self.root / own[k])))
            for k in self._led
        ]
        if self._led and all(shortened):
            self._try("link", lambda: shutil.rmtree(self.folder / _OUTSIDE))
        folder = self.root / "generations"
        try:
            found = [g for g in folder.iterdir() if g.name != self.id]
            bridges = [g for g in found if g.name.startswith(".bridge-")]
            old = [(g.stat().st_mtime_ns, g) for g in found if g not in bridges]
        except OSError as error:
            self.problems.append(f"old generation: {type(error).__name__}")
            return
        for bridge in bridges:
            self._try("bridge", lambda g=bridge: shutil.rmtree(g))
        old.sort(key=lambda item: (f"generations/{item[1].name}" == before, item[0]))
        for _, generation in old[: max(len(old) - (self.keep - 1), 0)]:
            self._try("old generation", lambda g=generation: shutil.rmtree(g))


def file_facts(path: Path, rows: int) -> dict[str, Any]:
    """What :func:`check_files` compares later: rows and content hash."""
    return {"rows": rows, "sha256": sha256_file(path)}


def link_or_copy(source: Path, target: Path) -> None:
    """Puts a saved file somewhere else without a second copy where possible.

    A hard link keeps the bytes a result was published with, whatever a later
    run does to the store. A copy is made where the file system has no links.
    """
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def check_files(
    folder: Path,
    written: Mapping[str, Mapping[str, Any]],
    what: str,
    *,
    before_each: Callable[[], Any] = lambda: None,
    describes: Callable[[str, Mapping[bytes, bytes]], bool] = lambda *_: True,
) -> None:
    """Every written Parquet table is there, unchanged and of its own kind.

    Args:
        folder: Folder of ``<name>.parquet`` files.
        written: name -> :func:`file_facts`.
        what: What to call them in an error.
        before_each: Called before each table, for a memory check.
        describes: ``describes(name, file metadata)``: the footer is right.

    Raises:
        RuntimeError: A table does not read back.
    """
    for name, facts in written.items():
        before_each()
        path = folder / f"{name}.parquet"
        meta = pq.ParquetFile(path).metadata
        if (
            sha256_file(path) != facts["sha256"]
            or meta.num_rows != facts["rows"]
            or not describes(name, meta.metadata or {})
        ):
            raise RuntimeError(f"The {what} {name} does not read back.")


def check_references(
    folder: Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    before_each: Callable[[], Any] = lambda: None,
) -> dict[str, set[tuple[str, str]]]:
    """Every file an index refers to is there and unchanged.

    Args:
        folder: Folder the index paths are relative to.
        rows: Index rows with ``episode_id``, ``table``, ``member``, ``path``
            and ``sha256``.
        before_each: Called before each file, for a memory check.

    Returns:
        episode -> the ``(table, member)`` pairs it has.

    Raises:
        RuntimeError: A file is missing or changed.
    """
    have: dict[str, set[tuple[str, str]]] = {}
    for row in rows:
        before_each()
        path = folder / row["path"]
        if not path.exists() or sha256_file(path) != row["sha256"]:
            raise RuntimeError("A referenced epoch table is missing or changed.")
        have.setdefault(str(row["episode_id"]), set()).add(
            (row["table"], row["member"])
        )
    return have
