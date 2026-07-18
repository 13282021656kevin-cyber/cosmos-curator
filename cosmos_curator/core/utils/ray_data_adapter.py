# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Field-to-column codec for the Ray Data runner (phase **P4**).

Phases P1-P3 carried each :class:`PipelineTask` as one opaque, pickled object in a
single Ray Data column (:data:`TASK_COLUMN`). This module implements the P4
*field-to-column* representation described in
``docs/curator/design/ray-data-runner.md``: each top-level ``attrs`` field of a task
becomes its own column, plus a hidden :data:`TYPE_COLUMN` carrying ``module:qualname``
so the exact subclass is reconstructed. This is the **default** representation for
:class:`~cosmos_curator.core.interfaces.ray_data_runner.RayDataRunner`; the opaque
single-column form (:func:`pack_opaque` / :func:`unpack_opaque`) is retained only as a
fallback for non-``attrs`` payloads or heterogeneous blocks.

Design notes / honest limits (see the design doc):

* Every field is packed as an ``object``-dtype column so values (bytes, ``None``, ints,
  nested objects, ``LazyData`` handles) round-trip *exactly* rather than being coerced by
  pandas (``None`` -> ``NaN``, ``int`` -> ``int64``). An ``object`` column stores the live
  Python handle, so a stored ``LazyData`` is *never* force-resolved by columnarization (its
  zero-copy Plasma lifecycle is preserved). Native Arrow scalar columns (for pyarrow-format
  transport / checkpointing) are a further optimization noted in the design doc.
* **Reconstruction bypasses ``__init__``.** Tasks are rebuilt with ``cls.__new__(cls)`` +
  ``object.__setattr__`` per field, keyed on ``field.name`` (never ``field.alias``). This
  deliberately skips ``__attrs_post_init__`` and validators: the stored state is already
  post-init-normalized, so re-running a guard (e.g. ``SplitPipeTask``'s empty-``videos``
  check) on a round-trip would be wrong. It also works for frozen ``attrs`` classes.
* **Projection pushdown is top-level only.** ``IOSpec`` paths such as
  ``videos[].clips[].encoded_data`` normalize to the top-level ``videos`` column
  (:func:`top_level_fields`); genuine nested-sub-field pushdown is out of scope for P4.
* **Honesty guard** (:func:`validate_reads_enabled` / :class:`ReadTracker`) is a
  record-only, top-level-granularity debug aid gated by the ``CC_RAYDATA_VALIDATE_IOSPEC``
  environment variable; it logs (never raises) when a stage touches an undeclared field.
"""

import importlib
import os
from collections.abc import Iterable, Mapping
from typing import Any, cast

import attrs
import pandas as pd

from cosmos_curator.core.interfaces.stage_interface import PipelineTask

# Opaque single-column fallback (the P1 representation).
TASK_COLUMN = "__cc_task__"
# Hidden column carrying ``module:qualname`` so the exact subclass is reconstructed on the
# columnar path. The double-underscore prefix avoids collisions with real task fields.
TYPE_COLUMN = "__cc_type__"

# Environment variable that enables the record-only ``IOSpec`` honesty guard.
_VALIDATE_ENV = "CC_RAYDATA_VALIDATE_IOSPEC"

# Cache of resolved ``module:qualname`` -> class, so per-row reconstruction stays cheap.
_TYPE_CACHE: dict[str, type[PipelineTask]] = {}


# --------------------------------------------------------------------------------------
# Type reference carry
# --------------------------------------------------------------------------------------
def _type_ref(cls: type) -> str:
    """Return the ``module:qualname`` reference stored in :data:`TYPE_COLUMN`."""
    return f"{cls.__module__}:{cls.__qualname__}"


def _resolve_type(ref: str) -> type[PipelineTask]:
    """Resolve a ``module:qualname`` reference back to its class (cached)."""
    cached = _TYPE_CACHE.get(ref)
    if cached is not None:
        return cached
    module_name, _, qualname = ref.partition(":")
    obj: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    resolved = cast("type[PipelineTask]", obj)
    _TYPE_CACHE[ref] = resolved
    return resolved


# --------------------------------------------------------------------------------------
# IOSpec path normalization
# --------------------------------------------------------------------------------------
def top_level_fields(paths: Iterable[str]) -> set[str]:
    """Normalize ``IOSpec`` path entries to their top-level ``attrs`` field names.

    Pushdown operates at top-level-field granularity, so a nested path collapses to its
    root field, e.g. ``videos[].clips[].encoded_data`` -> ``videos`` and
    ``stage_perf[key]`` -> ``stage_perf``.

    Args:
        paths: ``IOSpec.reads`` / ``IOSpec.writes`` entries.

    Returns:
        The set of distinct top-level field names referenced.

    """
    result: set[str] = set()
    for path in paths:
        # Split on the first structural delimiter ('.' for attribute, '[' for index/key).
        root = path.split(".", 1)[0].split("[", 1)[0].strip()
        if root:
            result.add(root)
    return result


# --------------------------------------------------------------------------------------
# attrs field helpers
# --------------------------------------------------------------------------------------
def _is_columnarizable(tasks: list[Any]) -> bool:
    """Return whether ``tasks`` is a non-empty, homogeneous list of ``attrs`` instances."""
    if not tasks:
        return False
    first_type = type(tasks[0])
    if not attrs.has(first_type):
        return False
    return all(type(t) is first_type for t in tasks)


def field_names(cls: type) -> list[str]:
    """Return the ``attrs`` field names of ``cls`` (keyed on ``name``, not ``alias``)."""
    return [f.name for f in attrs.fields(cls)]


def _default_for(field: "attrs.Attribute[Any]") -> object:
    """Return a benign default for an unmaterialized field during pushdown unpack.

    Uses the field's declared ``attrs`` default where available (invoking a no-arg
    ``Factory``), otherwise ``None``. The value is a placeholder only: on the pushdown
    path the field's real value is carried through the Arrow block, not read from here.
    """
    default: Any = field.default
    if default is attrs.NOTHING:
        return None
    if isinstance(default, attrs.Factory):  # type: ignore[arg-type]
        return None if default.takes_self else default.factory()
    return default


# --------------------------------------------------------------------------------------
# Opaque fallback codec (P1 representation, retained)
# --------------------------------------------------------------------------------------
def pack_opaque(tasks: list[PipelineTask]) -> pd.DataFrame:
    """Pack tasks into the single opaque object column (P1 fallback).

    ``object`` dtype is forced so an empty frame still round-trips as the same schema.
    """
    return pd.DataFrame({TASK_COLUMN: pd.Series(list(tasks), dtype=object)})


def unpack_opaque(rows: Iterable[Mapping[str, Any]]) -> list[PipelineTask]:
    """Reassemble tasks from opaque rows (each carries the whole object)."""
    return [row[TASK_COLUMN] for row in rows]


# --------------------------------------------------------------------------------------
# Field-to-column codec (P4 default representation)
# --------------------------------------------------------------------------------------
def pack_tasks(tasks: list[PipelineTask]) -> pd.DataFrame:
    """Pack a homogeneous list of tasks into one column per top-level ``attrs`` field.

    Scalars become native pandas columns; containers / nested objects / ``LazyData``
    become ``object``-dtype columns (the live handle is stored, never resolved). A hidden
    :data:`TYPE_COLUMN` carries the class reference for reconstruction.

    Falls back to :func:`pack_opaque` when the list is empty, non-``attrs``, or mixes
    types (so the caller always gets a valid, schema-stable frame).

    Args:
        tasks: The tasks to pack.

    Returns:
        A DataFrame with one column per field plus :data:`TYPE_COLUMN`, or the opaque
        single-column frame for the fallback cases.

    """
    if not _is_columnarizable(tasks):
        return pack_opaque(tasks)

    cls = type(tasks[0])
    data: dict[str, Any] = {}
    for field in attrs.fields(cls):
        # Force object dtype so exact Python values (bytes, None, nested objects,
        # LazyData handles) round-trip unchanged rather than being coerced by pandas.
        data[field.name] = pd.Series([getattr(t, field.name) for t in tasks], dtype=object)
    data[TYPE_COLUMN] = pd.Series([_type_ref(cls)] * len(tasks), dtype=object)
    return pd.DataFrame(data)


def _unpack_row(row: Mapping[str, Any], materialize: set[str] | None) -> PipelineTask:
    """Reconstruct a single task from a row mapping.

    Args:
        row: A row's column -> value mapping. If it lacks :data:`TYPE_COLUMN` it is
            treated as an opaque row and the whole object is returned from
            :data:`TASK_COLUMN`.
        materialize: When a set, only those fields are populated from the row; the rest
            receive :func:`_default_for` placeholders (their real values ride the block).
            ``None`` materializes every field.

    Returns:
        The reconstructed task object.

    """
    if TYPE_COLUMN not in row:
        return cast("PipelineTask", row[TASK_COLUMN])

    cls = _resolve_type(row[TYPE_COLUMN])
    obj = cls.__new__(cls)
    for field in attrs.fields(cls):
        value = row[field.name] if (materialize is None or field.name in materialize) else _default_for(field)
        object.__setattr__(obj, field.name, value)
    return obj


def unpack_rows(rows: Iterable[Mapping[str, Any]], materialize: set[str] | None = None) -> list[PipelineTask]:
    """Reassemble tasks from row mappings (e.g. ``Dataset.take_all()`` output)."""
    return [_unpack_row(row, materialize) for row in rows]


def unpack_frame(frame: pd.DataFrame, materialize: set[str] | None = None) -> list[PipelineTask]:
    """Reassemble tasks from a pandas batch produced by ``batch_format="pandas"``.

    Args:
        frame: The batch. The opaque single-column form is detected and handled.
        materialize: See :func:`_unpack_row`.

    Returns:
        The reconstructed task objects.

    """
    if TYPE_COLUMN not in frame.columns:
        return list(frame[TASK_COLUMN])
    records = cast("list[dict[str, Any]]", frame.to_dict("records"))
    return [_unpack_row(row, materialize) for row in records]


def empty_like(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a zero-row frame with the same columns/dtypes as ``frame``.

    Used to emit a dropped batch that stays schema-compatible with the stage's other
    output blocks (Ray Data unions blocks by schema).
    """
    return frame.iloc[0:0].copy()


# --------------------------------------------------------------------------------------
# IOSpec honesty guard (record-only, top-level granularity, env-flagged)
# --------------------------------------------------------------------------------------
def validate_reads_enabled() -> bool:
    """Return whether the record-only ``IOSpec`` honesty guard is enabled."""
    return os.environ.get(_VALIDATE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


class ReadTracker:
    """Transparent-ish proxy that records access to an undeclared top-level field.

    Wraps the field's *real* value so the stage keeps working, and appends the field name
    to a shared ``sink`` on any attribute / item / common-dunder access. This is a
    record-only debug aid (never raises); it over-reports for defensive checks and
    ``__eq__``/``__repr__``, which is acceptable and documented. It cannot distinguish a
    declared nested read from an undeclared one — it validates *top-level* honesty only.
    """

    __slots__ = ("_cc_name", "_cc_sink", "_cc_value")

    def __init__(self, name: str, value: Any, sink: set[str]) -> None:  # noqa: ANN401 - proxy wraps any value
        """Wrap ``value`` for field ``name``, recording accesses into ``sink``."""
        object.__setattr__(self, "_cc_name", name)
        object.__setattr__(self, "_cc_value", value)
        object.__setattr__(self, "_cc_sink", sink)

    def _record(self) -> Any:  # noqa: ANN401 - returns the wrapped value of any type
        object.__getattribute__(self, "_cc_sink").add(object.__getattribute__(self, "_cc_name"))
        return object.__getattribute__(self, "_cc_value")

    def __getattr__(self, item: str) -> Any:  # noqa: ANN401 - delegates to the real value
        """Record the access and delegate attribute lookup to the real value."""
        return getattr(self._record(), item)

    def __getitem__(self, item: Any) -> Any:  # noqa: ANN401 - delegates to the real value
        """Record the access and delegate item lookup to the real value."""
        return self._record()[item]

    def __iter__(self) -> Any:  # noqa: ANN401 - delegates to the real value
        """Record the access and delegate iteration to the real value."""
        return iter(self._record())

    def __len__(self) -> int:
        """Record the access and delegate ``len`` to the real value."""
        return len(self._record())

    def __bool__(self) -> bool:
        """Record the access and delegate truthiness to the real value."""
        return bool(self._record())

    def __eq__(self, other: object) -> bool:
        """Record the access and delegate equality to the real value."""
        return bool(self._record() == other)

    def __hash__(self) -> int:
        """Record the access and delegate hashing to the real value."""
        return hash(self._record())

    def __repr__(self) -> str:
        """Record the access and delegate ``repr`` to the real value."""
        return repr(self._record())


def wrap_unread_fields(task: PipelineTask, unread: set[str], sink: set[str]) -> None:
    """Wrap a task's unread fields in :class:`ReadTracker`s for the honesty guard.

    Args:
        task: The task whose unread fields to instrument (mutated in place).
        unread: Top-level field names the stage did *not* declare in ``IOSpec.reads``.
        sink: Shared set that accumulates the names of fields the stage actually touches.

    """
    for name in unread:
        real = getattr(task, name)
        object.__setattr__(task, name, ReadTracker(name, real, sink))


def unwrap_tracked(task: PipelineTask, names: Iterable[str]) -> None:
    """Restore the real values wrapped by :func:`wrap_unread_fields` (validation mode).

    Args:
        task: The task to restore in place.
        names: The field names that may hold a :class:`ReadTracker`.

    """
    for name in names:
        current = getattr(task, name)
        if isinstance(current, ReadTracker):
            object.__setattr__(task, name, object.__getattribute__(current, "_cc_value"))
