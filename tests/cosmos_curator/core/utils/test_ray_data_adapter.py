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

"""Pure-unit tests for the field-to-column codec (``ray_data_adapter``), no Ray needed.

Covers the P4 codec: field<->column round-trip (flat nullable/bytes and nested container
tasks), reconstruction that bypasses ``__attrs_post_init__``, projection-subset
materialization, the opaque fallback, ``IOSpec`` path normalization, and the record-only
honesty guard.
"""

import attrs

from cosmos_curator.core.interfaces.stage_interface import PipelineTask
from cosmos_curator.core.utils import ray_data_adapter as adapter

# Module-level counter used to prove reconstruction does not re-run post-init.
_POST_INIT_CALLS = {"n": 0}


@attrs.define
class _Flat(PipelineTask):
    """Flat task with a required, a ``bytes`` (heavy), and a nullable field."""

    value: str
    payload: bytes = b""
    count: int | None = None


@attrs.define
class _Nested(PipelineTask):
    """Task with container fields that must ride in object columns."""

    name: str
    items: list = attrs.field(factory=list)
    meta: dict = attrs.field(factory=dict)


@attrs.define
class _PostInit(PipelineTask):
    """Task whose ``__attrs_post_init__`` bumps a shared counter."""

    x: int

    def __attrs_post_init__(self) -> None:
        _POST_INIT_CALLS["n"] += 1


# ---- field<->column round-trip ------------------------------------------------


def test_pack_uses_field_columns_plus_type_column() -> None:
    """Packing attrs tasks yields one column per field plus the hidden type column."""
    frame = adapter.pack_tasks([_Flat(value="a"), _Flat(value="b")])
    assert set(frame.columns) == {"value", "payload", "count", adapter.TYPE_COLUMN}
    assert adapter.TASK_COLUMN not in frame.columns


def test_flat_roundtrip_preserves_bytes_and_none() -> None:
    """Round-tripping preserves bytes payloads and ``None`` values exactly."""
    tasks = [_Flat(value="a", payload=b"\x00\x01", count=3), _Flat(value="b")]
    frame = adapter.pack_tasks(tasks)
    out = adapter.unpack_frame(frame)
    assert out == tasks


def test_nested_container_roundtrip() -> None:
    """List/dict fields round-trip unchanged through object columns."""
    tasks = [_Nested(name="n", items=[1, {"k": "v"}], meta={"a": [2, 3]})]
    out = adapter.unpack_frame(adapter.pack_tasks(tasks))
    assert out == tasks


def test_reconstruction_bypasses_post_init() -> None:
    """Reconstruction rebuilds state without re-invoking ``__attrs_post_init__``."""
    task = _PostInit(x=5)
    _POST_INIT_CALLS["n"] = 0
    out = adapter.unpack_frame(adapter.pack_tasks([task]))
    assert out == [task]
    assert _POST_INIT_CALLS["n"] == 0


def test_take_all_rows_roundtrip() -> None:
    """``unpack_rows`` reassembles from row mappings (the ``take_all`` shape)."""
    tasks = [_Flat(value="x", count=1), _Flat(value="y", count=2)]
    rows = adapter.pack_tasks(tasks).to_dict("records")
    assert adapter.unpack_rows(rows) == tasks


# ---- projection-subset materialization ---------------------------------------


def test_materialize_subset_leaves_unread_fields_at_default() -> None:
    """Materializing only ``value`` leaves the unread fields at their attrs defaults."""
    tasks = [_Flat(value="a", payload=b"\xff", count=9)]
    frame = adapter.pack_tasks(tasks)
    (out,) = adapter.unpack_frame(frame, materialize={"value"})
    assert out.value == "a"
    # Unread fields are placeholders (their declared defaults), NOT the real values.
    assert out.payload == b""
    assert out.count is None


# ---- opaque fallback ----------------------------------------------------------


def test_non_attrs_falls_back_to_opaque() -> None:
    """A non-``attrs`` payload list packs into the single opaque column."""
    frame = adapter.pack_tasks([object()])  # type: ignore[list-item]
    assert list(frame.columns) == [adapter.TASK_COLUMN]


def test_heterogeneous_types_fall_back_to_opaque() -> None:
    """Mixing task types packs into the opaque column (schema-stable fallback)."""
    frame = adapter.pack_tasks([_Flat(value="a"), _Nested(name="n")])  # type: ignore[list-item]
    assert list(frame.columns) == [adapter.TASK_COLUMN]


def test_opaque_roundtrip() -> None:
    """The opaque helpers round-trip whole objects by identity."""
    tasks = [_Flat(value="a"), _Flat(value="b")]
    rows = adapter.pack_opaque(tasks).to_dict("records")
    assert adapter.unpack_opaque(rows) == tasks


def test_empty_like_preserves_schema() -> None:
    """``empty_like`` yields a zero-row frame with identical columns."""
    frame = adapter.pack_tasks([_Flat(value="a")])
    empty = adapter.empty_like(frame)
    assert list(empty.columns) == list(frame.columns)
    assert len(empty) == 0


# ---- IOSpec path normalization ------------------------------------------------


def test_top_level_fields_normalizes_nested_paths() -> None:
    """Dotted / indexed paths collapse to their top-level field name."""
    paths = ["videos[].clips[].encoded_data", "session_id", "stage_perf[key]", "a.b.c"]
    assert adapter.top_level_fields(paths) == {"videos", "session_id", "stage_perf", "a"}


# ---- honesty guard ------------------------------------------------------------


def test_validate_reads_env_flag(monkeypatch) -> None:  # noqa: ANN001
    """The guard toggles on truthy values of the env var and off otherwise."""
    monkeypatch.delenv(adapter._VALIDATE_ENV, raising=False)
    assert adapter.validate_reads_enabled() is False
    monkeypatch.setenv(adapter._VALIDATE_ENV, "1")
    assert adapter.validate_reads_enabled() is True


def test_read_tracker_records_and_delegates() -> None:
    """Accessing a wrapped field records its name and delegates to the real value."""
    task = _Flat(value="a", payload=b"\x01\x02")
    sink: set[str] = set()
    adapter.wrap_unread_fields(task, {"payload"}, sink)
    # Delegation: the real bytes behave normally.
    assert task.payload == b"\x01\x02"
    assert len(task.payload) == 2
    assert "payload" in sink


def test_unwrap_restores_real_values() -> None:
    """``unwrap_tracked`` restores the wrapped real value in place."""
    task = _Flat(value="a", payload=b"\x01")
    adapter.wrap_unread_fields(task, {"payload"}, set())
    adapter.unwrap_tracked(task, {"payload"})
    assert isinstance(task.payload, bytes)
    assert task.payload == b"\x01"
