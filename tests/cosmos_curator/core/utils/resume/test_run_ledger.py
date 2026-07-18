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
"""Tests for the P1 run ledger: TaskRecord, RunLedger, run_id, resume_key, and the sink wrapper.

All tests use a local ``tmp_path`` output root (no Ray, no remote storage), exercising the same
code paths the driver/sink use in production (``get_storage_client`` returns ``None`` for local
paths, selecting the filesystem branch).
"""

import json
from pathlib import Path

import attrs

from cosmos_curator.core.interfaces.stage_interface import CuratorStage, PipelineTask
from cosmos_curator.core.utils.resume.ledger_sink import LedgerConfig, ledger_sink_wrapper
from cosmos_curator.core.utils.resume.run_ledger import RunLedger, TaskRecord, derive_run_id, digest_input_keys

RUN_ID = "testrun00000000"


@attrs.define
class _KeyedTask(PipelineTask):
    """Task with an opt-in stable resume key."""

    name: str

    def resume_key(self) -> str | None:  # type: ignore[override]
        return f"key-{self.name}"


@attrs.define
class _UnkeyedTask(PipelineTask):
    """Task that opts out of resume (default ``resume_key`` -> None)."""

    name: str


@attrs.define
class _FanInTask(PipelineTask):
    """Fan-in task: one task represents many persisted units (e.g. a shard of clips)."""

    ids: list[str]

    def ledger_completion_keys(self) -> list[str]:  # type: ignore[override]
        return list(self.ids)


class _PassThroughStage(CuratorStage):
    """Terminal-like stage that returns its input unchanged."""

    def process_data(self, tasks: list[PipelineTask]) -> list[PipelineTask] | None:  # type: ignore[override]
        return tasks


class _DropStage(CuratorStage):
    """Stage that drops the batch (returns None)."""

    def process_data(self, tasks: list[PipelineTask]) -> list[PipelineTask] | None:  # type: ignore[override] # noqa: ARG002
        return None


def _record(task_id: str, status: str = "done", ts: float = 1.0) -> TaskRecord:
    return TaskRecord(task_id=task_id, run_id=RUN_ID, status=status, stage="Sink", ts=ts)  # type: ignore[arg-type]


# ---- TaskRecord ---------------------------------------------------------------


def test_task_record_json_roundtrip() -> None:
    """A record serializes to one compact line and parses back to an equal record."""
    rec = _record("t1", "failed", ts=3.5)
    line = rec.to_json()
    assert "\n" not in line
    assert TaskRecord.from_dict(json.loads(line)) == rec


def test_task_record_from_dict_ignores_unknown_keys() -> None:
    """Forward compatibility: unknown fields in a stored record are ignored."""
    data = {"task_id": "t", "run_id": RUN_ID, "status": "done", "stage": "S", "ts": 1.0, "future_field": 42}
    rec = TaskRecord.from_dict(data)
    assert rec.task_id == "t"
    assert rec.stage == "S"


# ---- run_id derivation --------------------------------------------------------


def test_run_id_is_stable_and_order_independent_inputs() -> None:
    """Same shape/params/code/input-set -> same run_id; input order does not matter."""
    a = derive_run_id(stages=["A", "B"], params={"x": 1}, code_version="v1", input_digest=digest_input_keys(["a", "b"]))
    b = derive_run_id(stages=["A", "B"], params={"x": 1}, code_version="v1", input_digest=digest_input_keys(["b", "a"]))
    assert a == b


def test_run_id_changes_when_any_factor_changes() -> None:
    """Changing shape, params, code, or inputs changes the run_id (no silent stale resume)."""
    base = derive_run_id(stages=["A"], params={"x": 1}, code_version="v1", input_digest="d")
    assert base != derive_run_id(stages=["A", "B"], params={"x": 1}, code_version="v1", input_digest="d")
    assert base != derive_run_id(stages=["A"], params={"x": 2}, code_version="v1", input_digest="d")
    assert base != derive_run_id(stages=["A"], params={"x": 1}, code_version="v2", input_digest="d")
    assert base != derive_run_id(stages=["A"], params={"x": 1}, code_version="v1", input_digest="e")


# ---- RunLedger write / read / merge ------------------------------------------


def test_ledger_append_flush_read_roundtrip(tmp_path: Path) -> None:
    """Appended records flush to a shard and are read back by a fresh reader."""
    writer = RunLedger.open(str(tmp_path), RUN_ID)
    writer.append(_record("t1"))
    writer.append(_record("t2"))
    writer.flush()

    reader = RunLedger.open(str(tmp_path), RUN_ID)
    assert {r.task_id for r in reader.read_all()} == {"t1", "t2"}


def test_ledger_no_flush_writes_nothing(tmp_path: Path) -> None:
    """Buffered-but-unflushed records are not visible; empty flush is a no-op."""
    writer = RunLedger.open(str(tmp_path), RUN_ID)
    writer.append(_record("t1"))  # not flushed
    writer.flush()  # flushes t1
    writer.flush()  # empty buffer -> no new shard
    reader = RunLedger.open(str(tmp_path), RUN_ID)
    assert len(reader.read_all()) == 1


def test_ledger_merges_multiple_shards(tmp_path: Path) -> None:
    """Records from several shard files (multiple workers/flushes) all merge on read."""
    w1 = RunLedger.open(str(tmp_path), RUN_ID)
    w1.append(_record("t1"))
    w1.flush()
    w1.append(_record("t2"))
    w1.flush()  # second shard from the same worker

    reader = RunLedger.open(str(tmp_path), RUN_ID)
    assert {r.task_id for r in reader.read_all()} == {"t1", "t2"}


def test_completed_task_ids_and_latest_status_wins(tmp_path: Path) -> None:
    """completed_task_ids reflects the latest status per task (done after a prior failure)."""
    writer = RunLedger.open(str(tmp_path), RUN_ID)
    writer.append(_record("t1", "failed", ts=1.0))
    writer.append(_record("t1", "done", ts=2.0))  # later -> wins
    writer.append(_record("t2", "failed", ts=1.0))
    writer.flush()

    reader = RunLedger.open(str(tmp_path), RUN_ID)
    assert reader.completed_task_ids() == {"t1"}
    assert [r.task_id for r in reader.failed_tasks()] == ["t2"]


def test_summary_counts(tmp_path: Path) -> None:
    """summary() rolls up done/failed counts and the run id."""
    writer = RunLedger.open(str(tmp_path), RUN_ID)
    writer.append(_record("t1", "done"))
    writer.append(_record("t2", "failed"))
    writer.flush()

    summary = RunLedger.open(str(tmp_path), RUN_ID).summary()
    assert summary == {"run_id": RUN_ID, "tasks": 2, "done": 1, "failed": 1}


def test_read_missing_ledger_is_empty(tmp_path: Path) -> None:
    """Reading a run with no shards yet returns nothing rather than erroring."""
    reader = RunLedger.open(str(tmp_path / "nope"), RUN_ID)
    assert reader.read_all() == []
    assert reader.completed_task_ids() == set()


# ---- resume_key on tasks ------------------------------------------------------


def test_resume_key_default_is_none() -> None:
    """Base PipelineTask opts out of resume by default."""
    assert _UnkeyedTask(name="a").resume_key() is None


def test_ledger_completion_keys_default_derives_from_resume_key() -> None:
    """1:1 tasks: completion keys come from resume_key (or empty when opted out)."""
    assert _KeyedTask(name="a").ledger_completion_keys() == ["key-a"]
    assert _UnkeyedTask(name="u").ledger_completion_keys() == []


def test_shard_pipe_task_completion_keys_are_sample_uuids() -> None:
    """Fan-in: ShardPipeTask reports one completion key per packed clip sample."""
    from cosmos_curator.pipelines.video.utils.data_model import ClipSample, ShardPipeTask  # noqa: PLC0415

    samples = [
        ClipSample(uuid=f"c{i}", width=1, height=1, num_frames=1, framerate=1.0, num_bytes=1, clip_location=Path("/x"))
        for i in range(3)
    ]
    task = ShardPipeTask(
        bin_path="b",
        part_num=0,
        samples=samples,
        output_tar_video=Path("v"),
        output_tar_metas=Path("m"),
        output_tar_t5_xxl=Path("t"),
        key_count=3,
    )
    assert task.ledger_completion_keys() == ["c0", "c1", "c2"]


def test_filter_unsharded_clips_skips_completed() -> None:
    """The sharding resume filter drops clips whose uuid is already recorded, keeps the rest."""
    from cosmos_curator.pipelines.video.utils.data_model import ClipSample  # noqa: PLC0415
    from cosmos_curator.pipelines.video.utils.video_pipe_input import filter_unsharded_clips  # noqa: PLC0415

    samples = [
        ClipSample(uuid=f"c{i}", width=1, height=1, num_frames=1, framerate=1.0, num_bytes=1, clip_location=Path("/x"))
        for i in range(3)
    ]
    # None / empty completed set -> unchanged (not resuming).
    assert filter_unsharded_clips(samples, None) == samples
    assert filter_unsharded_clips(samples, set()) == samples
    # Completed clips are removed.
    remaining = filter_unsharded_clips(samples, {"c0", "c2"})
    assert [s.uuid for s in remaining] == ["c1"]


def test_split_pipe_task_resume_key_is_stable() -> None:
    """SplitPipeTask derives a stable uuid5 key from session_id, equal across instances."""
    from cosmos_curator.pipelines.video.utils.data_model import SplitPipeTask, Video  # noqa: PLC0415

    session = "s3://bucket/videos/clip42.mp4"
    t1 = SplitPipeTask(session_id=session, video=Video(input_video=session))
    t2 = SplitPipeTask(session_id=session, video=Video(input_video=session))
    assert t1.resume_key() == t2.resume_key()
    assert t1.resume_key() != SplitPipeTask(session_id="other", video=Video(input_video="other")).resume_key()


# ---- ledger_sink_wrapper ------------------------------------------------------


def _run_wrapped(tasks: list[PipelineTask], stage: CuratorStage, tmp_path: Path) -> RunLedger:
    config = LedgerConfig(output_path=str(tmp_path), run_id=RUN_ID, flush_every=1)
    wrapped = ledger_sink_wrapper(stage, config)
    assert isinstance(wrapped, CuratorStage)
    wrapped.process_data(tasks)
    wrapped.destroy()
    return RunLedger.open(str(tmp_path), RUN_ID)


def test_sink_records_done_for_keyed_tasks(tmp_path: Path) -> None:
    """The wrapper appends one done record per distinct resume_key that flowed through."""
    tasks: list[PipelineTask] = [_KeyedTask(name="a"), _KeyedTask(name="b")]
    ledger = _run_wrapped(tasks, _PassThroughStage(), tmp_path)
    assert ledger.completed_task_ids() == {"key-a", "key-b"}


def test_sink_skips_unkeyed_tasks(tmp_path: Path) -> None:
    """Tasks whose resume_key is None are not recorded (they always re-run)."""
    tasks: list[PipelineTask] = [_UnkeyedTask(name="a")]
    ledger = _run_wrapped(tasks, _PassThroughStage(), tmp_path)
    assert ledger.read_all() == []


def test_sink_dedups_within_batch(tmp_path: Path) -> None:
    """Duplicate resume_keys in one batch produce a single record."""
    tasks: list[PipelineTask] = [_KeyedTask(name="a"), _KeyedTask(name="a")]
    ledger = _run_wrapped(tasks, _PassThroughStage(), tmp_path)
    assert ledger.completed_task_ids() == {"key-a"}


def test_sink_records_nothing_when_stage_drops_batch(tmp_path: Path) -> None:
    """A dropped batch (process_data -> None) records no completion."""
    tasks: list[PipelineTask] = [_KeyedTask(name="a")]
    ledger = _run_wrapped(tasks, _DropStage(), tmp_path)
    assert ledger.read_all() == []


def test_sink_records_all_keys_for_fan_in_task(tmp_path: Path) -> None:
    """A fan-in task records one done per underlying unit (all its completion keys)."""
    tasks: list[PipelineTask] = [_FanInTask(ids=["a", "b", "c"])]
    ledger = _run_wrapped(tasks, _PassThroughStage(), tmp_path)
    assert ledger.completed_task_ids() == {"a", "b", "c"}


def test_sink_preserves_stage_output(tmp_path: Path) -> None:
    """The wrapper is transparent: it returns the wrapped stage's output unchanged."""
    config = LedgerConfig(output_path=str(tmp_path), run_id=RUN_ID, flush_every=1)
    stage = ledger_sink_wrapper(_PassThroughStage(), config)
    assert isinstance(stage, CuratorStage)
    tasks: list[PipelineTask] = [_KeyedTask(name="a")]
    assert stage.process_data(tasks) == tasks
