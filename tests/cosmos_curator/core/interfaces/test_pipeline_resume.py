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
"""P3 cold-resume tests: run_id derivation, driver-level input filtering, end-to-end via run_pipeline.

These use a fake runner so no Ray / model download is involved; they exercise the driver logic in
``pipeline_interface`` that decides which tasks to skip on resume and how the ``run_id`` is derived.
"""

import argparse
from pathlib import Path

import attrs

from cosmos_curator.core.interfaces import pipeline_interface
from cosmos_curator.core.interfaces.pipeline_interface import (
    _filter_completed_tasks,
    _finalize_ledger_config,
    _params_for_run_id,
    _raw_stage_names,
    run_pipeline,
)
from cosmos_curator.core.interfaces.runner_interface import RunnerInterface
from cosmos_curator.core.interfaces.stage_interface import CuratorStage, CuratorStageSpec, PipelineTask
from cosmos_curator.core.utils.resume.ledger_sink import LedgerConfig
from cosmos_curator.core.utils.resume.run_ledger import RunLedger, TaskRecord

RUN_ID = "fixedrun00000000"


@attrs.define
class _KeyedTask(PipelineTask):
    """Task with an opt-in stable resume key."""

    name: str

    def resume_key(self) -> str | None:  # type: ignore[override]
        return f"key-{self.name}"


@attrs.define
class _UnkeyedTask(PipelineTask):
    """Task that opts out of resume (resume_key -> None)."""

    name: str


class _PassThroughStage(CuratorStage):
    """Terminal-like stage returning its input unchanged."""

    def process_data(self, tasks: list[PipelineTask]) -> list[PipelineTask] | None:  # type: ignore[override]
        return tasks


class _RecordingRunner(RunnerInterface):
    """Fake runner that records the (already-filtered) input it receives and echoes it back."""

    def __init__(self) -> None:
        self.received: list[PipelineTask] = []
        self.ran: bool = False

    def run(
        self,
        input_tasks: list[PipelineTask],
        stage_specs: list[CuratorStageSpec],  # noqa: ARG002
        model_weights_prefix: str,  # noqa: ARG002
        execution_mode: str = "AUTO",  # noqa: ARG002
    ) -> list[PipelineTask] | None:
        self.ran = True
        self.received = list(input_tasks)
        return input_tasks


def _done_record(task_id: str) -> TaskRecord:
    return TaskRecord(task_id=task_id, run_id=RUN_ID, status="done", stage="Sink", ts=1.0)


def _seed_completed(tmp_path: Path, *task_ids: str) -> None:
    ledger = RunLedger.open(str(tmp_path), RUN_ID)
    for task_id in task_ids:
        ledger.append(_done_record(task_id))
    ledger.flush()


# ---- run_id derivation helpers ------------------------------------------------


def test_raw_stage_names_from_mixed_sequence() -> None:
    """Stage names are read from both bare stages and specs, in order."""
    stages = [_PassThroughStage(), CuratorStageSpec(_PassThroughStage())]
    assert _raw_stage_names(stages) == ["_PassThroughStage", "_PassThroughStage"]


def test_params_for_run_id_excludes_non_output_affecting_flags() -> None:
    """Resume / runner / verbosity flags are excluded so a resumed run matches the original."""
    ns = argparse.Namespace(resume=True, runner="ray_data", verbose=True, input_path="/data", threshold=0.5)
    params = _params_for_run_id(ns)
    assert params == {"input_path": "/data", "threshold": 0.5}


def test_run_id_is_independent_of_resume_flag(tmp_path: Path) -> None:
    """Toggling --resume (or --runner) does not change the derived run_id."""
    stages = [_PassThroughStage()]
    tasks = [_KeyedTask(name="a")]
    base = LedgerConfig(output_path=str(tmp_path), run_id="")

    off = _finalize_ledger_config(base, stages, tasks, argparse.Namespace(resume=False, runner="xenna", x=1))
    on = _finalize_ledger_config(base, stages, tasks, argparse.Namespace(resume=True, runner="ray_data", x=1))
    changed = _finalize_ledger_config(base, stages, tasks, argparse.Namespace(resume=False, runner="xenna", x=2))

    assert off.run_id == on.run_id
    assert off.run_id != changed.run_id
    assert off.run_id  # non-empty


def test_finalize_preserves_explicit_run_id(tmp_path: Path) -> None:
    """A caller-supplied run_id is left untouched (no derivation)."""
    cfg = LedgerConfig(output_path=str(tmp_path), run_id="explicit")
    out = _finalize_ledger_config(cfg, [_PassThroughStage()], [_KeyedTask(name="a")], None)
    assert out.run_id == "explicit"


# ---- driver-level input filtering --------------------------------------------


def test_filter_skips_completed_keeps_pending(tmp_path: Path) -> None:
    """Completed tasks are dropped; pending ones stay."""
    _seed_completed(tmp_path, "key-a")
    cfg = LedgerConfig(output_path=str(tmp_path), run_id=RUN_ID)
    kept = _filter_completed_tasks([_KeyedTask(name="a"), _KeyedTask(name="b")], cfg)
    assert [t.name for t in kept] == ["b"]


def test_filter_keeps_unkeyed_tasks(tmp_path: Path) -> None:
    """Tasks that opt out of resume (resume_key None) always re-run, even if others are done."""
    _seed_completed(tmp_path, "key-a")
    cfg = LedgerConfig(output_path=str(tmp_path), run_id=RUN_ID)
    kept = _filter_completed_tasks([_KeyedTask(name="a"), _UnkeyedTask(name="u")], cfg)
    assert [type(t).__name__ for t in kept] == ["_UnkeyedTask"]


def test_filter_empty_ledger_keeps_all(tmp_path: Path) -> None:
    """With no completed records, the full input set is kept."""
    cfg = LedgerConfig(output_path=str(tmp_path), run_id=RUN_ID)
    kept = _filter_completed_tasks([_KeyedTask(name="a"), _KeyedTask(name="b")], cfg)
    assert len(kept) == 2


# ---- end-to-end through run_pipeline -----------------------------------------


def test_run_pipeline_resume_filters_before_runner(tmp_path: Path) -> None:
    """run_pipeline(resume=True) hands the runner only the not-yet-completed tasks."""
    _seed_completed(tmp_path, "key-a")
    runner = _RecordingRunner()
    cfg = LedgerConfig(output_path=str(tmp_path), run_id=RUN_ID)
    tasks: list[PipelineTask] = [_KeyedTask(name="a"), _KeyedTask(name="b")]

    run_pipeline(tasks, [_PassThroughStage()], runner=runner, ledger_config=cfg, resume=True)

    assert [t.name for t in runner.received] == ["b"]  # type: ignore[attr-defined]


def test_run_pipeline_resume_all_completed_short_circuits(tmp_path: Path) -> None:
    """When resume filters everything, run_pipeline returns [] without invoking the runner."""
    _seed_completed(tmp_path, "key-a", "key-b")
    runner = _RecordingRunner()
    cfg = LedgerConfig(output_path=str(tmp_path), run_id=RUN_ID)
    tasks: list[PipelineTask] = [_KeyedTask(name="a"), _KeyedTask(name="b")]

    result = run_pipeline(tasks, [_PassThroughStage()], runner=runner, ledger_config=cfg, resume=True)

    assert result == []
    assert runner.ran is False  # engine never handed an empty input set


def test_run_pipeline_no_resume_runs_full_set(tmp_path: Path) -> None:
    """Without resume, all tasks reach the runner even if the ledger has completions."""
    _seed_completed(tmp_path, "key-a")
    runner = _RecordingRunner()
    cfg = LedgerConfig(output_path=str(tmp_path), run_id=RUN_ID)
    tasks: list[PipelineTask] = [_KeyedTask(name="a"), _KeyedTask(name="b")]

    run_pipeline(tasks, [_PassThroughStage()], runner=runner, ledger_config=cfg, resume=False)

    assert {t.name for t in runner.received} == {"a", "b"}  # type: ignore[attr-defined]


def test_run_pipeline_resume_without_ledger_warns_and_runs_all() -> None:
    """resume=True with no ledger_config is a no-op filter (full set), not an error."""
    runner = _RecordingRunner()
    tasks: list[PipelineTask] = [_KeyedTask(name="a"), _KeyedTask(name="b")]
    result = run_pipeline(tasks, [_PassThroughStage()], runner=runner, resume=True)
    assert len(result) == 2
    assert len(runner.received) == 2  # type: ignore[attr-defined]


def test_run_pipeline_reads_resume_from_args(tmp_path: Path) -> None:
    """The resume decision also honors args.resume (the CLI flag)."""
    _seed_completed(tmp_path, "key-a")
    runner = _RecordingRunner()
    cfg = LedgerConfig(output_path=str(tmp_path), run_id=RUN_ID)
    tasks: list[PipelineTask] = [_KeyedTask(name="a"), _KeyedTask(name="b")]
    args = argparse.Namespace(resume=True)

    run_pipeline(tasks, [_PassThroughStage()], runner=runner, ledger_config=cfg, args=args)

    assert [t.name for t in runner.received] == ["b"]  # type: ignore[attr-defined]


def test_module_exposes_run_pipeline() -> None:
    """Smoke check that the public entrypoint is importable from the module."""
    assert callable(pipeline_interface.run_pipeline)
