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
"""Transparent completion sink for the run ledger (phase **P1**).

A curation pipeline records task completion by wrapping its **terminal** stage: after the wrapped
stage's ``process_data`` runs, the wrapper appends a ``done`` :class:`TaskRecord` for each output
task that exposes a :meth:`PipelineTask.resume_key`. This mirrors the in-place class-swap used by
``stage_save_wrapper`` (:mod:`cosmos_curator.core.utils.misc.stage_replay`), so stage code is
unchanged and all instance state is preserved.

P1 records only ``done`` (observability + the future resume skip-set); failure records and the
``--resume`` input filter come in later phases. Records are buffered per worker and flushed to a
shard file every ``flush_every`` records and on ``destroy``.
"""

import time
from typing import cast

import attrs
from loguru import logger

from cosmos_curator.core.interfaces.stage_interface import CuratorStage, CuratorStageSpec, PipelineTask
from cosmos_curator.core.utils.resume.run_ledger import RunLedger, TaskRecord


@attrs.define
class LedgerConfig:
    """Configuration for the transparent ledger completion sink.

    Args:
        output_path: Pipeline output root; the ledger lives under ``<output_path>/_ledger/<run_id>``.
        run_id: Stable id scoping this run's ledger (see ``run_ledger.derive_run_id``).
        profile_name: Storage profile for remote output paths.
        flush_every: Buffered-record threshold that triggers a shard write (also flushed on destroy).

    """

    output_path: str
    run_id: str
    profile_name: str = "default"
    flush_every: int = 128


def _completion_keys_of(task: PipelineTask, stage_name: str) -> list[str]:
    """Return a task's ledger completion keys, treating any error as "opt out" (never fail the run).

    Uses :meth:`PipelineTask.ledger_completion_keys` so fan-in tasks (one task -> many persisted
    units) record a ``done`` per underlying unit.
    """
    try:
        return task.ledger_completion_keys()
    except Exception as exc:  # noqa: BLE001 - a bad completion key must not fail the run
        logger.warning(f"[LedgerSink] {stage_name}: ledger_completion_keys() raised, skipping: {exc}")
        return []


def _append_done_records(ledger: RunLedger, tasks: list[PipelineTask], stage_name: str, run_id: str) -> int:
    """Append one ``done`` record per distinct completion key in ``tasks``; return how many were added."""
    now = time.time()
    seen: set[str] = set()
    for task in tasks:
        for key in _completion_keys_of(task, stage_name):
            if not key or key in seen:
                continue
            seen.add(key)
            ledger.append(TaskRecord(task_id=key, run_id=run_id, status="done", stage=stage_name, ts=now))
    return len(seen)


def _make_ledger_sink_class[StageT: CuratorStage](stage_cls: type[StageT], config: LedgerConfig) -> type[StageT]:
    """Return a subclass of ``stage_cls`` that appends completion records after ``process_data``."""
    base_name = stage_cls.__name__

    class LedgerSinkStage(stage_cls):  # type: ignore[valid-type, misc]
        _ledger_config = config
        _ledger_stage_name = base_name

        def _cc_ledger_handle(self) -> RunLedger:
            """Lazily open this worker's ledger (host/pid are captured in the worker process)."""
            ledger = getattr(self, "_cc_ledger", None)
            if ledger is None:
                ledger = RunLedger.open(config.output_path, config.run_id, profile_name=config.profile_name)
                self._cc_ledger = ledger
                self._cc_pending = 0
            return ledger

        def _cc_record_done(self, tasks: list[PipelineTask]) -> None:
            ledger = self._cc_ledger_handle()
            self._cc_pending += _append_done_records(ledger, tasks, base_name, config.run_id)
            if self._cc_pending >= config.flush_every:
                ledger.flush()
                self._cc_pending = 0

        def process_data(self, tasks: list[PipelineTask]) -> list[PipelineTask] | None:
            outputs = super().process_data(tasks)
            self._cc_record_done(list(outputs) if outputs else [])
            return cast("list[PipelineTask] | None", outputs)

        def destroy(self) -> None:
            ledger = getattr(self, "_cc_ledger", None)
            if ledger is not None:
                ledger.flush()
            super().destroy()

    LedgerSinkStage.__name__ = f"{base_name}WithLedger"
    LedgerSinkStage.__qualname__ = LedgerSinkStage.__name__
    return cast("type[StageT]", LedgerSinkStage)


def ledger_sink_wrapper(
    stage: CuratorStage | CuratorStageSpec,
    config: LedgerConfig,
) -> CuratorStage | CuratorStageSpec:
    """Wrap a stage's ``process_data`` so it appends ``done`` records after running.

    Swaps the instance's class in place (like ``stage_save_wrapper``), preserving all state. Apply
    this to the pipeline's terminal stage so a ``done`` record means "the task's artifacts are
    persisted".

    Args:
        stage: The terminal stage (or its spec) to wrap.
        config: Ledger sink configuration.

    Returns:
        The same stage/spec with its class swapped to the ledger-recording subclass.

    """
    _stage = cast("CuratorStage", stage.stage) if isinstance(stage, CuratorStageSpec) else stage
    logger.info(
        f"[LedgerSink] recording completion for terminal stage {_stage.__class__.__name__} "
        f"-> {config.output_path}/_ledger/{config.run_id}",
    )
    _stage.__class__ = _make_ledger_sink_class(_stage.__class__, config)
    if isinstance(stage, CuratorStage):
        return _stage
    stage.stage = _stage
    return stage
