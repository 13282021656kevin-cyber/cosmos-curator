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

"""CPU unit/bridge tests for the Ray Data runner (opaque-column bridge).

These exercise the field/lifecycle bridge directly through ``_apply_stage`` on a
local Ray Data dataset, rather than through ``RayDataRunner.run()`` (which also
performs cluster-wide model download and teardown). The bridge is what P1
delivers: pack -> ``map_batches`` -> unpack, ``None``-drop semantics, and
per-input fan-out. Equivalence is asserted against the plain operator semantics
(``process_data``), which is exactly what any runner must preserve. The P2 GPU
mapping is covered here at unit level (``_runtime_env_for``); the end-to-end GPU
run of ``_GPT2Stage`` is an ``env``-marked test under
``tests/cosmos_curator/pipelines/examples`` so the ``gputest`` task collects it.
"""

from typing import ClassVar

import attrs
import pytest
import ray

from cosmos_curator.core.interfaces.ray_data_runner import (
    _TASK_COLUMN,
    _apply_stage,
    _compute_strategy,
    _is_stateless,
    _pack_tasks,
    _run_node_setup_once,
    _run_stage,
    _runtime_env_for,
)
from cosmos_curator.core.interfaces.stage_contract import IOSpec
from cosmos_curator.core.interfaces.stage_interface import (
    CuratorStage,
    CuratorStageResource,
    CuratorStageSpec,
    PipelineTask,
)
from cosmos_curator.core.utils import ray_data_adapter as adapter


@attrs.define
class _Task(PipelineTask):
    """Minimal task with a mutable value and an untouched heavy field."""

    value: str
    payload: bytes = b""


class _UpperStage(CuratorStage):
    """1:1 CPU stage that uppercases ``value`` (no conda env, no model)."""

    def process_data(self, tasks: list[_Task]) -> list[_Task] | None:  # type: ignore[override]
        for task in tasks:
            task.value = task.value.upper()
        return tasks


class _DropStage(CuratorStage):
    """Stage that discards every batch by returning ``None``."""

    def process_data(self, tasks: list[_Task]) -> list[_Task] | None:  # type: ignore[override] # noqa: ARG002
        return None


class _FanOutStage(CuratorStage):
    """1:N stage that emits two clips per input task."""

    def process_data(self, tasks: list[_Task]) -> list[_Task] | None:  # type: ignore[override]
        out: list[_Task] = []
        for task in tasks:
            out.append(_Task(value=f"{task.value}-a"))
            out.append(_Task(value=f"{task.value}-b"))
        return out


class _EnvStage(CuratorStage):
    """Stage that declares a conda env, to exercise ``_runtime_env_for``."""

    @property
    def conda_env_name(self) -> str | None:
        return "default"


class _GpuStage(CuratorStage):
    """Stage that requests a GPU and a conda env (for ``_runtime_env_for``)."""

    @property
    def resources(self) -> CuratorStageResource:
        return CuratorStageResource(cpus=1.0, gpus=0.8)

    @property
    def conda_env_name(self) -> str | None:
        return "default"


class _GpuNoEnvStage(CuratorStage):
    """GPU stage without a conda env: still needs the CUDA-visibility fix."""

    @property
    def resources(self) -> CuratorStageResource:
        return CuratorStageResource(cpus=1.0, gpus=0.5)


class _StatefulStage(_UpperStage):
    """CPU stage that overrides ``stage_setup``, so it is *not* stateless.

    It must run through the actor-pool path (not the fused task path). It reuses
    ``_UpperStage.process_data`` so its output is still assertable.
    """

    def stage_setup(self) -> None:
        self._ready = True


@pytest.fixture(scope="module")
def _ray_local() -> object:
    """Provide a small local Ray instance for the module."""
    if not ray.is_initialized():
        ray.init(num_cpus=2, ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)
    yield
    ray.shutdown()


def _run_stage_local(tasks: list[_Task], stage: CuratorStage) -> list[_Task]:
    """Apply a single stage to ``tasks`` through the Ray Data bridge and collect."""
    ds = ray.data.from_pandas(_pack_tasks(list(tasks)))
    ds = _apply_stage(ds, CuratorStageSpec(stage))
    return [row[_TASK_COLUMN] for row in ds.take_all()]


# ---- pure unit tests (no Ray) ------------------------------------------------


def test_pack_tasks_roundtrips_and_has_single_column() -> None:
    """Packing yields exactly the opaque column and round-trips objects by identity."""
    tasks = [_Task(value="a"), _Task(value="b")]
    frame = _pack_tasks(tasks)
    assert list(frame.columns) == [_TASK_COLUMN]
    assert list(frame[_TASK_COLUMN]) == tasks


def test_pack_empty_keeps_schema() -> None:
    """An empty pack keeps the schema so dropped batches stay type-compatible."""
    frame = _pack_tasks([])
    assert list(frame.columns) == [_TASK_COLUMN]
    assert frame[_TASK_COLUMN].dtype == object
    assert len(frame) == 0


def test_runtime_env_none_for_default_env() -> None:
    """A CPU stage with no conda env maps to no runtime_env (default environment)."""
    assert _runtime_env_for(_UpperStage()) is None


def test_runtime_env_set_for_conda_stage() -> None:
    """A CPU stage declaring a conda env produces a pixi runtime_env."""
    env = _runtime_env_for(_EnvStage())
    assert env is not None
    assert isinstance(env, ray.runtime_env.RuntimeEnv)
    # CPU stage must NOT carry the GPU CUDA-visibility override.
    assert "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES" not in (env.get("env_vars") or {})


def test_runtime_env_gpu_stage_sets_cuda_masking() -> None:
    """A GPU stage always gets the Ray per-actor CUDA-visibility override."""
    env = _runtime_env_for(_GpuStage())
    assert env is not None
    assert env["env_vars"]["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] == "0"


def test_runtime_env_gpu_stage_without_conda_env_still_masks() -> None:
    """A GPU stage with no conda env still needs the CUDA-visibility override."""
    env = _runtime_env_for(_GpuNoEnvStage())
    assert env is not None
    assert env["env_vars"]["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] == "0"


# ---- bridge behaviour (local Ray) --------------------------------------------


@pytest.mark.usefixtures("_ray_local")
def test_one_to_one_equivalence() -> None:
    """The bridge preserves 1:1 operator semantics."""
    tasks = [_Task(value="hello"), _Task(value="world")]
    out = _run_stage_local(tasks, _UpperStage())
    assert sorted(t.value for t in out) == ["HELLO", "WORLD"]


@pytest.mark.usefixtures("_ray_local")
def test_none_drops_batch() -> None:
    """A stage returning None yields no output rows."""
    tasks = [_Task(value="x"), _Task(value="y")]
    assert _run_stage_local(tasks, _DropStage()) == []


@pytest.mark.usefixtures("_ray_local")
def test_fan_out() -> None:
    """A 1:N stage produces the expected multiplied row count."""
    tasks = [_Task(value="v1"), _Task(value="v2")]
    out = _run_stage_local(tasks, _FanOutStage())
    assert sorted(t.value for t in out) == ["v1-a", "v1-b", "v2-a", "v2-b"]


@pytest.mark.usefixtures("_ray_local")
def test_untouched_field_survives() -> None:
    """A field the stage does not read round-trips unchanged (opaque carry)."""
    tasks = [_Task(value="a", payload=b"\x00\x01"), _Task(value="b", payload=b"\x02")]
    out = _run_stage_local(tasks, _UpperStage())
    by_value = {t.value: t.payload for t in out}
    assert by_value == {"A": b"\x00\x01", "B": b"\x02"}


@pytest.mark.usefixtures("_ray_local")
def test_multi_stage_chain() -> None:
    """Chaining stages composes as expected end to end."""
    tasks = [_Task(value="a"), _Task(value="b")]
    ds = ray.data.from_pandas(_pack_tasks(tasks))
    ds = _apply_stage(ds, CuratorStageSpec(_UpperStage()))
    ds = _apply_stage(ds, CuratorStageSpec(_FanOutStage()))
    out = [row[_TASK_COLUMN] for row in ds.take_all()]
    assert sorted(t.value for t in out) == ["A-a", "A-b", "B-a", "B-b"]


@pytest.mark.usefixtures("_ray_local")
def test_resource_declaration_is_forwarded() -> None:
    """A fractional-CPU stage still runs through the bridge."""

    class _FractionalStage(_UpperStage):
        @property
        def resources(self) -> CuratorStageResource:
            return CuratorStageResource(cpus=0.5, gpus=0.0)

    out = _run_stage_local([_Task(value="q")], _FractionalStage())
    assert out[0].value == "Q"


# ---- P3: compute strategy & stateless classification (no Ray) ----------------


def test_stateless_stage_is_detected() -> None:
    """A stage with no GPU, model, or overridden lifecycle hooks is stateless."""
    assert _is_stateless(_UpperStage()) is True


def test_gpu_stage_is_not_stateless() -> None:
    """A GPU stage is never stateless (must use the actor path)."""
    assert _is_stateless(_GpuNoEnvStage()) is False


def test_stage_overriding_setup_is_not_stateless() -> None:
    """Overriding ``stage_setup`` implies per-worker state -> not stateless."""
    assert _is_stateless(_StatefulStage()) is False


def test_compute_strategy_stateless_is_task_pool() -> None:
    """A stateless stage maps to ``TaskPoolStrategy`` so Ray Data can fuse it."""
    strategy = _compute_strategy(CuratorStageSpec(_UpperStage()))
    assert isinstance(strategy, ray.data.TaskPoolStrategy)


def test_compute_strategy_workers_per_node_scales_by_node_count() -> None:
    """``num_workers_per_node`` becomes a fixed cluster-wide actor pool size."""
    spec = CuratorStageSpec(_StatefulStage(), num_workers_per_node=2)
    strategy = _compute_strategy(spec, num_nodes=3)
    assert isinstance(strategy, ray.data.ActorPoolStrategy)
    # size=6 is encoded as min_size == max_size == 6.
    assert strategy.min_size == 6
    assert strategy.max_size == 6


def test_compute_strategy_fixed_num_workers() -> None:
    """``num_workers`` becomes a fixed-size actor pool of that size."""
    spec = CuratorStageSpec(_StatefulStage(), num_workers=4)
    strategy = _compute_strategy(spec)
    assert isinstance(strategy, ray.data.ActorPoolStrategy)
    assert strategy.min_size == 4
    assert strategy.max_size == 4


def test_compute_strategy_defaults_to_autoscaling_actor_pool() -> None:
    """A stateful stage with no worker hints autoscales from a single actor."""
    strategy = _compute_strategy(CuratorStageSpec(_StatefulStage()))
    assert isinstance(strategy, ray.data.ActorPoolStrategy)
    assert strategy.min_size == 1
    assert strategy.max_size > 1  # unbounded (inf) upper bound


# ---- P3: actor path & per-node setup coordination (local Ray) ----------------


@pytest.mark.usefixtures("_ray_local")
def test_stateful_stage_runs_through_actor_path() -> None:
    """A stateful stage still produces correct output via the actor-pool path."""
    out = _run_stage_local([_Task(value="hi")], _StatefulStage())
    assert out[0].value == "HI"


@ray.remote
class _CallCounter:
    """A tiny Ray actor counting how many times ``inc`` was called."""

    def __init__(self) -> None:
        self._n = 0

    def inc(self) -> None:
        self._n += 1

    def get(self) -> int:
        return self._n


class _NodeSetupCountingStage(CuratorStage):
    """Stage whose ``stage_setup_on_node`` bumps a shared counter actor."""

    def __init__(self, counter: object) -> None:
        self._counter = counter

    def stage_setup_on_node(self) -> None:
        ray.get(self._counter.inc.remote())

    def process_data(self, tasks: list[_Task]) -> list[_Task] | None:  # type: ignore[override]
        return tasks


@pytest.mark.usefixtures("_ray_local")
def test_node_setup_runs_once_across_repeated_calls() -> None:
    """``_run_node_setup_once`` runs the per-node setup exactly once per node."""
    counter = _CallCounter.remote()
    stage = _NodeSetupCountingStage(counter)

    _run_node_setup_once(stage)
    _run_node_setup_once(stage)
    _run_node_setup_once(stage)

    # All three calls target the same (single) node, so setup runs exactly once.
    assert ray.get(counter.get.remote()) == 1


# ---- P4: field-to-column bridge (local Ray) ----------------------------------


def _run_columnar(tasks: list[_Task], stage: CuratorStage) -> list[_Task]:
    """Apply a stage through the P4 field-column bridge and reassemble."""
    ds = ray.data.from_pandas(adapter.pack_tasks(list(tasks)))
    ds = _apply_stage(ds, CuratorStageSpec(stage))
    return adapter.unpack_rows(ds.take_all())


@pytest.mark.usefixtures("_ray_local")
def test_columnar_one_to_one_equivalence() -> None:
    """The field-column bridge preserves 1:1 operator semantics."""
    out = _run_columnar([_Task(value="hello"), _Task(value="world")], _UpperStage())
    assert sorted(t.value for t in out) == ["HELLO", "WORLD"]


@pytest.mark.usefixtures("_ray_local")
def test_columnar_untouched_field_survives() -> None:
    """A field the stage does not touch round-trips unchanged as its own column."""
    tasks = [_Task(value="a", payload=b"\x00\x01"), _Task(value="b", payload=b"\x02")]
    out = _run_columnar(tasks, _UpperStage())
    assert {t.value: t.payload for t in out} == {"A": b"\x00\x01", "B": b"\x02"}


@pytest.mark.usefixtures("_ray_local")
def test_columnar_fan_out_and_drop_share_schema() -> None:
    """Fan-out and drop blocks stay schema-compatible when unioned by ``take_all``."""
    fan = _run_columnar([_Task(value="v1"), _Task(value="v2")], _FanOutStage())
    assert sorted(t.value for t in fan) == ["v1-a", "v1-b", "v2-a", "v2-b"]
    assert _run_columnar([_Task(value="x")], _DropStage()) == []


# ---- P4: projection pushdown (direct, no Ray) --------------------------------


class _PushdownUpper(CuratorStage):
    """1:1 stage declaring only ``value``; asserts ``payload`` is NOT materialized."""

    _contract_io: ClassVar[IOSpec] = IOSpec(task_type="_Task", reads=["value"], writes=["value"])

    def process_data(self, tasks: list[_Task]) -> list[_Task] | None:  # type: ignore[override]
        for task in tasks:
            # Under pushdown, the undeclared heavy field is a placeholder default.
            assert task.payload == b""
            task.value = task.value.upper()
        return tasks


class _ReorderUpper(_PushdownUpper):
    """Same declaration, but returns a same-length REORDERED list (breaks positional carry)."""

    def process_data(self, tasks: list[_Task]) -> list[_Task] | None:  # type: ignore[override]
        super().process_data(tasks)
        return list(reversed(tasks))


def _run_stage_direct(tasks: list[_Task], stage: CuratorStage) -> list[_Task]:
    """Drive ``_run_stage`` in-process on a columnar batch (no Ray actors)."""
    result = _run_stage(stage, adapter.pack_tasks(list(tasks)))
    return adapter.unpack_frame(result)


def test_pushdown_skips_unread_field_but_carries_it() -> None:
    """A declared 1:1 stage never materializes the unread field, yet it survives output."""
    tasks = [_Task(value="a", payload=b"\x01"), _Task(value="b", payload=b"\x02")]
    out = _run_stage_direct(tasks, _PushdownUpper())  # in-stage assert proves non-materialization
    assert {t.value: t.payload for t in out} == {"A": b"\x01", "B": b"\x02"}


def test_pushdown_reorder_does_not_misattach_passthrough() -> None:
    """A same-length reordered result keeps each row paired with its own unread column."""
    tasks = [_Task(value="a", payload=b"\x01"), _Task(value="b", payload=b"\x02")]
    out = _run_stage_direct(tasks, _ReorderUpper())
    # Identity-gated carry falls back to per-object restore: pairing is preserved.
    assert {t.value: t.payload for t in out} == {"A": b"\x01", "B": b"\x02"}


# ---- P4: IOSpec honesty guard (direct, no Ray) -------------------------------


class _LeakyStage(CuratorStage):
    """Declares it reads only ``value`` but actually touches ``payload`` (undeclared)."""

    _contract_io: ClassVar[IOSpec] = IOSpec(task_type="_Task", reads=["value"], writes=["value"])

    def process_data(self, tasks: list[_Task]) -> list[_Task] | None:  # type: ignore[override]
        for task in tasks:
            _ = len(task.payload)  # undeclared read
            task.value = task.value.upper()
        return tasks


def test_honesty_guard_flags_undeclared_read(monkeypatch) -> None:  # noqa: ANN001
    """Validation mode logs a warning when a stage touches an undeclared field."""
    monkeypatch.setenv(adapter._VALIDATE_ENV, "1")
    from loguru import logger  # noqa: PLC0415

    warnings: list[str] = []
    sink_id = logger.add(lambda m: warnings.append(str(m)), level="WARNING")
    try:
        out = _run_stage_direct([_Task(value="a", payload=b"\x01\x02")], _LeakyStage())
    finally:
        logger.remove(sink_id)
    # Correctness holds in validation mode (all fields materialized), and the leak is logged.
    assert out[0].value == "A"
    assert any("undeclared" in w and "payload" in w for w in warnings)
