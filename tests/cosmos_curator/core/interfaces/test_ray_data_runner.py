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

import attrs
import pytest
import ray

from cosmos_curator.core.interfaces.ray_data_runner import (
    _TASK_COLUMN,
    _apply_stage,
    _pack_tasks,
    _runtime_env_for,
)
from cosmos_curator.core.interfaces.stage_interface import (
    CuratorStage,
    CuratorStageResource,
    CuratorStageSpec,
    PipelineTask,
)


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
