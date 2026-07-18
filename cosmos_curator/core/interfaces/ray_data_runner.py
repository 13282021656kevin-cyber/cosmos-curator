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
"""Ray Data implementation of :class:`RunnerInterface`.

This runner executes the *same* ``CuratorStage`` operators and ``PipelineTask``
payloads as :class:`~cosmos_curator.core.interfaces.runner_interface.XennaRunner`,
but on top of Ray Data instead of Cosmos-Xenna. The operator and interface layers
are unchanged; all engine-specific translation lives here.

This covers phases **P1 (skeleton)** and **P2 (GPU & environments)** of the runner
described in ``docs/curator/design/ray-data-runner.md``. It uses the simplest possible bridge:
each ``PipelineTask`` is carried as an opaque, picklable object in a single Ray
Data column (:data:`_TASK_COLUMN`). This is correct but forfeits columnar
transport and projection pushdown; the field-to-column representation that
realises the performance thesis is a later phase (P4). Supported so far:

* CPU **and GPU** stateful stages (``stage_setup`` / ``process_data`` / ``destroy``).
* ``stage_batch_size`` -> ``map_batches(batch_size=...)``.
* Resources -> ``num_cpus`` / ``num_gpus``.
* ``conda_env_name`` -> pixi ``runtime_env``; GPU stages get
  :func:`ray_data_gpu_runtime_env` (Ray per-actor CUDA masking).
* ``process_data`` returning ``None`` drops that batch's data.

Deferred to later phases: per-node ``stage_setup_on_node`` coordination (runs it
per worker with a warning), ``num_workers_per_node`` translation, and
``TaskPoolStrategy`` fusion.
"""

from typing import TypeVar

import pandas as pd
import ray
from loguru import logger

from cosmos_curator.core.interfaces.runner_interface import RunnerInterface
from cosmos_curator.core.interfaces.stage_interface import CuratorStage, CuratorStageSpec, PipelineTask
from cosmos_curator.core.utils.infra import ray_cluster_utils
from cosmos_curator.core.utils.pixi_runtime_envs import PixiRuntimeEnv, ray_data_gpu_runtime_env

T = TypeVar("T", bound=PipelineTask)

# Name of the opaque object column carrying whole ``PipelineTask`` objects in P1.
# The double-underscore prefix keeps it from colliding with real task fields once
# the field-to-column representation (P4) introduces per-field columns.
_TASK_COLUMN = "__cc_task__"


class _CuratorStageActor:
    """Adapt a ``CuratorStage`` to a Ray Data ``map_batches`` callable class.

    The stage lifecycle is mapped onto the actor lifecycle:

    * ``__init__``  -> ``stage_setup_on_node`` (P1: per worker, warned) + ``stage_setup``
    * ``__call__``  -> unpack tasks -> ``process_data`` -> pack tasks
    * ``__del__``   -> ``destroy``

    In P1 the batch is a single-column :class:`pandas.DataFrame` whose
    :data:`_TASK_COLUMN` holds the opaque task objects.
    """

    def __init__(self, stage: CuratorStage) -> None:
        """Instantiate the stage in the worker and run its setup hooks.

        Args:
            stage: The curator stage to execute. It is (de)serialised into the
                Ray actor by Ray Data.

        """
        self._stage = stage
        # P1: Ray Data has no per-node setup hook. Run the per-node setup here and
        # warn; a detached-actor coordinator that runs it exactly once per node is
        # a later phase (see design doc, `_NodeOnce`). `stage_setup_on_node` is
        # expected to be idempotent, so running it per worker is safe if wasteful.
        logger.warning(
            f"[RayDataRunner] Running stage_setup_on_node per worker for "
            f"{type(stage).__name__}; per-node coordination is not yet implemented."
        )
        self._stage.stage_setup_on_node()
        self._stage.stage_setup()

    def __call__(self, batch: pd.DataFrame) -> pd.DataFrame:
        """Process one batch of tasks through the stage.

        Args:
            batch: A single-column DataFrame of opaque task objects.

        Returns:
            A single-column DataFrame of the stage's output tasks. An empty
            DataFrame is returned when the stage yields no output (``None`` or an
            empty list), which drops the batch's data from the dataset.

        """
        tasks: list[PipelineTask] = list(batch[_TASK_COLUMN])
        outputs = self._stage.process_data(tasks)
        # `None` means "discard this batch's data" (not "terminate the stream").
        if not outputs:
            return _pack_tasks([])
        return _pack_tasks(outputs)

    def __del__(self) -> None:
        """Tear down the stage when the actor is destroyed."""
        try:
            self._stage.destroy()
        except Exception as exc:  # noqa: BLE001 - best-effort teardown
            logger.warning(f"[RayDataRunner] stage.destroy() raised during teardown: {exc}")


def _pack_tasks(tasks: list[PipelineTask]) -> pd.DataFrame:
    """Pack a list of tasks into the P1 single opaque-object column.

    Args:
        tasks: The tasks to carry.

    Returns:
        A DataFrame with exactly the :data:`_TASK_COLUMN` column. ``object`` dtype
        is forced so an empty frame still round-trips as the same schema.

    """
    return pd.DataFrame({_TASK_COLUMN: pd.Series(tasks, dtype=object)})


def _runtime_env_for(stage: CuratorStage) -> "ray.runtime_env.RuntimeEnv | None":
    """Return the Ray ``runtime_env`` for a stage, or ``None`` for the default env.

    Mapping (``conda_env_name`` from the stage, ``gpus`` from ``resources``):

    * CPU stage, no conda env -> ``None`` (Ray default environment).
    * CPU stage, conda env    -> :class:`PixiRuntimeEnv` (pixi executable).
    * GPU stage (any env)     -> :func:`ray_data_gpu_runtime_env`, which also sets
      ``RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=0`` so Ray masks GPUs per actor.
      This is required for GPU stages **even when there is no conda env**, so a GPU
      stage never returns ``None`` here.

    Args:
        stage: The stage whose environment is requested.

    Returns:
        A Ray ``RuntimeEnv``, or ``None`` when the stage uses the default
        environment with no special handling.

    """
    env_name = stage.conda_env_name or ""
    if stage.required_resources.gpus > 0:
        # GPU stages always need the CUDA-visibility fix, regardless of conda env.
        return ray_data_gpu_runtime_env(env_name)
    if env_name:
        return PixiRuntimeEnv(env_name)
    return None


class RayDataRunner(RunnerInterface):
    """Runner that executes curator pipelines on Ray Data.

    See the module docstring and ``docs/curator/design/ray-data-runner.md`` for the
    design and phase boundaries. This covers P1/P2 (opaque-column bridge,
    CPU and GPU stateful stages).
    """

    def run(
        self,
        input_tasks: list[T],
        stage_specs: list[CuratorStageSpec],
        model_weights_prefix: str,
        execution_mode: str = "AUTO",
    ) -> list[T] | None:
        """Execute the pipeline on Ray Data.

        Args:
            input_tasks: A list of pipeline tasks to process.
            stage_specs: A list of stage specifications with filled-in defaults.
            model_weights_prefix: Prefix for model weights in local or cloud storage.
            execution_mode: Accepted for interface parity. Ray Data is inherently
                streaming and lazy, so the mode only influences logging in P1.

        Returns:
            A list of output pipeline tasks, or None if the pipeline produces no output.

        """
        # Import here to avoid a circular import (pipeline_interface imports this module's
        # sibling runner_interface, and imports RayDataRunner lazily via make_runner).
        from cosmos_curator.core.interfaces.pipeline_interface import _download_required_models  # noqa: PLC0415

        # Runner-agnostic prep: download model weights across the cluster. Ray Data does
        # not consume the Xenna ExecutionMode, so we skip execution-mode resolution.
        _download_required_models(stage_specs, model_weights_prefix)
        if execution_mode != "AUTO":
            logger.info(f"[RayDataRunner] execution_mode={execution_mode!r} is ignored; Ray Data streams lazily.")

        if not ray.is_initialized():
            ray_cluster_utils.init_or_connect_to_cluster()

        try:
            logger.info(f"[RayDataRunner] Running pipeline with {len(input_tasks)} input tasks")
            ds = ray.data.from_pandas(_pack_tasks(list(input_tasks)))
            for spec in stage_specs:
                ds = _apply_stage(ds, spec)

            rows = ds.take_all()
            output_tasks: list[T] = [row[_TASK_COLUMN] for row in rows]
            if not output_tasks:
                logger.warning("[RayDataRunner] Pipeline execution produced no output")
                return None
            return output_tasks
        finally:
            if ray.is_initialized():
                ray_shutdown_delay = 5
                logger.info(f"[RayDataRunner] Disconnecting from Ray cluster in {ray_shutdown_delay} seconds")
                ray_cluster_utils.shutdown_cluster(flush_seconds=ray_shutdown_delay)


def _apply_stage(ds: "ray.data.Dataset", spec: CuratorStageSpec) -> "ray.data.Dataset":
    """Chain one ``CuratorStageSpec`` onto the dataset as a single ``map_batches``.

    Args:
        ds: The dataset to transform.
        spec: The stage spec to apply.

    Returns:
        The transformed dataset.

    """
    stage = spec.stage
    resources = stage.required_resources
    map_kwargs: dict[str, object] = {
        "fn_constructor_args": (stage,),
        "batch_size": stage.stage_batch_size,
        "batch_format": "pandas",
        "num_cpus": float(resources.cpus),
        "num_gpus": float(resources.gpus),
        "compute": _compute_strategy(spec),
        "runtime_env": _runtime_env_for(stage),
    }
    if resources.gpus > 0:
        # Match the existing Ray Data pipelines: let Ray's default scheduler place
        # GPU actors (avoids the SPREAD default that can strand fractional-GPU packing).
        map_kwargs["scheduling_strategy"] = "DEFAULT"
    return ds.map_batches(_CuratorStageActor, **map_kwargs)


def _compute_strategy(spec: CuratorStageSpec) -> "ray.data.ActorPoolStrategy":  # noqa: ARG001
    """Return the Ray Data compute strategy for a stage.

    P1 always uses an autoscaling actor pool because curator stages are stateful
    (``stage_setup`` may load models). ``num_workers_per_node`` translation (which
    reads ``spec``) and the stateless ``TaskPoolStrategy`` fusion optimisation are
    later phases; ``spec`` is accepted now to keep the signature stable.

    Args:
        spec: The stage spec.

    Returns:
        A Ray Data ``ActorPoolStrategy``.

    """
    return ray.data.ActorPoolStrategy(min_size=1)
