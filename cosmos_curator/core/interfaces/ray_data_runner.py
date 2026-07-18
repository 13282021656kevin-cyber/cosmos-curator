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

This covers phases **P1-P4** of the runner described in
``docs/curator/design/ray-data-runner.md``. As of **P4** the default bridge is the
*field-to-column* representation in
:mod:`cosmos_curator.core.utils.ray_data_adapter`: each top-level ``attrs`` field of a
task becomes its own Ray Data column (plus a hidden type column), and a stage's declared
``IOSpec.reads`` / ``writes`` drive **projection pushdown** on 1:1 stages. The opaque
single-column form (:data:`_TASK_COLUMN`) survives only as a fallback for non-``attrs`` or
heterogeneous payloads. Supported:

* CPU **and GPU** stateful stages (``stage_setup`` / ``process_data`` / ``destroy``).
* ``stage_batch_size`` -> ``map_batches(batch_size=...)``.
* Resources -> ``num_cpus`` / ``num_gpus``.
* ``conda_env_name`` -> pixi ``runtime_env``; GPU stages get
  :func:`ray_data_gpu_runtime_env` (Ray per-actor CUDA masking).
* ``process_data`` returning ``None`` drops that batch's data.
* Per-node ``stage_setup_on_node`` runs exactly once per node via a named
  detached coordinator actor (:class:`_NodeSetupCoordinator`).
* ``num_workers_per_node`` -> a fixed-size ``ActorPoolStrategy`` (cluster-wide,
  approximate -- logged explicitly, never silently capped).
* Truly stateless stages run through a ``TaskPoolStrategy`` function path so Ray
  Data can fuse them; stateful stages keep the actor-pool path.
* **P4:** field-to-column packing; ``IOSpec``-driven top-level projection pushdown with an
  identity-gated pass-through carry on clean 1:1 stages; a record-only ``IOSpec`` honesty
  guard (``CC_RAYDATA_VALIDATE_IOSPEC``). Pushdown pays off for *flat* tasks; nested-path
  pushdown (e.g. ``videos[].clips[]...``) is normalized to the top-level field and left as
  future work (see the design doc's residual limits).
"""

from typing import Any, TypeVar, cast

import pandas as pd
import ray
from loguru import logger
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from cosmos_curator.core.interfaces.runner_interface import RunnerInterface
from cosmos_curator.core.interfaces.stage_interface import CuratorStage, CuratorStageSpec, PipelineTask
from cosmos_curator.core.utils import ray_data_adapter as adapter
from cosmos_curator.core.utils.infra import ray_cluster_utils
from cosmos_curator.core.utils.pixi_runtime_envs import PixiRuntimeEnv, ray_data_gpu_runtime_env

T = TypeVar("T", bound=PipelineTask)

# Opaque object column carrying whole ``PipelineTask`` objects (P1 fallback). Kept as an
# alias to the adapter constant so the fallback path and its tests remain stable.
_TASK_COLUMN = adapter.TASK_COLUMN
# Back-compat alias: the opaque packer used by the fallback path and its tests.
_pack_tasks = adapter.pack_opaque

# Ray namespace for the per-node setup coordinator actors, so their names do not
# collide with any application-created named actors.
_NODE_SETUP_NAMESPACE = "cosmos_curator.ray_data.node_setup"


@ray.remote(num_cpus=0)
class _NodeSetupCoordinator:
    """Detached actor that runs a stage's per-node setup exactly once.

    Ray Data has no per-node setup hook, so ``stage_setup_on_node`` (used e.g. to
    copy model weights from shared storage to local SSD) has to be coordinated
    ourselves. One coordinator is created per ``(node, stage)`` via a named,
    node-pinned ``get_if_exists=True`` actor: the first worker on a node creates
    it, every later worker looks up the same instance. Because actor method calls
    are serialised, the first :meth:`run_once` runs the callback and flips a flag;
    concurrent and later calls observe it as already done and return immediately.

    The callback runs in this actor's process (the default environment), which is
    appropriate for the file-copy style work ``stage_setup_on_node`` is meant for.
    ``stage_setup_on_node`` is still expected to be idempotent.
    """

    def __init__(self) -> None:
        """Initialise the coordinator with the setup not yet run."""
        self._done = False

    def run_once(self, stage: CuratorStage) -> None:
        """Run ``stage.stage_setup_on_node`` if it has not run on this node yet.

        Args:
            stage: The stage whose per-node setup to run. Serialised into this
                actor by Ray; only its ``stage_setup_on_node`` is invoked.

        """
        if self._done:
            return
        stage.stage_setup_on_node()
        self._done = True


def _run_node_setup_once(stage: CuratorStage) -> None:
    """Ensure ``stage.stage_setup_on_node`` has run once on the caller's node.

    Looks up (or creates) the :class:`_NodeSetupCoordinator` named for the current
    node and stage, pinned to this node, and blocks until its :meth:`run_once`
    completes. Safe to call from every worker: only the first triggers the setup.

    Args:
        stage: The stage being set up in the calling worker.

    """
    node_id = ray.get_runtime_context().get_node_id()
    stage_name = type(stage).__name__
    coordinator = _NodeSetupCoordinator.options(  # type: ignore[attr-defined]  # ray adds .options at decoration
        name=f"cc-node-setup-{node_id}-{stage_name}",
        namespace=_NODE_SETUP_NAMESPACE,
        get_if_exists=True,
        lifetime="detached",
        # Pin the coordinator to this node so its per-node setup runs here; the
        # detached actors are reclaimed when the runner shuts the cluster down.
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False),
    ).remote()
    ray.get(coordinator.run_once.remote(stage))


class _CuratorStageActor:
    """Adapt a ``CuratorStage`` to a Ray Data ``map_batches`` callable class.

    The stage lifecycle is mapped onto the actor lifecycle:

    * ``__init__``  -> per-node ``stage_setup_on_node`` (once/node) + ``stage_setup``
    * ``__call__``  -> unpack tasks -> ``process_data`` -> pack tasks
    * ``__del__``   -> ``destroy``

    The batch is a :class:`pandas.DataFrame`. On the P4 columnar path it has one column
    per top-level task field plus the hidden type column; on the fallback path it is the
    single opaque :data:`_TASK_COLUMN`. All packing/unpacking is delegated to
    :mod:`cosmos_curator.core.utils.ray_data_adapter` via :func:`_run_stage`.
    """

    def __init__(self, stage: CuratorStage) -> None:
        """Instantiate the stage in the worker and run its setup hooks.

        Args:
            stage: The curator stage to execute. It is (de)serialised into the
                Ray actor by Ray Data.

        """
        self._stage = stage
        # Ray Data has no per-node setup hook. Run `stage_setup_on_node` exactly
        # once per node via a named, node-pinned coordinator actor, then this
        # worker's own `stage_setup` (which may load models into this process).
        _run_node_setup_once(self._stage)
        self._stage.stage_setup()

    def __call__(self, batch: pd.DataFrame) -> pd.DataFrame:
        """Process one batch of tasks through the stage (see :func:`_run_stage`)."""
        return _run_stage(self._stage, batch)

    def __del__(self) -> None:
        """Tear down the stage when the actor is destroyed."""
        try:
            self._stage.destroy()
        except Exception as exc:  # noqa: BLE001 - best-effort teardown
            logger.warning(f"[RayDataRunner] stage.destroy() raised during teardown: {exc}")


def _stage_reads_writes(stage: CuratorStage) -> tuple[set[str], set[str]]:
    """Return a stage's declared top-level ``(reads, writes)`` columns from its ``IOSpec``.

    A stage that declares no ``IOSpec`` (or one with empty ``reads``) yields an empty
    ``reads`` set, which the caller treats as "materialize all fields, no pushdown". The
    contract lookup is best-effort: any failure (e.g. a wrapper without ``describe``)
    degrades to the safe no-pushdown path.
    """
    try:
        io = stage.describe().io
    except Exception:  # noqa: BLE001 - contract is optional; degrade to no pushdown
        return set(), set()
    return adapter.top_level_fields(io.reads), adapter.top_level_fields(io.writes)


def _run_stage(stage: CuratorStage, batch: pd.DataFrame) -> pd.DataFrame:
    """Run one batch through a stage, bridging the columnar (or opaque) representation.

    Flow: unpack the batch into task objects (materializing only the declared ``reads``
    columns when the stage opts into pushdown), run ``process_data``, then re-pack. A
    ``None``/empty result drops the batch while keeping the block schema-compatible.

    Args:
        stage: The stage to apply.
        batch: The input batch (columnar with the hidden type column, or opaque).

    Returns:
        The output batch, schema-compatible with the stage's other output blocks.

    """
    opaque = adapter.TYPE_COLUMN not in batch.columns
    reads_cols, writes_cols = _stage_reads_writes(stage)
    # Pushdown only applies on the columnar path with a declared, non-empty `reads`.
    pushdown = bool(reads_cols) and not opaque
    validate = pushdown and adapter.validate_reads_enabled()

    # In validation mode we materialize everything (so the stage runs correctly) and wrap
    # the undeclared fields to record accesses; otherwise pushdown materializes only reads.
    materialize = reads_cols if (pushdown and not validate) else None
    tasks = adapter.unpack_frame(batch, materialize=materialize)

    sink: set[str] = set()
    unread: set[str] = set()
    if validate:
        present = {c for c in batch.columns if c not in (adapter.TASK_COLUMN, adapter.TYPE_COLUMN)}
        unread = present - reads_cols
        for task in tasks:
            adapter.wrap_unread_fields(task, unread, sink)

    outputs = stage.process_data(tasks)

    if validate:
        if sink:
            logger.warning(
                f"[RayDataRunner] {type(stage).__name__}.process_data touched undeclared field(s) "
                f"{sorted(sink)} not in IOSpec.reads={sorted(reads_cols)} (top-level granularity)."
            )
        # Restore real values on any input-derived objects before packing.
        for task in tasks:
            adapter.unwrap_tracked(task, unread)

    # `None`/empty means "discard this batch's data" (not "terminate the stream").
    if not outputs:
        return adapter.empty_like(batch)

    outputs = list(outputs)
    if opaque:
        # Fallback path in, fallback path out: keep the whole opaque block form.
        return adapter.pack_opaque(outputs)
    if not pushdown:
        return adapter.pack_tasks(outputs)
    return _repack_pushdown(batch, tasks, outputs, reads_cols, writes_cols)


def _repack_pushdown(
    batch: pd.DataFrame,
    tasks: list[PipelineTask],
    outputs: list[PipelineTask],
    reads_cols: set[str],
    writes_cols: set[str],
) -> pd.DataFrame:
    """Re-pack a pushdown stage's output, carrying unread columns through the block.

    * **Clean 1:1** (same length and positional identity, ``out[i] is tasks[i]``): reuse
      the input block and overwrite only the ``writes`` columns from the output objects.
      Unread columns ride through untouched and were never materialized into Python.
    * **Otherwise** (fan-out / filter / reorder / mixed): restore the unread fields onto
      any input-derived output objects (they held placeholders under pushdown), then do a
      full field-to-column pack. Fresh objects already carry all their fields.

    Args:
        batch: The input block.
        tasks: The unpacked input tasks (identity anchors for the carry).
        outputs: The stage's returned tasks.
        reads_cols: Declared top-level read columns.
        writes_cols: Declared top-level write columns.

    Returns:
        The output block.

    """
    if len(outputs) == len(tasks) and all(o is t for o, t in zip(outputs, tasks, strict=True)):
        result = batch.copy()
        for col in writes_cols:
            if col in result.columns:
                result[col] = pd.Series([getattr(o, col) for o in outputs], dtype=object, index=result.index)
        return result

    if tasks:
        unread = [name for name in adapter.field_names(type(tasks[0])) if name not in reads_cols]
        records = batch.to_dict("records")
        id_to_idx = {id(t): i for i, t in enumerate(tasks)}
        for out in outputs:
            idx = id_to_idx.get(id(out))
            if idx is not None:
                for name in unread:
                    object.__setattr__(out, name, records[idx][name])
    return adapter.pack_tasks(outputs)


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
            # Ray Data actor pools are cluster-wide, so `num_workers_per_node` is
            # translated against the live node count (see `_compute_strategy`).
            num_nodes = max(1, len(ray_cluster_utils.get_live_nodes(dump_info=False)))
            # from_pandas returns a MaterializedDataset; _apply_stage returns a lazy Dataset.
            ds: ray.data.Dataset = ray.data.from_pandas(adapter.pack_tasks(list(input_tasks)))
            for spec in stage_specs:
                ds = _apply_stage(ds, spec, num_nodes)

            rows = ds.take_all()
            # Full reconstruction (materialize every field) into the user's task objects.
            output_tasks: list[T] = adapter.unpack_rows(rows)  # type: ignore[assignment]
            if not output_tasks:
                logger.warning("[RayDataRunner] Pipeline execution produced no output")
                return None
            return output_tasks
        finally:
            if ray.is_initialized():
                ray_shutdown_delay = 5
                logger.info(f"[RayDataRunner] Disconnecting from Ray cluster in {ray_shutdown_delay} seconds")
                ray_cluster_utils.shutdown_cluster(flush_seconds=ray_shutdown_delay)


def _is_stateless(stage: CuratorStage) -> bool:
    """Return whether a stage carries no per-worker state and can be fused.

    A stage is treated as stateless only when it declares no GPU, has no model,
    and overrides *none* of the lifecycle hooks (``stage_setup``,
    ``stage_setup_on_node``, ``destroy``). Such a stage's ``process_data`` can run
    as a plain Ray Data task (``TaskPoolStrategy``), which lets Ray Data fuse it
    with neighbouring operators. Any override implies state that needs an actor.

    Args:
        stage: The stage to classify.

    Returns:
        ``True`` if the stage can run through the stateless task path.

    """
    cls = type(stage)
    return (
        stage.required_resources.gpus == 0
        and stage.model is None
        and cls.stage_setup is CuratorStage.stage_setup
        and cls.stage_setup_on_node is CuratorStage.stage_setup_on_node
        and cls.destroy is CuratorStage.destroy
    )


def _stateless_process(batch: pd.DataFrame, stage: CuratorStage) -> pd.DataFrame:
    """Run a stateless stage's ``process_data`` on one batch (task path).

    Mirrors :meth:`_CuratorStageActor.__call__` but without any setup/teardown,
    so it can be used as a plain Ray Data function UDF under ``TaskPoolStrategy``.

    Args:
        batch: The input batch (columnar with the hidden type column, or opaque).
        stage: The stateless stage to apply.

    Returns:
        The output batch (schema-compatible; empty when the stage drops the batch by
        returning ``None`` or an empty list).

    """
    return _run_stage(stage, batch)


def _apply_stage(ds: "ray.data.Dataset", spec: CuratorStageSpec, num_nodes: int = 1) -> "ray.data.Dataset":
    """Chain one ``CuratorStageSpec`` onto the dataset as a single ``map_batches``.

    Stateful stages run as a callable-class actor pool (so ``stage_setup`` runs
    once per worker); truly stateless stages run as a plain function under
    ``TaskPoolStrategy`` so Ray Data can fuse them with adjacent operators.

    Args:
        ds: The dataset to transform.
        spec: The stage spec to apply.
        num_nodes: Live node count, used to translate ``num_workers_per_node``.

    Returns:
        The transformed dataset.

    """
    stage = cast("CuratorStage", spec.stage)
    resources = stage.required_resources
    compute = _compute_strategy(spec, num_nodes)
    map_kwargs: dict[str, Any] = {
        "batch_size": stage.stage_batch_size,
        "batch_format": "pandas",
        "num_cpus": float(resources.cpus),
        "num_gpus": float(resources.gpus),
        "compute": compute,
        "runtime_env": _runtime_env_for(stage),
    }
    if resources.gpus > 0:
        # Match the existing Ray Data pipelines: let Ray's default scheduler place
        # GPU actors (avoids the SPREAD default that can strand fractional-GPU packing).
        map_kwargs["scheduling_strategy"] = "DEFAULT"

    if isinstance(compute, ray.data.ActorPoolStrategy):
        # Callable-class path: the actor runs the full stage lifecycle.
        return ds.map_batches(_CuratorStageActor, fn_constructor_args=(stage,), **map_kwargs)
    # Function path for stateless stages: no actor, fusible by Ray Data. The extra `stage`
    # arg is bound via fn_args, which Ray Data's UDF type hint does not model.
    return ds.map_batches(_stateless_process, fn_args=(stage,), **map_kwargs)  # type: ignore[arg-type]


def _compute_strategy(
    spec: CuratorStageSpec, num_nodes: int = 1
) -> "ray.data.ActorPoolStrategy | ray.data.TaskPoolStrategy":
    """Return the Ray Data compute strategy for a stage.

    * **Stateless** stage (see :func:`_is_stateless`) -> ``TaskPoolStrategy`` so
      Ray Data can fuse it with neighbouring operators.
    * **Fixed** ``num_workers_per_node`` -> a fixed-size ``ActorPoolStrategy`` of
      ``round(num_workers_per_node * num_nodes)`` actors. Ray Data actor pools are
      **cluster-wide**, not per-node, so this is an approximation and is logged
      explicitly rather than silently capped.
    * **Fixed** ``num_workers`` -> a fixed-size ``ActorPoolStrategy`` of that size.
    * **Otherwise** -> an autoscaling ``ActorPoolStrategy(min_size=1)`` (curator
      stages are stateful; ``stage_setup`` may load models).

    Args:
        spec: The stage spec.
        num_nodes: Live node count used to translate ``num_workers_per_node``.

    Returns:
        A Ray Data ``TaskPoolStrategy`` or ``ActorPoolStrategy``.

    """
    stage = cast("CuratorStage", spec.stage)
    if _is_stateless(stage):
        return ray.data.TaskPoolStrategy()

    if spec.num_workers_per_node is not None:
        size = max(1, round(spec.num_workers_per_node * num_nodes))
        logger.info(
            f"[RayDataRunner] {type(stage).__name__}: num_workers_per_node="
            f"{spec.num_workers_per_node} x {num_nodes} node(s) -> cluster-wide ActorPoolStrategy(size={size}). "
            f"Ray Data actor pools are not per-node; this is an approximation."
        )
        return ray.data.ActorPoolStrategy(size=size)

    if spec.num_workers is not None:
        return ray.data.ActorPoolStrategy(size=int(spec.num_workers))

    return ray.data.ActorPoolStrategy(min_size=1)
