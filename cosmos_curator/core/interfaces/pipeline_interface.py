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
"""Entry function to run a pipeline."""

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import TypeVar, cast

import attrs
import ray
from loguru import logger

from cosmos_curator.core.interfaces.runner_interface import RunnerInterface, make_runner
from cosmos_curator.core.interfaces.stage_interface import CuratorStage, CuratorStageSpec, PipelineTask
from cosmos_curator.core.utils.config.operation_context import get_tmp_dir
from cosmos_curator.core.utils.environment import MODEL_WEIGHTS_PREFIX
from cosmos_curator.core.utils.infra import hardware_info, ray_cluster_utils
from cosmos_curator.core.utils.infra.profiling import _apply_profiling_config, profiling_wrapper
from cosmos_curator.core.utils.misc.stage_replay import StageSaveConfig, should_save_stage, stage_save_wrapper
from cosmos_curator.core.utils.model.model_utils import download_model_weights_on_all_nodes
from cosmos_curator.core.utils.resume.ledger_sink import LedgerConfig, ledger_sink_wrapper
from cosmos_curator.core.utils.resume.run_ledger import RunLedger, code_version, derive_run_id, digest_input_keys
from cosmos_xenna.pipelines.private.specs import (
    ExecutionMode,
)


class PipelineExecutionError(Exception):
    """Exception raised when pipeline execution fails.

    This exception is used to wrap and provide context for various types of failures
    that can occur during pipeline execution, such as:
    - Invalid execution mode
    - Stage execution failures
    - Resource allocation failures
    - Model download failures

    Attributes:
        message: A human-readable error message describing the failure.
        original_error: The original exception that caused the pipeline failure, if any.

    """

    def __init__(self, message: str, original_error: Exception | None = None) -> None:
        """Initialize PipelineExecutionError.

        Args:
            message: A human-readable error message describing the failure.
            original_error: The original exception that caused the pipeline failure, if any.

        """
        self.message = message
        self.original_error = original_error
        super().__init__(message)

    def __str__(self) -> str:
        """Return a string representation of the error.

        Returns:
            A string containing both the error message and the original error if present.

        """
        if self.original_error:
            return f"{self.message} (Original error: {self.original_error!s})"
        return self.message


def _worker_download_models(model_names: list[str], model_weights_prefix: str) -> int:
    """Worker function to prepare the pipeline by downloading models.

    Args:
        model_names: List of model names to download.
        model_weights_prefix: Prefix for model weights in local or cloud storage.

    Returns:
        int: Number of GPUs available in the Ray cluster.

    """
    ray_cluster_utils.init_or_connect_to_cluster()
    num_gpus: int = ray.cluster_resources().get("GPU", 0)  # type: ignore[no-untyped-call]
    num_nodes = len(ray_cluster_utils.get_live_nodes())
    logger.info(f"The ray cluster has {num_gpus} GPUs on {num_nodes} nodes.")

    # schedule a model-downloader task on each node
    download_model_weights_on_all_nodes(model_names, model_weights_prefix, num_nodes)
    # dump disk usage info
    hardware_info.print_disk_path_info(get_tmp_dir())

    ray_cluster_utils.shutdown_cluster()
    return num_gpus


def download_models(model_names: list[str], model_weights_prefix: str = MODEL_WEIGHTS_PREFIX) -> int:
    """Download model weights on all nodes in the Ray cluster.

    Args:
        model_names: List of model names to download.
        model_weights_prefix: Prefix for model weights in local or cloud storage.

    Returns:
        int: Number of GPUs available in the Ray cluster.

    """
    # start a separate process to keep main process clean
    with ProcessPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_worker_download_models, list(model_names), model_weights_prefix)
        return future.result()


def _collect_model_names_and_gpus(stages: list[CuratorStageSpec]) -> tuple[set[str], float]:
    """Collect the union of model IDs and the total GPUs requested across stages.

    Runner-agnostic: used by both the Xenna and Ray Data runners.

    Args:
        stages: List of pipeline stage specs.

    Returns:
        A ``(model_names, num_gpus_requested)`` tuple.

    """
    model_names: set[str] = set()
    num_gpus_requested: float = 0
    logger.debug(f"Number of pipeline stages: {len(stages)}")
    for stage in stages:
        # mypy type-narrowing
        if stage.stage.model is not None:  # type: ignore[attr-defined]
            model_names.update(stage.stage.model.model_id_names)  # type: ignore[attr-defined]
        num_gpus_requested += stage.stage.required_resources.gpus
        logger.debug(stage.display_str())
    return model_names, num_gpus_requested


def _download_required_models(
    stages: list[CuratorStageSpec],
    model_weights_prefix: str = MODEL_WEIGHTS_PREFIX,
) -> int:
    """Download the model weights required by ``stages`` on all nodes.

    Runner-agnostic step shared by every runner: it inspects the stages for the
    models they use, downloads those weights across the cluster, and reports the
    number of GPUs available. It performs no Xenna-specific execution-mode
    resolution (see :func:`_resolve_execution_mode`).

    Args:
        stages: List of pipeline stage specs.
        model_weights_prefix: Prefix for model weights in local or cloud storage.

    Returns:
        int: Number of GPUs available in the Ray cluster.

    """
    model_names, _ = _collect_model_names_and_gpus(stages)
    return download_models(list(model_names), model_weights_prefix)


def _resolve_execution_mode(
    stages: list[CuratorStageSpec],
    num_gpus_available: int,
    execution_mode: str = "AUTO",
) -> ExecutionMode:
    """Resolve the Xenna ``ExecutionMode`` from requested vs. available GPUs.

    Xenna-specific: STREAMING requires enough GPUs to co-schedule every GPU
    stage at once, otherwise BATCH runs stages sequentially. Ray Data does not
    use this (it is inherently streaming and lazy).

    Args:
        stages: List of pipeline stage specs.
        num_gpus_available: Number of GPUs available in the Ray cluster.
        execution_mode: ``"AUTO"`` selects STREAMING when enough GPUs are available, otherwise
            BATCH. ``"STREAMING"`` or ``"BATCH"`` forces the respective mode.

    Returns:
        ExecutionMode: The execution mode for the pipeline.

    """
    _, num_gpus_requested = _collect_model_names_and_gpus(stages)
    logger.info(
        f"Required GPUs to run STREAMING mode vs. available GPUs: {num_gpus_requested} vs. {num_gpus_available}"
    )

    if execution_mode == "AUTO":
        return ExecutionMode["STREAMING"] if num_gpus_requested <= num_gpus_available else ExecutionMode["BATCH"]

    mode = ExecutionMode[execution_mode]
    if mode is ExecutionMode.STREAMING and num_gpus_requested > num_gpus_available:
        logger.warning(
            f"STREAMING mode requested but stages want {num_gpus_requested} GPUs and only "
            f"{num_gpus_available} are available; pipeline may fail to schedule."
        )
    return mode


def _prepare_to_run_pipeline(
    stages: list[CuratorStageSpec],
    model_weights_prefix: str = MODEL_WEIGHTS_PREFIX,
    execution_mode: str = "AUTO",
) -> ExecutionMode:
    """Run a few steps to prepare the pipeline for execution.

    - downloading required models
    - determining execution mode

    Args:
        stages: List of pipeline stages to process.
        model_weights_prefix: Prefix for model weights in local or cloud storage.
        execution_mode: ``"AUTO"`` selects STREAMING when enough GPUs are available, otherwise
            BATCH. ``"STREAMING"`` or ``"BATCH"`` forces the respective mode.

    Returns:
        ExecutionMode: The execution mode for the pipeline.

    """
    num_gpus_available = _download_required_models(stages, model_weights_prefix)
    return _resolve_execution_mode(stages, num_gpus_available, execution_mode)


def _conditionally_wrap_stage(
    stage: CuratorStage | CuratorStageSpec, stage_save_config: StageSaveConfig | None
) -> CuratorStage | CuratorStageSpec:
    """Wrap the stage with the stage save wrapper if the stage should be saved.

    Args:
        stage: The stage to wrap.
        stage_save_config: The configuration for saving stages.

    Returns:
        The stage or stage spec with the process_data method wrapped.

    """
    if stage_save_config is None:
        return stage
    if should_save_stage(stage, stage_save_config):
        return stage_save_wrapper(stage, stage_save_config)
    return stage


def _fill_stage_spec_defaults(stage_specs: list[CuratorStageSpec]) -> None:
    """Fill in default lifetime and restart configuration for stage specs.

    Sets ``worker_max_lifetime_m`` and ``worker_restart_interval_m``
    when they are ``None``, using heuristics based on the stage's
    resource requirements:

    * GPU stages are more expensive to restart -- longer lifetime,
      longer restart interval.
    * Sub-CPU stages (< 1.0 CPUs) are likely I/O stages -- no
      automatic restart.
    * CPU stages get moderate defaults.

    Args:
        stage_specs: Stage specs to mutate in place.

    """
    for spec in stage_specs:
        if spec.worker_max_lifetime_m is None:
            if spec.stage.required_resources.gpus > 0.0:
                # GPU stage can be more expensive to restart
                spec.worker_max_lifetime_m = 120
            elif spec.stage.required_resources.cpus < 1.0:
                # likely an IO stage, do not restart
                spec.worker_max_lifetime_m = 0
            else:
                spec.worker_max_lifetime_m = 60
        if spec.worker_restart_interval_m is None:
            if spec.stage.required_resources.gpus > 0.0:
                # again GPU stage can be more expensive to restart
                spec.worker_restart_interval_m = 5
            else:
                spec.worker_restart_interval_m = 1


def _build_pipeline_stage_specs(
    stages: Sequence[CuratorStage | CuratorStageSpec],
    stage_save_config: StageSaveConfig | None,
    args: argparse.Namespace | None = None,
    ledger_config: LedgerConfig | None = None,
) -> list[CuratorStageSpec]:
    """Build a list of pipeline stage specs from the given stages.

    Normalises a mixed sequence of ``CuratorStage`` and
    ``CuratorStageSpec`` into a uniform ``list[CuratorStageSpec]``,
    applies optional wrappers (task saving, instrumentation), and
    fills in default lifetime / restart configuration.

    Args:
        stages: Heterogeneous sequence of bare stages or fully
            specified stage specs.  Bare stages are wrapped in a
            default ``CuratorStageSpec``.
        stage_save_config: When provided, stages whose names match
            the config are wrapped with ``stage_save_wrapper()`` so
            that input tasks are persisted to disk for later replay.
        args: Parsed CLI namespace.  When provided,
            ``_apply_profiling_config()`` is called to derive a
            ``ProfilingConfig`` and every stage is transparently
            wrapped with the requested instrumentation backends via
            ``profiling_wrapper()``.  Profiling artifacts are
            written to ``<output-path>/profile``.
        ledger_config: When provided, the terminal stage is wrapped to
            append run-ledger completion records (opt-in; ``None`` = off).

    Returns:
        A list of ``CuratorStageSpec`` ready for execution.

    Raises:
        PipelineExecutionError: If any element of *stages* is neither
            a ``CuratorStage`` nor a ``CuratorStageSpec``.

    """
    # Unify the stage spec and stage
    stage_specs: list[CuratorStageSpec] = []
    for stage in stages:
        _stage = _conditionally_wrap_stage(stage, stage_save_config)
        if isinstance(_stage, CuratorStage):
            stage_specs.append(CuratorStageSpec(_stage))
        elif isinstance(_stage, CuratorStageSpec):
            stage_specs.append(_stage)
        else:
            err_msg = f"Invalid stage type: {type(_stage)}. Expected CuratorStage or CuratorStageSpec."  # type: ignore[unreachable]
            raise PipelineExecutionError(err_msg, original_error=None)

    # Apply instrumentation wrapper to every stage (transparent, automatic).
    profiling_config = _apply_profiling_config(args) if args is not None else None
    if profiling_config is not None:
        for spec in stage_specs:
            spec.stage = profiling_wrapper(spec.stage, profiling_config)  # type: ignore[arg-type]

    # Record task completion in the run ledger by wrapping the terminal stage (opt-in; no-op when
    # ledger_config is None). See docs/curator/design/resumable-run-ledger.md.
    if ledger_config is not None and stage_specs:
        terminal_spec = cast("CuratorStageSpec", ledger_sink_wrapper(stage_specs[-1], ledger_config))
        stage_specs[-1] = terminal_spec

    _fill_stage_spec_defaults(stage_specs)
    return stage_specs


T = TypeVar("T", bound=PipelineTask)

# CLI/args keys that do NOT affect task outputs, so they must be excluded from the run_id --
# otherwise a resumed run (which flips `resume`, may change `runner`, verbosity, profiling, etc.)
# would derive a different run_id and fail to match the original run's ledger.
_RUN_ID_EXCLUDED_ARGS = frozenset(
    {
        "resume",
        "runner",
        "execution_mode",
        "verbose",
        "limit",
        "perf_profile",
        "profile_tracing",
        "profile_tracing_sampling",
        "profile_tracing_otlp_endpoint",
        "profile_cpu",
        "profile_memory",
        "profile_gpu",
        "profile_cpu_exclude",
        "profile_memory_exclude",
        "profile_gpu_exclude",
        "stage_replay",
        "stage_compare",
    },
)


def _raw_stage_names(stages: Sequence[CuratorStage | CuratorStageSpec]) -> list[str]:
    """Return ordered stage class names from a mixed stage/spec sequence (pipeline shape)."""
    names: list[str] = []
    for stage in stages:
        inner = stage.stage if isinstance(stage, CuratorStageSpec) else stage
        names.append(type(inner).__name__)
    return names


def _params_for_run_id(args: argparse.Namespace | None) -> dict[str, object]:
    """Return the output-affecting CLI params (excludes :data:`_RUN_ID_EXCLUDED_ARGS`)."""
    if args is None:
        return {}
    return {k: v for k, v in vars(args).items() if k not in _RUN_ID_EXCLUDED_ARGS}


def _input_resume_digest(input_tasks: Sequence[PipelineTask]) -> str:
    """Return a digest of the input set's resume keys (opted-in tasks only)."""
    keys = [key for task in input_tasks if (key := task.resume_key()) is not None]
    return digest_input_keys(keys)


def _finalize_ledger_config(
    ledger_config: LedgerConfig,
    stages: Sequence[CuratorStage | CuratorStageSpec],
    input_tasks: Sequence[PipelineTask],
    args: argparse.Namespace | None,
) -> LedgerConfig:
    """Fill in a derived ``run_id`` when the caller left it blank; otherwise return as-is."""
    if ledger_config.run_id:
        return ledger_config
    run_id = derive_run_id(
        stages=_raw_stage_names(stages),
        params=_params_for_run_id(args),
        code_version=code_version(),
        input_digest=_input_resume_digest(input_tasks),
    )
    return attrs.evolve(ledger_config, run_id=run_id)


def _filter_completed_tasks[T: PipelineTask](input_tasks: list[T], ledger_config: LedgerConfig) -> list[T]:
    """Drop already-completed tasks (by ``resume_key``) using the run's ledger.

    Tasks whose ``resume_key`` is ``None`` (opted out) are always kept -- they re-run.
    """
    ledger = RunLedger.open(ledger_config.output_path, ledger_config.run_id, profile_name=ledger_config.profile_name)
    done = ledger.completed_task_ids()
    if not done:
        logger.info(f"Resume run {ledger_config.run_id}: ledger has no completed tasks; running full input set")
        return input_tasks
    kept = [task for task in input_tasks if (key := task.resume_key()) is None or key not in done]
    logger.info(
        f"Resume run {ledger_config.run_id}: skipping {len(input_tasks) - len(kept)} completed task(s), "
        f"{len(kept)} remain",
    )
    return kept


def run_pipeline[T: PipelineTask](  # noqa: PLR0913
    input_tasks: list[T],
    stages: Sequence[CuratorStage | CuratorStageSpec],
    model_weights_prefix: str = MODEL_WEIGHTS_PREFIX,
    runner: RunnerInterface | None = None,
    stage_save_config: StageSaveConfig | None = None,
    args: argparse.Namespace | None = None,
    ledger_config: LedgerConfig | None = None,
    *,
    resume: bool = False,
) -> list[T]:
    """Run the pipeline with the given pipeline spec.

    Args:
        input_tasks: A list of pipeline tasks to process.
        stages: A list of stages.
        model_weights_prefix: Prefix for model weights in local or cloud storage.
        runner: Runner implementation for executing the pipeline. Defaults to XennaRunner.
        stage_save_config: Configuration for saving stages for replay.
        args: Parsed CLI namespace.  When provided,
            ``_apply_profiling_config(args)`` is called internally
            and every stage is automatically wrapped with the
            enabled backends (e.g. pyinstrument, memray,
            torch.profiler).  Profiling artifacts are written to
            ``<output-path>/profile``.
        ledger_config: When provided, the pipeline's terminal stage is
            transparently wrapped to append task-completion records to a
            run ledger (see ``docs/curator/design/resumable-run-ledger.md``).
            ``None`` (default) leaves behavior unchanged. The ``run_id`` is
            derived automatically when left blank.
        resume: When ``True`` (or ``args.resume`` is set) and a
            ``ledger_config`` is provided, already-completed tasks (by
            ``resume_key``) are filtered out of ``input_tasks`` before the
            run, so the pipeline continues where a killed run left off.

    Returns:
        A list of pipeline payloads.

    Raises:
        PipelineExecutionError: If pipeline execution fails.

    """
    if runner is None:
        runner_name = getattr(args, "runner", "xenna") if args is not None else "xenna"
        runner = make_runner(runner_name)

    # Resolve the run ledger: derive a run_id if the caller left it blank, and (when resuming)
    # filter already-completed tasks out of the input before handing them to the runner. Resume
    # requires a ledger to consult; without one we log and run the full set.
    should_resume = resume or bool(getattr(args, "resume", False))
    if ledger_config is not None:
        ledger_config = _finalize_ledger_config(ledger_config, stages, input_tasks, args)
        if should_resume:
            input_tasks = _filter_completed_tasks(input_tasks, ledger_config)
            if not input_tasks:
                # Everything was already completed on a prior run. Short-circuit rather than hand an
                # empty input set to the engine (a streaming runner may block on empty input).
                logger.info(f"Resume run {ledger_config.run_id}: all input tasks already completed; nothing to run.")
                return []
    elif should_resume:
        logger.warning("Resume requested but no ledger_config was provided; running the full input set.")

    # Build a list of StageSpecs and fill in default config values.
    stage_specs = _build_pipeline_stage_specs(stages, stage_save_config, args, ledger_config)
    execution_mode = getattr(args, "execution_mode", "AUTO") if args is not None else "AUTO"

    # Run the pipeline!
    try:
        output_tasks = runner.run(input_tasks, stage_specs, model_weights_prefix, execution_mode)
    except Exception as e:
        err_msg = f"Pipeline execution failed: {e!s}"
        logger.error("Pipeline execution failed: ")
        raise PipelineExecutionError(err_msg, original_error=e) from e
    else:
        if output_tasks is None:
            logger.warning("Pipeline execution returned None")
            return []
        return output_tasks
