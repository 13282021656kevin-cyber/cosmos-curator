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
"""P2 end-to-end GPU test for the Ray Data runner.

This is the acceptance test for **P2 (GPU & environments)** of
``docs/curator/design/ray-data-runner.md``: it runs the hello-world ``_GPT2Stage``
(a GPU stage that loads a real model in ``stage_setup`` and runs in the ``default``
Pixi env) end to end through :class:`RayDataRunner`, proving that the GPU
lifecycle -- ``conda_env_name`` -> pixi ``runtime_env`` with CUDA masking,
``resources.gpus`` -> ``num_gpus``, and ``stage_setup`` model load inside the actor
-- is wired correctly.

It lives under ``tests/cosmos_curator/pipelines`` (not ``core/interfaces``) so the
``gputest`` task (``pytest -m env tests/cosmos_curator/pipelines
tests/cosmos_curator/models``) collects it. It is ``env``-marked for the
``default`` env and requires pre-staged GPT-2 weights, mirroring
``tests/cosmos_curator/models/test_gpt2.py``.
"""

import pytest

from cosmos_curator.core.interfaces.pipeline_interface import run_pipeline
from cosmos_curator.core.interfaces.ray_data_runner import RayDataRunner
from cosmos_curator.core.interfaces.stage_interface import CuratorStage, CuratorStageSpec, PipelineTask
from cosmos_curator.core.utils.model import model_utils
from cosmos_curator.models.gpt2 import GPT2
from cosmos_curator.pipelines.examples.hello_world_pipeline import (
    EXAMPLE_PROMPTS,
    HelloWorldTask,
    _GPT2Stage,
    _LowerCaseStage,
)


@pytest.mark.env("default")
def test_gpt2_stage_runs_end_to_end_on_ray_data_runner() -> None:
    """The GPU ``_GPT2Stage`` runs through ``RayDataRunner`` and produces output.

    Exercises the P2 GPU path: a CPU stage (``_LowerCaseStage``) chained into a GPU
    stage (``_GPT2Stage``) that loads GPT-2 in ``stage_setup`` and generates text.
    """
    # Weights must be pre-staged for env-marked GPU tests (same contract as test_gpt2.py).
    weights_dir = model_utils.get_local_dir_for_weights_name(GPT2().model_id_names[0])
    assert weights_dir.exists(), f"Expected pre-downloaded GPT-2 weights at {weights_dir}"

    tasks: list[PipelineTask] = [HelloWorldTask(prompt=prompt) for prompt in EXAMPLE_PROMPTS]

    # Same operators as hello_world_pipeline.py, executed on Ray Data instead of Xenna:
    # a CPU stage feeding a GPU stage, proving GPU + env handling end to end.
    stages: list[CuratorStage | CuratorStageSpec] = [
        _LowerCaseStage(),
        _GPT2Stage(),
    ]

    outputs = run_pipeline(tasks, stages, runner=RayDataRunner())

    assert outputs is not None
    assert len(outputs) == len(tasks)
    # The GPU stage lowercases (upstream) then fills in `output`; both must have happened.
    for task in outputs:
        assert task.prompt == task.prompt.lower()
        assert task.output
