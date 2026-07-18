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

"""Example: the hello-world pipeline run on the Ray Data runner.

This reuses the *exact same* ``CuratorStage`` operators as
``hello_world_pipeline.py`` and only swaps the runner, demonstrating the
unified-operator goal of ``docs/curator/design/ray-data-runner.md``: one operator
layer, two execution backends. The only difference from the Xenna example is
``run_pipeline(..., runner=RayDataRunner())``.

As of P2 (GPU & environments) the GPU ``_GPT2Stage`` is included, so this example
now covers the full CPU + GPU stage set on Ray Data. It therefore requires a GPU
and pre-staged GPT-2 weights, exactly like ``hello_world_pipeline.py``.
"""

from loguru import logger

from cosmos_curator.core.interfaces.pipeline_interface import run_pipeline
from cosmos_curator.core.interfaces.ray_data_runner import RayDataRunner
from cosmos_curator.core.interfaces.stage_interface import CuratorStage, CuratorStageSpec, PipelineTask
from cosmos_curator.pipelines.examples.hello_world_pipeline import (
    EXAMPLE_PROMPTS,
    HelloWorldTask,
    _GPT2Stage,
    _LowerCaseStage,
    _PrintStage,
)


def main() -> None:
    """Run the hello-world stages (CPU + GPU) through the Ray Data runner."""
    tasks: list[PipelineTask] = [HelloWorldTask(prompt=x) for x in EXAMPLE_PROMPTS]
    logger.info(f"Number of input tasks: {len(tasks)}")

    # The same stages as hello_world_pipeline.py, now including the GPU GPT-2 stage:
    # P2 of the Ray Data runner adds GPU + conda-env handling. See the design doc.
    stages: list[CuratorStage | CuratorStageSpec] = [
        CuratorStageSpec(_LowerCaseStage(), num_workers_per_node=2),
        _PrintStage(),
        _GPT2Stage(),
    ]

    outputs = run_pipeline(tasks, stages, runner=RayDataRunner())

    logger.info(f"Pipeline completed with {len(outputs)} output task(s)")


if __name__ == "__main__":
    main()
