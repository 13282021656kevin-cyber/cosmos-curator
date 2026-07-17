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
"""Tests for the stage self-description contract and mixin."""

from typing import ClassVar

from cosmos_curator.core.interfaces.model_interface import ModelInterface
from cosmos_curator.core.interfaces.stage_contract import (
    ErrorCase,
    IOSpec,
    ModelContract,
    ParamSpec,
    QualitySignal,
    SelfDescribingMixin,
    StageContract,
)
from cosmos_curator.core.interfaces.stage_interface import CuratorStage, CuratorStageResource, PipelineTask


class _BareStage(CuratorStage):
    """A bare stage that declares no contract metadata."""


class _RichStage(CuratorStage):
    """A rich stage exercising every contract field."""

    VERSION: ClassVar[str] = "2.1.0"

    _contract_io: ClassVar[IOSpec] = IOSpec(task_type="MyTask", reads=["a"], writes=["b"])
    _contract_params: ClassVar[list[ParamSpec]] = [
        ParamSpec(
            name="threshold",
            type="float",
            default=0.5,
            min=0.0,
            max=1.0,
            effect_up="stricter",
            effect_down="looser",
            tags=["quality"],
        ),
    ]
    _contract_quality_signals: ClassVar[list[QualitySignal]] = [
        QualitySignal(name="hits", kind="count", description="matches")
    ]
    _contract_errors: ClassVar[list[ErrorCase]] = [
        ErrorCase(error_class="Boom", retriable=True, suggested_action="retry")
    ]

    @property
    def resources(self) -> CuratorStageResource:
        return CuratorStageResource(cpus=3.0, gpus=0.5)

    @property
    def conda_env_name(self) -> str:
        return "default"

    def process_data(self, task: list[PipelineTask]) -> list[PipelineTask] | None:
        return task


def test_curator_stage_is_self_describing() -> None:
    """Every CuratorStage gains describe() via the mixin, before the base in MRO."""
    assert issubclass(CuratorStage, SelfDescribingMixin)
    mro = CuratorStage.__mro__
    # Mixin must precede any class that could shadow describe().
    assert mro.index(SelfDescribingMixin) < len(mro) - 1


def test_bare_stage_returns_valid_sparse_contract() -> None:
    """A stage with no metadata still produces a valid, sparse contract."""
    contract = _BareStage().describe()

    assert isinstance(contract, StageContract)
    assert contract.name == "_BareStage"
    assert contract.version == "0.0.0"
    assert contract.summary == "A bare stage that declares no contract metadata."
    # Defaults from CuratorStage.resources: cpus=1.0, gpus=0.0.
    assert contract.cpus == 1.0
    assert contract.gpus == 0.0
    assert contract.conda_env_name is None
    assert contract.io.task_type == "PipelineTask"
    assert contract.params == []
    assert contract.quality_signals == []
    assert contract.errors == []
    assert contract.cost is None


def test_rich_stage_reports_all_metadata() -> None:
    """Declared _contract_* attributes flow through to the contract."""
    contract = _RichStage().describe()

    assert contract.version == "2.1.0"
    assert contract.cpus == 3.0
    assert contract.gpus == 0.5
    assert contract.conda_env_name == "default"

    assert contract.io == IOSpec(task_type="MyTask", reads=["a"], writes=["b"])
    assert len(contract.params) == 1
    param = contract.params[0]
    assert param.name == "threshold"
    assert param.effect_up == "stricter"
    assert "quality" in param.tags

    assert contract.quality_signals[0].name == "hits"
    assert contract.errors[0].retriable is True


def test_contract_is_json_serialisable() -> None:
    """to_dict() yields a plain, JSON-friendly nested dict."""
    contract = _RichStage().describe()
    data = contract.to_dict()

    assert data["name"] == "_RichStage"
    assert data["io"]["task_type"] == "MyTask"
    assert data["params"][0]["name"] == "threshold"
    assert data["errors"][0]["error_class"] == "Boom"


def test_planner_can_validate_stage_composition() -> None:
    """The IO contract enables upstream/downstream field-coverage checks."""
    producer = _RichStage().describe()  # writes ["b"]
    consumer_reads = {"b"}
    upstream_writes = set(producer.io.writes)

    assert consumer_reads <= upstream_writes


class _DummyModel(ModelInterface):
    """A minimal concrete model for exercising the shared describe() mixin."""

    VERSION: ClassVar[str] = "3.0.0"

    _contract_params: ClassVar[list[ParamSpec]] = [
        ParamSpec(name="max_output_len", type="int", default=64, min=1),
    ]

    @property
    def conda_env_name(self) -> str:
        return "default"

    @property
    def model_id_names(self) -> list[str]:
        return ["openai-community/gpt2"]

    def setup(self) -> None:
        return


def test_model_interface_is_self_describing() -> None:
    """ModelInterface reuses the mixin, before ABC in the MRO."""
    assert issubclass(ModelInterface, SelfDescribingMixin)


def test_model_describe_returns_model_contract() -> None:
    """A model's describe() reports its env, params and model ids."""
    contract = _DummyModel().describe()

    assert isinstance(contract, ModelContract)
    assert contract.kind == "model"
    assert contract.name == "_DummyModel"
    assert contract.version == "3.0.0"
    assert contract.conda_env_name == "default"
    assert contract.model_id_names == ["openai-community/gpt2"]
    assert contract.params[0].name == "max_output_len"

    data = contract.to_dict()
    assert data["kind"] == "model"
    assert data["model_id_names"] == ["openai-community/gpt2"]
