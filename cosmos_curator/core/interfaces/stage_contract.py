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
"""Machine-readable self-description ("contract") for pipeline stages.

Existing frameworks describe stages for humans (docstrings, argparse help,
tribal knowledge). An autonomous agent that wants to *compose*, *tune*, or
*diagnose* a pipeline needs that same knowledge as a structured, queryable
object. This module provides:

- A set of frozen ``attrs`` data classes describing a stage's inputs/outputs,
  tunable parameters (with semantic "raise/lower" effects), quality signals,
  error taxonomy and cost model.
- ``SelfDescribingMixin`` — a mixin that adds a ``describe()`` method returning
  a :class:`StageContract`. It is intentionally non-invasive: a host class that
  declares nothing still gets a valid (sparse) contract, and classes opt in to
  richer descriptions by setting the ``_contract_*`` class attributes.

The mixin deliberately does NOT import from ``stage_interface`` (which imports
this module), so it reads host attributes such as ``resources`` and
``conda_env_name`` via duck typing rather than a hard type dependency.
"""

from typing import Any, ClassVar, Literal

import attrs

ParamType = Literal["float", "int", "bool", "str", "enum"]
QualityKind = Literal["gauge", "ratio", "count"]


@attrs.frozen
class ParamSpec:
    """A single tunable parameter, described for programmatic reasoning.

    ``effect_up`` / ``effect_down`` capture the semantic consequence of raising
    or lowering the value — the key signal an agent uses to close a
    "measure -> adjust -> re-run" tuning loop.
    """

    name: str
    type: ParamType
    default: Any = None
    min: float | None = None
    max: float | None = None
    choices: list[str] | None = None
    unit: str | None = None
    effect_up: str | None = None
    effect_down: str | None = None
    tags: list[str] = attrs.field(factory=list)


@attrs.frozen
class IOSpec:
    """What task type flows through the stage and which fields it touches.

    ``reads`` / ``writes`` are task-field names (dotted / indexed paths such as
    ``videos[].clips[].encoded_data`` are allowed and describe nested access). A planner
    can validate that a stage's ``reads`` are covered by the ``writes`` of upstream
    stages, which is otherwise impossible because ``process_data`` erases the concrete
    task type down to ``PipelineTask``.

    **Authoritative for the Ray Data runner (P4).** The Ray Data runner treats ``reads``
    as an authoritative declaration for *top-level* projection pushdown: it materializes
    only the top-level fields named in ``reads`` into the task objects handed to
    ``process_data`` and carries the rest through the Arrow block untouched (nested paths
    normalize to their top-level field). A stage declaring **no** ``IOSpec`` — or one with
    empty ``reads`` — conservatively gets **all** fields materialized (correct, just no
    pushdown), so existing stages keep working unchanged. Because pushdown relies on this,
    a stage that reads a field it did not declare would observe a placeholder; the runner
    ships a record-only honesty guard (``CC_RAYDATA_VALIDATE_IOSPEC``) that logs such
    top-level violations. Declare ``reads`` truthfully and completely to opt into pushdown.
    """

    task_type: str
    reads: list[str] = attrs.field(factory=list)
    writes: list[str] = attrs.field(factory=list)
    schema_ref: str | None = None


@attrs.frozen
class QualitySignal:
    """A measurable output signal a stage emits, usable as tuning feedback."""

    name: str
    kind: QualityKind
    description: str
    higher_is_better: bool | None = None


@attrs.frozen
class ErrorCase:
    """A known failure mode with machine-actionable recovery guidance."""

    error_class: str
    retriable: bool
    suggested_action: str


@attrs.frozen
class CostModel:
    """A coarse cost/throughput estimate for planning under resource budgets."""

    unit: str
    gpu_seconds_per_unit: float | None = None
    throughput_per_worker: float | None = None


@attrs.frozen
class ComponentContract:
    """Fields shared by every self-describing component (stages and models).

    Concrete components return a subclass (:class:`StageContract`,
    :class:`ModelContract`) that adds their kind-specific fields.
    """

    kind: str
    name: str
    version: str
    summary: str
    conda_env_name: str | None
    params: list[ParamSpec] = attrs.field(factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict form suitable for JSON serialisation / APIs."""
        return attrs.asdict(self)


@attrs.frozen
class StageContract(ComponentContract):
    """Structured, agent-readable description of a pipeline stage."""

    io: IOSpec = attrs.field(factory=lambda: IOSpec(task_type="PipelineTask"))
    cpus: float = 0.0
    gpus: float = 0.0
    quality_signals: list[QualitySignal] = attrs.field(factory=list)
    errors: list[ErrorCase] = attrs.field(factory=list)
    cost: CostModel | None = None


@attrs.frozen
class ModelContract(ComponentContract):
    """Structured, agent-readable description of a model wrapper."""

    model_id_names: list[str] = attrs.field(factory=list)


def _first_docstring_line(obj: type) -> str:
    """Return the first non-empty line of a class docstring, or ``""``."""
    doc = obj.__doc__
    if not doc:
        return ""
    for line in doc.strip().splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


class SelfDescribingMixin:
    """Mixin adding a machine-readable ``describe()`` to a host class.

    Reused by both :class:`~cosmos_curator.core.interfaces.stage_interface.CuratorStage`
    and :class:`~cosmos_curator.core.interfaces.model_interface.ModelInterface`. Hosts opt
    into richer descriptions by declaring ``VERSION`` / ``_contract_params`` (and, for
    stages, the ``_contract_*`` attributes on ``CuratorStage``). Everything is optional: a
    host that declares nothing still produces a valid, if sparse, contract.

    Place this mixin *before* the primary base class in the MRO so its ``describe`` is not
    shadowed, e.g.::

        class MyStage(SelfDescribingMixin, CuratorStage): ...

    The mixin holds no instance state (only class-level declarations), so it is safe under
    multiple inheritance regardless of ``__init__`` ordering. Subclasses that need a
    kind-specific contract override ``describe()`` and build on :meth:`_contract_common`.
    """

    VERSION: ClassVar[str] = "0.0.0"
    _contract_params: ClassVar[list[ParamSpec]] = []

    def _contract_common(self) -> dict[str, Any]:
        """Return the fields shared by every :class:`ComponentContract`.

        Reads ``conda_env_name`` from the host via duck typing so the contract stays in
        sync with the component's actual runtime requirement instead of duplicating it.
        """
        return {
            "name": type(self).__name__,
            "version": type(self).VERSION,
            "summary": _first_docstring_line(type(self)),
            "conda_env_name": getattr(self, "conda_env_name", None),
            "params": list(self._contract_params),
        }

    def describe(self) -> ComponentContract:
        """Return this component's machine-readable contract.

        The default builds a bare :class:`ComponentContract`; ``CuratorStage`` and
        ``ModelInterface`` override this to return their richer subclass.
        """
        return ComponentContract(kind="component", **self._contract_common())
