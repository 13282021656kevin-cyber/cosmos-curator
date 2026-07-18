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
"""Task-level run ledger for cold resume (phase **P1**, read-only).

See ``docs/curator/design/resumable-run-ledger.md``. The ledger is an append-only, strongly-typed
record of task *completion* keyed by a stable ``run_id`` and per-task ``resume_key``. Workers write
their own JSONL shard files under ``<output-path>/_ledger/<run_id>/`` (no lock); readers merge every
shard. P1 only writes and queries records ("what ran"); the ``--resume`` input filter that consumes
:meth:`RunLedger.completed_task_ids` lands in P3.

The write/read helpers use the existing storage client so the ledger works on S3 / Azure / local
paths transparently (``get_storage_client`` returns ``None`` for local paths, which selects plain
filesystem I/O).
"""

import hashlib
import importlib.metadata
import json
import os
import pathlib
import socket
from collections.abc import Iterable, Mapping
from typing import Any, Literal

import attrs
from loguru import logger

from cosmos_curator.core.utils.storage import storage_utils

# Sub-directory (under the pipeline output path) that holds all ledgers.
LEDGER_DIRNAME = "_ledger"
# Distribution name used to resolve the code version for run_id derivation.
_PACKAGE_NAME = "cosmos-curator"
# Environment override for the code version (e.g. a git sha injected by CI/deploy).
_CODE_VERSION_ENV = "COSMOS_CURATOR_VERSION"
# Per-worker shard files look like ``records_<host>_<pid>_<NNNN>.jsonl``.
_SHARD_PREFIX = "records_"
_SHARD_SUFFIX = ".jsonl"

TaskStatus = Literal["done", "failed"]


@attrs.frozen
class TaskRecord:
    """One terminal outcome for a task, keyed by its :meth:`PipelineTask.resume_key`.

    Every field is fixed and typed (deliberately not a catch-all optional-field event). Records
    are append-only; a task may legitimately appear more than once across shards (e.g. a retry
    after a failure), so readers resolve status by task id rather than assuming one row per task.
    """

    task_id: str
    run_id: str
    status: TaskStatus
    stage: str
    ts: float
    output_uri: str | None = None
    input_fingerprint: str | None = None
    error: str | None = None

    def to_json(self) -> str:
        """Serialize to a single compact JSON line (no embedded newlines)."""
        return json.dumps(attrs.asdict(self), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskRecord":
        """Build from a parsed dict, ignoring unknown keys for forward compatibility."""
        known = {f.name for f in attrs.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def digest_input_keys(keys: Iterable[str]) -> str:
    """Return a stable short digest of an input set (order-independent).

    Used as the ``input_digest`` component of :func:`derive_run_id`. Sorting makes the digest
    independent of task ordering.
    """
    hasher = hashlib.sha256()
    for key in sorted(keys):
        hasher.update(key.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()[:16]


def code_version() -> str:
    """Return a best-effort code version for :func:`derive_run_id`.

    Resolution order: the ``COSMOS_CURATOR_VERSION`` env override (e.g. a git sha from CI/deploy),
    then the installed package version, then ``"unknown"``. See Risk 7 in the design doc: `run_id`
    correctness rests on this plus params + input digest, so injecting a real version/sha in
    production is recommended.
    """
    override = os.environ.get(_CODE_VERSION_ENV)
    if override:
        return override
    try:
        return importlib.metadata.version(_PACKAGE_NAME)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def derive_run_id(
    *,
    stages: list[str],
    params: Mapping[str, Any],
    code_version: str,
    input_digest: str,
) -> str:
    """Derive a stable ``run_id`` from the run's output-affecting factors.

    If the pipeline shape (``stages``), resolved ``params``, ``code_version``, or input set
    (``input_digest``) changes, the ``run_id`` changes and a resume starts fresh rather than
    silently reusing stale work. ``params`` is coerced to JSON with ``default=str`` so
    non-serializable values still contribute deterministically.

    Args:
        stages: Ordered stage class names (pipeline shape).
        params: Resolved run parameters.
        code_version: Package version or git sha identifying the code.
        input_digest: Digest of the input set (see :func:`digest_input_keys`).

    Returns:
        A 16-hex-char run id.

    """
    payload = json.dumps(
        {"stages": stages, "params": params, "code": code_version, "inputs": input_digest},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _ledger_dir(output_path: str, run_id: str) -> str:
    """Return the ledger directory for a run: ``<output-path>/_ledger/<run_id>``."""
    return f"{output_path.rstrip('/')}/{LEDGER_DIRNAME}/{run_id}"


def _write_shard(base_dir: str, filename: str, text: str, profile_name: str) -> None:
    """Write one shard file under ``base_dir`` (local or remote, resolved by ``StorageWriter``)."""
    storage_utils.StorageWriter(base_dir, profile_name=profile_name).write_str_to(filename, text)


def _list_shard_files(base_dir: str, profile_name: str) -> list[str]:
    """Return the relative names of ledger shard files under ``base_dir`` (empty if none)."""
    client = storage_utils.get_storage_client(base_dir, profile_name=profile_name)
    if client is None and not pathlib.Path(base_dir).exists():
        return []
    try:
        relative = storage_utils.get_files_relative(base_dir, client, 0)
    except (FileNotFoundError, OSError):
        return []
    return [r for r in relative if r.startswith(_SHARD_PREFIX) and r.endswith(_SHARD_SUFFIX)]


class RunLedger:
    """Append-only, per-worker-sharded ledger of task completion for one ``run_id``.

    Writers call :meth:`append` (buffered) and :meth:`flush` (writes a new shard file); each worker
    owns a distinct shard name so there is no cross-worker lock. Readers call :meth:`read_all` (or
    the higher-level :meth:`completed_task_ids` / :meth:`failed_tasks` / :meth:`summary`), which
    merge every shard. Reading and writing are decoupled: a fresh instance opened for reading sees
    all shards flushed by any worker.
    """

    def __init__(self, output_path: str, run_id: str, *, profile_name: str = "default") -> None:
        """Open a ledger for ``run_id`` under ``output_path`` (no I/O until flush/read)."""
        self._dir = _ledger_dir(output_path, run_id)
        self._run_id = run_id
        self._profile_name = profile_name
        self._buffer: list[TaskRecord] = []
        self._flush_index = 0
        # Distinct per-worker stem so concurrent workers never collide on a shard name.
        self._shard_stem = f"{_SHARD_PREFIX}{socket.gethostname()}_{os.getpid()}"

    @classmethod
    def open(cls, output_path: str, run_id: str, *, profile_name: str = "default") -> "RunLedger":
        """Open a ledger (alias for the constructor, mirroring the design doc's API)."""
        return cls(output_path, run_id, profile_name=profile_name)

    @property
    def run_id(self) -> str:
        """The run id this ledger is scoped to."""
        return self._run_id

    # -- writing ---------------------------------------------------------------
    def append(self, record: TaskRecord) -> None:
        """Buffer one record; call :meth:`flush` to persist a shard."""
        self._buffer.append(record)

    def flush(self) -> None:
        """Write the buffered records as a new shard file, then clear the buffer."""
        if not self._buffer:
            return
        text = "".join(record.to_json() + "\n" for record in self._buffer)
        filename = f"{self._shard_stem}_{self._flush_index:04d}{_SHARD_SUFFIX}"
        _write_shard(self._dir, filename, text, self._profile_name)
        logger.debug(f"[RunLedger] flushed {len(self._buffer)} record(s) to {self._dir}/{filename}")
        self._flush_index += 1
        self._buffer.clear()

    # -- reading ---------------------------------------------------------------
    def read_all(self) -> list[TaskRecord]:
        """Read and merge every shard file for this run (skips malformed lines)."""
        client = storage_utils.get_storage_client(self._dir, profile_name=self._profile_name)
        records: list[TaskRecord] = []
        for relative in _list_shard_files(self._dir, self._profile_name):
            full_path = storage_utils.get_full_path(self._dir, relative)
            try:
                text = storage_utils.read_text(full_path, client)
            except (FileNotFoundError, OSError) as exc:
                logger.warning(f"[RunLedger] could not read shard {relative}: {exc}")
                continue
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    records.append(TaskRecord.from_dict(json.loads(stripped)))
                except (json.JSONDecodeError, TypeError) as exc:
                    logger.warning(f"[RunLedger] skipping malformed ledger line in {relative}: {exc}")
        return records

    def _latest_status_by_task(self) -> dict[str, TaskRecord]:
        """Return the last-seen record per ``task_id`` (later shards/rows win)."""
        latest: dict[str, TaskRecord] = {}
        for record in self.read_all():
            existing = latest.get(record.task_id)
            if existing is None or record.ts >= existing.ts:
                latest[record.task_id] = record
        return latest

    def completed_task_ids(self) -> set[str]:
        """Return the set of task ids whose latest record is ``done`` (the resume skip-set)."""
        return {task_id for task_id, record in self._latest_status_by_task().items() if record.status == "done"}

    def failed_tasks(self) -> list[TaskRecord]:
        """Return the latest record for every task whose latest status is ``failed``."""
        return [record for record in self._latest_status_by_task().values() if record.status == "failed"]

    def summary(self) -> dict[str, Any]:
        """Return a compact roll-up for agents/operators: counts and the run id."""
        latest = self._latest_status_by_task()
        done = sum(1 for r in latest.values() if r.status == "done")
        failed = sum(1 for r in latest.values() if r.status == "failed")
        return {"run_id": self._run_id, "tasks": len(latest), "done": done, "failed": failed}
