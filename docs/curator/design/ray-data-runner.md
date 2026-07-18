# Ray Data Runner Design — Unified Operators Across Runners

> **Status:** Proposal (design only; not yet implemented)
> **Author:** _to be filled by MR author_
> **Date:** 2026-07
>
> **✅ Decision resolved — `IOSpec` promoted to an authoritative contract (P4 implemented).**
> The performance thesis of this design (projection pushdown, [Performance model](#performance-model--residual-limits))
> treats a stage's declared `IOSpec.reads` / `writes` as *authoritative* rather than merely
> descriptive. Stages opt into pushdown by declaring `reads` honestly; a record-only
> validation mechanism (`CC_RAYDATA_VALIDATE_IOSPEC`) keeps them honest. Stages declaring no
> `IOSpec` get all columns (safe, no pushdown), so P1–P3 stages are unaffected. See
> [Risk 5](#risks--open-questions) and the [P4 entry](#phased-implementation).
> **Relationship to [`ray-data.md`](ray-data.md):** This document proposes a *different*
> direction. `ray-data.md` argues for **separate implementations** (Xenna pipelines and Ray
> Data pipelines written independently, no bridge code). This document proposes the opposite:
> a **single operator layer** (`CuratorStage` / `PipelineTask`) executed on *either* engine
> through a thin **runner adapter**, so a stage is written once and runs on both. Crucially, the
> adapter keeps the operator layer engine-neutral *without* surrendering Ray Data's performance,
> by letting the **executor own the physical representation** (task fields → Arrow columns,
> `IOSpec`-driven projection pushdown). The two directions are mutually exclusive as a long-term
> stance; see
> [Relationship to the existing Ray Data design](#relationship-to-the-existing-ray-data-design)
> for the trade-off. This proposal does **not** modify or remove the existing
> `cosmos_curator/pipelines/ray_data/` package.

## Summary

The curation framework is **already runner-pluggable**: `run_pipeline()` accepts a
`runner: RunnerInterface` and dispatches to it
([`pipeline_interface.py`](../../../cosmos_curator/core/interfaces/pipeline_interface.py)),
and `RunnerInterface` is an ABC
([`runner_interface.py`](../../../cosmos_curator/core/interfaces/runner_interface.py)). Today
the only implementation is `XennaRunner`, hard-wired as the default.

This proposal adds a second implementation, `RayDataRunner`, that executes the **same**
`CuratorStage` operators and `PipelineTask` payloads on Ray Data. The interface and operator
layers do not change: any existing stage runs on both engines unchanged. All engine-specific
translation is confined to the new runner.

**Design principle — the operator layer declares a logical contract; the executor owns the
physical representation.** A stage says "I process objects" (`process_data(list[Task])`); it
does *not* dictate how those objects are stored or moved between stages. That decision belongs
entirely to the runner. This is what makes decoupling *performance-preserving* rather than
performance-limiting: because the executor owns the physical layout, it is free to store task
fields as native Arrow columns, keep large payloads zero-copy, and skip materializing fields a
stage never reads — all without the operator knowing or caring.

The bridge therefore maps **task fields to Arrow columns** (not the whole task to one opaque
blob). The stage's declared `IOSpec.reads` / `writes`
([`stage_contract.py`](../../../cosmos_curator/core/interfaces/stage_contract.py)) tell the
runner which columns to materialize into the object view handed to `process_data`; unread
columns stay in the Arrow block and cross stage boundaries untouched. An opaque single-column
form still exists, but only as the simplest **P1 starting point**, not the target design.

## Why

- **Write once, run on either engine.** Stage authors keep the existing object-oriented API
  (`process_data`, `stage_setup`, `resources`, `conda_env_name`) and gain Ray Data as a
  backend without rewriting operators into Ray Data's `map` / `flat_map` / `map_batches` dict
  idioms.
- **Migration path, not a fork.** Pipelines can be moved to Ray Data incrementally by flipping
  a runner flag, and compared against Xenna output for equivalence, without maintaining two
  copies of the operator logic.
- **Decoupling without a performance tax.** Because the executor — not the operator — owns the
  physical representation, the field-to-column bridge retains Ray Data's core efficiency
  properties (native Arrow columns, zero-copy large payloads, `IOSpec`-driven projection
  pushdown). Decoupling and performance are not in tension; see
  [Performance model & residual limits](#performance-model--residual-limits).
- **Single injection point.** Runner selection is one line today
  (`pipeline_interface.py:311-312`); a factory plus a CLI field turns it into a user-facing
  choice with no impact on existing Xenna pipelines.

## Non-Goals

- Not rewriting or deprecating the existing hand-written `cosmos_curator/pipelines/ray_data/`
  package. It continues to exist; convergence is a separate future decision.
- Not achieving byte-for-byte parity of scheduling behavior (autoscaling windows, work
  stealing, backpressure) between engines — only **operator-level equivalence** of outputs.
- Not providing **in-operator columnar vectorization**. Because `process_data` is
  object-oriented and row-at-a-time in Python, a stage cannot vectorize across a whole Arrow
  column the way a native `with_column` expression can. The runner keeps the *data* columnar
  (for zero-copy transport and projection pushdown); it does not make the *operator body*
  vectorized. This is an inherent property of an engine-neutral object contract — see
  [Performance model & residual limits](#performance-model--residual-limits).

---

## Architecture

### Design invariant: the operator layer does not change

```
      ┌───────────────────────────────────────────────┐
      │  Operator layer  (UNCHANGED)                    │
      │  CuratorStage.process_data(list[PipelineTask])  │
      │  stage_setup / resources / conda_env_name / ... │
      └───────────────┬─────────────────┬───────────────┘
                      │                 │
          ┌───────────▼──────┐   ┌──────▼────────────────┐
          │  XennaRunner     │   │  RayDataRunner (NEW)  │
          │  (unchanged)     │   │  CuratorStage →       │
          │  xenna pipeline  │   │  map_batches adapter  │
          └──────────────────┘   └───────────────────────┘
                      RunnerInterface.run(...)
```

The seam is `RunnerInterface`. `run_pipeline()` builds `list[CuratorStageSpec]` exactly as
today and hands them to whichever runner is selected.

### The impedance mismatch

| Concern | Xenna (current) | Ray Data (target) |
|---|---|---|
| Data unit | `list[PipelineTask]` (objects) | columnar block (Arrow / pandas rows) |
| Operator call | framework invokes `process_data` | `map_batches` UDF |
| Stateful worker | actor, `setup()` once | `ActorPoolStrategy` + `__init__` |
| Per-node init | `setup_on_node()` | **no native hook** (see below) |
| Resources | `Resources(cpus, gpus)` | `num_cpus` / `num_gpus` |
| Conda env | `env_info` → `RuntimeEnv` | `runtime_env=PixiRuntimeEnv` |
| Batch size | `stage_batch_size` | `map_batches(batch_size=)` |
| Workers/node | `num_workers_per_node` | `ActorPoolStrategy(size)` (**cluster-wide, not per-node**) |

### Bridge: task fields as Arrow columns (executor-owned representation)

The core design decision: **the operator declares a logical contract, the executor owns the
physical representation.** `process_data(list[Task])` is the logical contract — it says nothing
about storage. The runner is therefore free to choose how tasks physically live in the dataset,
and it chooses **one Arrow column per task field**, not one opaque column per task.

A `PipelineTask` is an `@attrs.define` class, so its fields are introspectable via
`attrs.fields(TaskType)`. The runner uses this to map between two representations:

```
Logical (what the operator sees)          Physical (what Ray Data stores)
┌────────────────────────────┐            ┌───────────────────────────────────┐
│ HelloWorldTask(             │  pack ───▶ │ Arrow block:                      │
│   prompt="...",             │            │   prompt:  string                 │
│   output=None )             │ ◀─── unpack│   output:  string (nullable)      │
└────────────────────────────┘            │   video_bytes: large_binary  ...  │
                                          └───────────────────────────────────┘
```

Why this preserves performance (the whole point of executor-owned representation):

- **Native Arrow columns.** `video_bytes` is a real `large_binary` column, not a field buried
  in a pickled object. It transports zero-copy between stages and can be checkpointed to
  Lance/Parquet with no conversion.
- **Projection pushdown via `IOSpec`.** A stage declares `IOSpec.reads` / `writes`
  ([`stage_contract.py`](../../../cosmos_curator/core/interfaces/stage_contract.py)). The
  adapter materializes **only the `reads` columns** into the task objects handed to
  `process_data`; columns the stage never touches (e.g. a caption stage ignoring
  `video_bytes`) are **not deserialized into Python** and simply ride along in the Arrow block.
  This directly answers the open question in [`ray-data.md`](ray-data.md) about the absence of
  column-dependency hints — the `reads` declaration *is* that hint, supplied at the operator
  boundary instead of by the Ray Data planner.
- **Heavy fields can stay as handles.** A field too large or awkward to columnarize can be held
  as an ObjectRef/handle; unless it appears in `reads`, its value is never fetched or
  deserialized.

The operator is completely unaware of any of this: `process_data(list[Task])` receives ordinary
task objects. It cannot tell whether the field was a native column, a handle, or (in P1) an
opaque blob — which is exactly the "unaffected by the implementation" property the operator
layer is meant to have.

**P1 fallback — opaque single column.** The simplest possible bridge carries the whole task in
one object-typed column `__cc_task__` (pandas `object` dtype round-trips any picklable payload).
This is trivially correct and is the P1 starting point, but it forfeits every benefit above
(all fields cross every boundary; no pushdown). It is a stepping stone, **not** the target
representation. The field-to-column mapping is the design; the blob is scaffolding.

```python
# P1 (scaffolding): whole-task blob
ds = ray.data.from_items([{"__cc_task__": t} for t in input_tasks])
# Target: one column per attrs field, materialized per-stage by IOSpec.reads
ds = _seed_dataset(input_tasks)   # explodes attrs fields into Arrow columns
```

### Projection pushdown: where it applies and where it degrades

Pushdown is clean for **1:1 stages** (`process_data` returns one task per input, position- or
identity-aligned): the runner can zip the unread columns from the input block straight onto the
output rows, because output row *i* corresponds to input row *i*.

Pushdown **degrades for fan-out / fan-in stages** (`flat_map`-shaped, N≠M output). When a stage
emits brand-new task objects (e.g. one video → N clips), the runner cannot know which input
row's unread columns each output row should inherit, so such a stage must materialize the
columns it declares and the lineage of unread columns is broken at that boundary. This is a
**structural limit of an object-oriented contract**, not an implementation gap — it is stated
plainly here and in [Performance model & residual limits](#performance-model--residual-limits)
rather than papered over.

**`IOSpec` becomes load-bearing.** For pushdown to be *correct*, a stage's declared `reads`
must be truthful and complete: if a stage secretly reads a field it did not declare, that field
may not be materialized and the stage will observe a missing value. Today `IOSpec` is
descriptive documentation; this design promotes it to an **authoritative declaration** the
runner relies on. A stage that declares no `IOSpec` conservatively gets **all** columns
materialized (correct, just no pushdown), so existing stages keep working unchanged; pushdown
is an opt-in optimization unlocked by declaring `reads`. The trade-off — needing a mechanism to
keep `reads` honest — is called out in [Risks](#risks--open-questions).

### Component 1 — `RayDataRunner`

New file `cosmos_curator/core/interfaces/ray_data_runner.py`, implementing
`RunnerInterface.run(input_tasks, stage_specs, model_weights_prefix, execution_mode)`:

1. Download model weights (shared helper, see [Refactor](#refactor-_prepare_to_run_pipeline)).
2. `ray.init()` if not initialized (mirrors `XennaRunner` via `ray_cluster_utils`).
3. Seed the dataset: `_seed_dataset(input_tasks)` explodes each task's `attrs` fields into
   Arrow columns (P1 fallback: a single `__cc_task__` object column).
4. For each `CuratorStageSpec`, chain one `map_batches` via `_apply_stage`.
5. Execute and collect: `rows = ds.take_all()`, then reassemble task objects from their columns.
6. Return the reassembled `list[T]` (or `None`/`[]` when empty).
7. `finally`: conditionally shut down Ray, matching `XennaRunner`'s teardown.

> **Note on `take_all()`.** Reassembling every output row in the driver is required by the
> `RunnerInterface.run() -> list[T]` contract and is fine for the object-count workloads Xenna
> already returns this way. For very large outputs a future sink-based return (write-through
> instead of collect) is noted in [Performance model & residual limits](#performance-model--residual-limits).

### Component 2 — stage adapter `_apply_stage`

One `CuratorStageSpec` → one `map_batches`:

```python
ds = ds.map_batches(
    _CuratorStageActor,
    fn_constructor_args=(spec.stage,),
    batch_size=spec.stage.stage_batch_size,
    batch_format="pandas",
    num_cpus=spec.stage.resources.cpus,
    num_gpus=spec.stage.resources.gpus,
    compute=_compute_strategy(spec, num_nodes),
    runtime_env=_runtime_env_for(spec.stage),
)
```

`_CuratorStageActor` maps the stage lifecycle onto a Ray Data actor:

| Ray Data actor hook | Curator stage lifecycle |
|---|---|
| `__init__(stage)` | `_NodeOnce.run(stage.stage_setup_on_node)` then `stage.stage_setup()` |
| `__call__(batch)` | materialize `reads` columns → tasks → `process_data` → write back `writes` columns |
| `__del__` | `stage.destroy()` |

`__call__` semantics (field-to-column bridge):

1. **Materialize only the declared inputs.** Build task objects from the batch, populating the
   fields in `stage.describe().io.reads` (or all fields if no `IOSpec` is declared). Columns not
   in `reads` are retained on the block but not deserialized into Python.
2. `out = stage.process_data(tasks)`
3. **`out is None` → drop the entire batch** (emit an empty block). Confirmed semantic: `None`
   means "discard this batch's data", not "terminate the stream".
4. Otherwise write the `writes` columns back onto the block. For a **1:1** stage, unread
   pass-through columns are zipped back by position; for a **fan-out** stage (`len(out) !=
   len(tasks)`), the runner emits fresh rows from the declared `writes` and pass-through lineage
   ends at this boundary (see [projection pushdown degradation](#projection-pushdown-where-it-applies-and-where-it-degrades)).
   Fan-out (1:N) and filtering (N:M) are supported.

> **P1 fallback.** Until field-to-column packing lands, `__call__` reads `list(batch["__cc_task__"])`
> and emits `{"__cc_task__": out}`. Same control flow, no pushdown.

### Component 3 — three mapping helpers

**`_runtime_env_for(stage)`**
- `conda_env_name is None` → `None` (default environment).
- GPU stage (`resources.gpus > 0`) → `ray_data_gpu_runtime_env(name)`, which sets
  `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=0` so Ray masks GPUs per actor
  ([`pixi_runtime_envs.py`](../../../cosmos_curator/core/utils/pixi_runtime_envs.py)).
- CPU-only → `PixiRuntimeEnv(name)`.

**`_compute_strategy(spec, num_nodes)`**
- Default `ActorPoolStrategy` (Curator stages are stateful — `stage_setup` may load models).
  - `num_workers_per_node` set → `size = num_workers_per_node * num_nodes`.
  - unset → autoscaling `ActorPoolStrategy(min_size=1, max_size=...)`.
- Optional optimization: a **stateless** stage (`gpus == 0`, `model is None`, and
  `type(stage).stage_setup is CuratorStage.stage_setup`) may use `TaskPoolStrategy` to enable
  operator fusion.
- Ray Data actor pools are **cluster-wide**, not per-node. The `num_workers_per_node`
  translation is therefore approximate and must be `log()`-ged explicitly — never silently
  capped.

**`_NodeOnce` — the missing per-node hook**
Ray Data has no per-node setup callback. `stage_setup_on_node()` (used e.g. to copy weights
from shared storage to local SSD) is run exactly once per node via a **named detached actor**
keyed by `f"cc-node-setup-{node_id}-{stage_name}"` with `get_if_exists=True`: the first
creator runs the callback, later workers on the same node observe it as already done. The
callback is expected to be idempotent. _Fallback for an early phase:_ run it per-worker with a
warning until the coordinator is in place.

### Refactor `_prepare_to_run_pipeline`

Today [`_prepare_to_run_pipeline`](../../../cosmos_curator/core/interfaces/pipeline_interface.py)
couples two concerns: (1) downloading model weights and (2) resolving Xenna's
`STREAMING`/`BATCH` `ExecutionMode` enum. Split into:

- `_download_required_models(stages, prefix) -> num_gpus_available` — runner-agnostic; used by
  both runners.
- `_resolve_xenna_execution_mode(...) -> ExecutionMode` — Xenna-specific.

`XennaRunner` behavior is unchanged (it calls both). `RayDataRunner` calls only the first. The
`execution_mode` string (`AUTO`/`STREAMING`/`BATCH`) has no direct Ray Data analogue — Ray Data
is inherently streaming and lazy — so v1 only logs it and does not branch on it.

### Runner selection (default preserved)

- Add a factory `make_runner(name: str) -> RunnerInterface` (`"xenna"` | `"ray_data"`).
- Add a `runner` CLI field next to `execution_mode` in
  [`common_pipeline_settings.py`](../../../cosmos_curator/pipelines/common_pipeline_settings.py),
  default `"xenna"`.
- In `run_pipeline`, when `runner is None`, construct via
  `make_runner(getattr(args, "runner", "xenna"))`.
- **The default stays Xenna; every existing pipeline is unaffected.**

---

## File change list

| File | Change |
|---|---|
| `core/interfaces/ray_data_runner.py` | **New** — `RayDataRunner`, `_CuratorStageActor`, `_apply_stage`, `_runtime_env_for`, `_compute_strategy`, `_NodeOnce` |
| `core/utils/ray_data_adapter.py` | **New** — field↔column pack/unpack driven by `attrs.fields` + `IOSpec.reads`/`writes`; P1 opaque-column fallback |
| `core/interfaces/runner_interface.py` | Add `make_runner` factory; `RunnerInterface` unchanged |
| `core/interfaces/pipeline_interface.py` | Split `_prepare_to_run_pipeline`; select runner from `args.runner` |
| `pipelines/common_pipeline_settings.py` | Add `runner` CLI field (default `"xenna"`) |
| `pipelines/examples/hello_ray_data_runner_pipeline.py` | **New example** — reuse hello_world stages, run via `RayDataRunner`, proving one operator set on two runners |
| `tests/cosmos_curator/core/interfaces/test_ray_data_runner.py` | **New** — unit + equivalence tests |
| `docs/curator/README.md` | Index this document under **Design** |

---

## Phased implementation

- **P1 — Skeleton (opaque-column scaffolding).** `RayDataRunner` + `_apply_stage` + the P1
  whole-task `__cc_task__` codec, CPU stateful stages only. Run hello_world's `_LowerCaseStage`
  / `_PrintStage`; assert output equals `XennaRunner`. Establishes control flow and equivalence
  before optimizing representation.
- **P2 — GPU & environments.** `_runtime_env_for`, GPU `ActorPoolStrategy`, `stage_setup` +
  model. Run `_GPT2Stage` under an `env`-marked GPU test.
- **P3 — Lifecycle & scaling.** `_NodeOnce`, `destroy`, `num_workers_per_node` translation,
  `TaskPoolStrategy` fusion optimization, fan-out validation.
- **P4 — Field-to-column representation. ✅ Implemented.** The opaque codec is replaced by
  the field-to-column codec in
  [`ray_data_adapter.py`](../../../cosmos_curator/core/utils/ray_data_adapter.py): each
  top-level `attrs` field becomes its own column (native for scalars, `object`-dtype for
  containers / nested / `LazyData`), a hidden `__cc_type__` column carries the class for
  reconstruction (via `cls.__new__` + `object.__setattr__`, bypassing validators), and it
  is the runner's **default** representation (opaque form is the fallback for non-`attrs` /
  heterogeneous blocks). `IOSpec.reads`/`writes` drive **top-level** projection pushdown on
  1:1 stages, with an **identity-gated** pass-through carry (`out[i] is tasks[i]`) that
  falls back to a per-object restore for reorder/fan-out/filter so pass-through columns are
  never mis-attached. Cross-block schema is kept stable (dropped batches emit the input
  schema). `IOSpec` is promoted to authoritative (Risk 5). **Honest scope:** the pushdown
  win lands on *flat* tasks; for video tasks the heavy payload is nested under a single
  `videos` field, so top-level columnarization approximates the opaque form and nested-path
  pushdown (`videos[].clips[]...`) is deferred.
- **P5 — Wiring. ✅ Implemented.** `make_runner("xenna"|"ray_data")` factory in
  [`runner_interface.py`](../../../cosmos_curator/core/interfaces/runner_interface.py);
  `run_pipeline` selects the runner from `args.runner` (falling back to a directly-passed
  `runner=` instance); a `runner` CLI field (default `"xenna"`) on
  [`CommonPipelineSettings`](../../../cosmos_curator/pipelines/common_pipeline_settings.py)
  exposes `--runner {xenna,ray_data}`; the
  [`pipeline-design.md`](../guides/pipeline-design.md) guide documents runner selection.

---

## Risks & open questions

1. **`process_data` returning `None` — RESOLVED.** Semantics confirmed: `None` discards that
   batch's data (empty output), it does **not** terminate the stream.
2. **Ordering.** Ray Data actor pools do not guarantee global ordering (only approximate
   in-block order). Curation is typically order-insensitive; documented as a behavioral
   difference from Xenna.
3. **Per-node hook fidelity.** `_NodeOnce` is a patch over a capability Ray Data lacks;
   idempotency of `stage_setup_on_node` must be verified. Early phases may run it per-worker
   with a warning.
4. **`num_run_attempts_python` retries.** Xenna's Python-level per-stage retry has no 1:1 Ray
   Data equivalent (Ray Data offers task-level `max_retries`). Recorded as a known gap.
5. **`IOSpec` correctness becomes load-bearing. — ✅ ACCEPTED & IMPLEMENTED (P4).**
   Projection pushdown is only safe if a stage's declared `reads`/`writes` are truthful and
   complete. As shipped in P4: a stage declaring **no** `IOSpec` (or empty `reads`)
   conservatively gets **all** columns materialized (safe, no pushdown), so existing stages
   are unaffected. Declaring `reads` opts a stage into pushdown and promotes `IOSpec` from
   documentation to an authoritative contract (`stage_contract.py`). A **record-only**
   validation mode (`CC_RAYDATA_VALIDATE_IOSPEC`) materializes everything and logs a warning
   naming any **top-level** field a stage touched but did not declare (it never raises, and —
   given nested paths normalize to their top-level field — validates top-level honesty only).
6. **Relationship to `pipelines/ray_data/`.** Whether the existing hand-written Ray Data
   pipelines eventually migrate onto `RayDataRunner` is deferred; this proposal only adds the
   unified path.

## Performance model & residual limits

The executor-owns-representation principle means decoupling costs **no** structural performance
relative to idiomatic Ray Data for the properties that dominate curation workloads. Being
honest about both what is preserved and what is not:

**Preserved (equal to idiomatic Ray Data):**

| Property | How |
|---|---|
| Zero-copy large payloads | Fields are native Arrow columns (`large_binary` for bytes), not pickled object members. |
| Projection pushdown | `IOSpec.reads` materializes only needed columns into Python; the rest ride the block. |
| Arrow checkpointing | Any stage boundary can be written to Lance/Parquet with no conversion. |
| Actor lifecycle / GPU scheduling | Same `ActorPoolStrategy` + `runtime_env` Ray Data uses natively. |

**Residual limits (inherent to an engine-neutral object contract, not fixable by tuning):**

1. **No in-operator vectorization.** `process_data(list[Task])` is row-at-a-time Python, so a
   stage body cannot SIMD-vectorize across an Arrow column the way a native `with_column`
   expression can. *Impact is small for curation:* the heavy operators (GPU inference, ffmpeg
   transcode) are already row-wise Python; the loss lands only on lightweight string/filter
   ops. A pipeline that needs true columnar vectorization for such an op should write it as a
   native Ray Data stage instead — this runner does not forbid mixing.
2. **Fan-out breaks pass-through lineage.** Pushdown is clean for 1:1 stages but degrades at
   `flat_map`-shaped boundaries, where unread columns cannot be auto-carried onto freshly
   created rows (see
   [projection pushdown](#projection-pushdown-where-it-applies-and-where-it-degrades)).
3. **`take_all()` materializes outputs in the driver.** Imposed by the `run() -> list[T]`
   contract. Fine for object-count results; a future sink-based return would remove it for
   very large outputs.

Relative to **Xenna**, this runner is at parity (same object-in-actor-pool model), and gains
1–2 (columnar transport, pushdown) that Xenna does not have. The residual limits are therefore
losses only against *idiomatic* Ray Data, and only for cases (2)–(3) and vectorization-bound
lightweight ops — a deliberate, bounded trade for a single maintained operator layer.

## Relationship to the existing Ray Data design

[`ray-data.md`](ray-data.md) advocates **separate, idiomatic implementations** with "no adapter
layers, no bridge code", on the premise that a shared interface "constrains both sides without
meaningful benefit" and forfeits Ray Data's columnar, Arrow-native, fusible primitives. This
proposal's counter-position is that the forfeiture is a property of a *naive* bridge, not of
decoupling itself: with **executor-owned physical representation** (task fields → Arrow columns,
`IOSpec`-driven pushdown), a single object-oriented operator layer keeps zero-copy transport and
projection pushdown while being written and maintained once. The genuine, bounded costs are
enumerated in [Performance model & residual limits](#performance-model--residual-limits) —
in-operator vectorization and fan-out lineage — not a wholesale loss of Ray Data's efficiency.

They can coexist tactically (both are "pipelines on Ray Data"), but they represent **opposing
long-term stances** on whether the operator layer should be engine-neutral. Choosing a primary
direction is a decision this document intends to surface, not to unilaterally settle.

## Testing strategy

- **Equivalence (CPU, default env):** run identical stages through `XennaRunner` and
  `RayDataRunner`; assert equal output payloads (order-insensitive).
- **Field↔column codec:** round-trip `attrs` fields ↔ Arrow columns for representative
  `PipelineTask` subclasses, including nullable and `large_binary` fields; plus the P1
  opaque-column fallback.
- **Projection pushdown:** a 1:1 stage declaring `reads` without a large field must not
  materialize that field into Python (assert via a sentinel/spy column), and the unread column
  must survive unchanged onto the output rows.
- **`IOSpec` honesty guard:** validation mode flags a stage that reads a field it did not
  declare.
- **Fan-out / drop:** a stage returning more rows than input, and one returning `None`, produce
  the expected row counts.
- **Mapping units:** `_runtime_env_for` and `_compute_strategy` return the expected objects for
  CPU / GPU / fixed-worker / stateless stages.
- **GPU (`env`-marked):** `_GPT2Stage` end-to-end under Ray Data, per the `gputest` task.
