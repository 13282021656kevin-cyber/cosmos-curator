# Resumable Run Ledger — Cross-Restart Cold Resume for Curation Pipelines

> **Status:** Proposal (design only; feasibility-reviewed 2026-07 against the current code — see
> [Feasibility review](#feasibility-review-code-grounded))
> **Author:** _to be filled by MR author_
> **Date:** 2026-07
>
> **Scope in one line:** add a lightweight, task-level, durable **run ledger** plus
> **idempotent input filtering** so a curation pipeline can be *cold-resumed* across a full
> process / cluster restart — a capability the engine's hot recovery (Xenna actor restart,
> Ray retries) does not provide — without reinventing DAG/per-op checkpointing.

## Summary

Cosmos Curator today has two recovery mechanisms and one observability mechanism:

- **Hot recovery (engine-level).** Xenna's actor pool converts actor/node death into structured
  recovery ([`actor_pool.py`](../../../cosmos-xenna/cosmos_xenna/ray_utils/actor_pool.py)), and
  worker lifetime/restart defaults are filled in by `_fill_stage_spec_defaults`
  ([`pipeline_interface.py`](../../../cosmos_curator/core/interfaces/pipeline_interface.py)).
- **Live diagnosis.** OpenTelemetry spans
  ([`tracing.py`](../../../cosmos_curator/core/utils/infra/tracing.py)), opt-in via
  `--profile-tracing`, no-op otherwise, exported to files / OTLP and viewed in Grafana/Jaeger.

What is often missing is **cold resume**: if the whole driver process dies or the cluster is
torn down mid-run, in-flight progress is lost unless a stage happened to write its output to
storage. A re-run then has no durable record of *which tasks already completed* to skip.

> **Important correction (2026-07 code review).** This gap is **not universal**. The video
> **split pipeline already implements correct cold resume** by output existence:
> `extract_single_cam_split_tasks` skips any video whose processed JSON and **all** chunk files
> exist, removing them from the input on every run
> ([`video_pipe_input.py`](../../../cosmos_curator/pipelines/video/utils/video_pipe_input.py)).
> That mechanism is chunk-aware and needs no ledger. The ledger is therefore **repositioned** as
> opt-in infrastructure whose differentiated value is: (a) **failure records** (the existence
> check only sees successes), (b) an **agent-queryable structured record** (`summary()` /
> `failed_tasks()`), and (c) **resume for pipelines that lack** such an existence check. See
> [Feasibility review](#feasibility-review-code-grounded).

The NVCF workflow orchestrator
([`examples/workflow/operate_nvcf_functions.py`](../../../examples/workflow/operate_nvcf_functions.py))
solves this only coarsely (one checkpoint per NVCF function invocation), not inside a pipeline.

This proposal adds a **task-level run ledger**: an append-only, strongly-typed, durable record of
task completion keyed by a stable `run_id`. On restart with `--resume`, the driver reads the
ledger and filters already-completed tasks out of `input_tasks` before handing the (smaller) set
to the runner. Because curation tasks are **independent** (one video → N clips, no global state)
and their outputs land in content-addressed storage, cold resume reduces to *"skip the tasks that
already finished"* — dramatically simpler than a partitioned/per-op checkpoint state machine.

## Why

- **Cold resume is a real gap.** Hot recovery only helps while the cluster is alive. Long video
  curation jobs (hours–days, 100M+ items) do get killed wholesale (spot reclaim, node pool
  teardown, driver OOM, deploy). Re-running from scratch wastes GPU-hours already spent.
- **The execution model makes it cheap.** Curation is streaming over *independent* tasks, not a
  monolithic dataset processed op-by-op. Independence ⇒ natural idempotency ⇒ resume is just
  input filtering. We do **not** need Data-Juicer-style partitions, convergence points, or
  per-op materialization.
- **Reuse existing primitives.** Task persistence already exists
  ([`stage_replay.py`](../../../cosmos_curator/core/utils/misc/stage_replay.py):
  `StageSaveConfig`, `stage_save_wrapper`), as does the transparent stage-wrapper pattern
  (`profiling_wrapper`, `stage_save_wrapper`) and unique output-path allocation
  (`TaskPathAllocator`). The ledger is a thin layer on top, not a new subsystem.
- **Agent-native substrate.** Combined with the static self-describing contract
  (`describe()` / `StageContract` in
  [`stage_contract.py`](../../../cosmos_curator/core/interfaces/stage_contract.py)), a dynamic
  run ledger lets an agent answer "what ran, what's left, what keeps failing, where to resume".

## Non-Goals

- **Not reimplementing engine fault tolerance.** Hot recovery stays with Xenna/Ray. The ledger
  only covers *cold* restart. No per-op or per-actor checkpointing.
- **Not a partition/convergence framework.** We do not adopt Data-Juicer's partitioned executor
  model. Convergence-style stages (semantic dedup, sharding) are handled as explicit, opt-in
  ledger boundaries (see [Convergence stages](#convergence-stages)), not as the default shape.
- **Not a god-struct event log.** The ledger records a small, fixed, strongly-typed record per
  terminal task — not a ~30-field optional "Event" covering every event kind.
- **Not changing the operator API.** Stages keep `process_data` / `stage_setup` / `resources`
  unchanged. Ledger participation is injected transparently at the driver + a sink wrapper.

---

## Architecture

### Three-layer recovery model (division of labor)

```
① Xenna hot recovery   in-run actor/worker death → engine re-dispatches      (EXISTING)
② Ledger cold resume   full process/cluster restart → skip completed tasks   (THIS DOC)
③ OTel tracing         live "where is it slow / stuck"                        (EXISTING)
```

The new layer (②) touches only two points — **run start** (read ledger, filter inputs) and
**task completion** (append record) — so it imposes no cost on the hot path.

### Data model (strongly typed, append-only)

New module `cosmos_curator/core/utils/resume/run_ledger.py`:

```python
@attrs.frozen
class TaskRecord:
    task_id: str            # content-addressed stable id (hash of input uri)
    run_id: str             # stable hash of pipeline contract + params + code version + input set
    status: Literal["done", "failed"]
    output_uri: str | None  # idempotent artifact pointer (S3 / Lance / local)
    input_fingerprint: str  # detects whether the input changed since last run
    stage: str              # the checkpoint boundary the task reached
    ts: float
    error: str | None = None
```

- **Append-only**, written to `<output-path>/_ledger/<run_id>/` as JSONL or Parquet (co-located
  with artifacts; works on S3 / Azure / local via the existing storage client).
- **Per-worker shard files** (e.g. `records_<host>_<pid>_<ts>.jsonl`, the same per-worker-file
  convention the OTel trace writer uses in
  [`tracing.py`](../../../cosmos_curator/core/utils/infra/tracing.py)) so concurrent workers
  append without a lock; readers merge/compact. See [Ledger scale](#ledger-scale-100m-tasks) for
  the columnar read path used at large N.
- Every field is fixed and typed — deliberately unlike a catch-all optional-field event.
- `task_id` is produced by [`resume_key()`](#task-identity-resume_key) (below), the single id
  shared by the driver filter and the sink.

### `run_id` derivation (the correctness linchpin)

`run_id = hash(stage contracts via describe() + resolved params + code/version + input-set digest)`.

If the pipeline shape, parameters, code version, or input set changes, `run_id` changes and the
run starts fresh — resume never silently reuses stale work. `input_fingerprint` on each record is
a second guard at the per-task level.

### Task identity (`resume_key`)

The scheme hinges on computing **one stable id per task on both sides**: at the driver from an
*input* task, and at the sink from the *completed* (evolved) task. `PipelineTask` today has no
such concept (only `get_major_size`), and each pipeline's notion of input identity differs
(video path, image path, `session_id`). So identity is a **first-class, opt-in hook**, not an
assumed field:

```python
class PipelineTask:
    def resume_key(self) -> str | None:
        """Stable, content-addressed id for cold-resume dedup, or None to opt out.

        Must be identical for the input task and every task derived from it, and must
        survive serialization + re-run. Default None -> the task never participates in
        skip-on-resume (safe: it always re-runs).
        """
        return None
```

Curation tasks already carry the ingredients: `SplitPipeTask.session_id` is the source video
path, and clip/video ids are `uuid5(NAMESPACE_URL, ...)` (deterministic — see
[Idempotent artifact writes](#idempotent-artifact-writes-hard-prerequisite)). A video task therefore returns
`str(uuid5(NAMESPACE_URL, session_id))`, which is stable across the input→clips evolution because
`session_id` is preserved end to end. The `task_id_of(t)` in the driver snippet below is exactly
`t.resume_key()`. Tasks returning `None` (or stages marked non-idempotent, [Risk 2](#risks--open-questions))
always re-run — the conservative default.

### Injection points

| Option | Where | Pros | Cons |
|---|---|---|---|
| **A. Driver-level (recommended)** | `run_pipeline`: before `runner.run()` filter `input_tasks`; a terminal sink appends `done` | Central change; runner-agnostic (Xenna + Ray Data); simplest for independent tasks | Needs a terminal "sink" that writes the ledger |
| B. Transparent stage wrapper | Reuse the `stage_save_wrapper` pattern on a designated boundary stage | Zero stage-code change | Streaming "skip" logic lands in the downstream stage; more diffuse |
| C. Runner subclass | New `ResumableRunner` wrapping `XennaRunner` | Clean isolation | Detached from stage/task semantics |

**Recommended: A + a small dose of B.** The driver owns `input_tasks` and `run_id` (option A);
a `LedgerSinkStage` (or a wrapper on the terminal writer, using the option-B mechanism) records
completion. Because tasks are independent and outputs are persisted, **input filtering at the
driver is the entirety of cold resume**:

```python
# in run_pipeline, before runner.run(...)
if getattr(args, "resume", False):
    ledger = RunLedger.open(output_path, run_id)
    done_ids = ledger.completed_task_ids()
    input_tasks = [t for t in input_tasks if task_id_of(t) not in done_ids]
    logger.info(f"Resume run {run_id}: skipping {len(done_ids)} completed tasks")
```

### Idempotent artifact writes (hard prerequisite)

Cold resume is only safe if re-running a task cannot corrupt or double-write outputs. Artifact
writes must be **content-addressed** so a re-run overwrites/reuses the same path deterministically.

**The video pipeline is mostly there already.** Clip and video ids are deterministic
`uuid5(NAMESPACE_URL, ...)` hashes (`clip_extraction_stages.py:565`,
`metadata_writer_stage.py:306`), and the metadata writer already names outputs by those uuids
(`{video_uuid}_{chunk}.json`, `{video_span_uuid}/...`, `metadata_writer_stage.py:345/622`). So P2
is **not a wholesale `TaskPathAllocator` rewrite** — it is an *audit*: find the writers that still
use `TaskPathAllocator`'s incrementing `name_<NNN>.ext` index (`stage_replay.py:338-345`; e.g.
webdataset shard writers) and switch those to uuid-keyed names. Writers already keyed by uuid need
no change.

### Fan-out (video → N clips)

Record at the **video granularity**: mark `done(video_id)` only after *all* of a video's clips
are written. Cold resume skips whole videos. Avoid clip-granularity records (count explosion +
ambiguous partial completion). This mirrors Data-Juicer's partition granularity but uses a
natural business boundary instead of an artificial split.

### Convergence stages

Most curation stages have no global convergence, but semantic dedup / sharding do. For these,
place a ledger boundary **before** (all inputs `done`) and **after** (converged artifact `done`)
the stage and treat the convergence itself as one atomic step. This is the Data-Juicer
convergence-point idea, but declared **only where needed** rather than as a default framework.

### Ledger scale (100M+ tasks)

At the headline scale (100M+ items) the ledger itself is large: 100M records at ~200 B of JSONL
is ~20 GB, and materializing `completed_task_ids()` as an in-driver `set[str]` of 100M ids is
several GB of RAM plus a full 20 GB read on **every** resume — which would erode the GPU-hours the
feature is meant to save. The read path is therefore designed for scale, not just the write path:

- **Write** per-worker JSONL shards on the hot path (cheap, append-only, lock-free).
- **Compact** shards into a single **Parquet** dataset keyed/sorted by `task_id` (lazily or as a
  cheap post-pass). Resume reads only the `task_id` column, not the full record.
- **Membership** on resume is a hash-partitioned set or a Bloom filter over `task_id`, so the
  driver never holds all ids densely in RAM and the input filter cost is O(input), not O(ledger).

For the common "thousands–millions of videos" runs the naive JSONL-into-a-`set` path is fine; the
Parquet/Bloom path is only needed to honor the 100M+ claim, and can land after P3.

---

## Agent-native interface

Static contract (`describe()`) + dynamic ledger together give an agent the full picture:

- `describe()` — what a stage reads/writes, param semantics, error taxonomy, cost model.
- **Run ledger** — which tasks ran, which failed, at which stage, and where the artifacts are.

Expose a **read-only query API** (`RunLedger.summary()`, `RunLedger.failed_tasks()`) so agents
reason over structured results instead of parsing files. This enables "which videos keep failing
(→ likely dirty data)", "resume from here", "retry only the failed subset with param X changed".

---

## Phased implementation

- **P1 — Read-only ledger + task identity. ✅ Implemented.** Added `PipelineTask.resume_key()`
  (default `None`; `SplitPipeTask` returns a `uuid5` of `session_id`), the `RunLedger` /
  `TaskRecord` / `derive_run_id` core in
  [`run_ledger.py`](../../../cosmos_curator/core/utils/resume/run_ledger.py), and a transparent
  terminal-stage wrapper in
  [`ledger_sink.py`](../../../cosmos_curator/core/utils/resume/ledger_sink.py) that appends `done`
  records keyed by `resume_key`. Wired into `run_pipeline` via an opt-in `ledger_config` (default
  `None` → no behavior change). Landing the identity hook here keeps P1's records join-compatible
  with the P3 resume filter. Delivers "what ran" observability first.
- **P2 — Idempotent artifacts.** Switch artifact writes to `task_id` content-addressing so
  re-runs are safe.
- **P3 — Cold resume. ✅ Implemented.** `--resume` CLI flag on `CommonPipelineSettings`;
  `run_id` derivation in `run_pipeline` (`derive_run_id` over stage names + output-affecting
  params + `code_version()` + input `resume_key` digest, excluding non-output flags like
  `resume`/`runner`/verbosity so a resumed run matches the original); driver-level input filtering
  (`_filter_completed_tasks` drops tasks whose `resume_key` is already `done`, keeps opted-out
  tasks). When resume filters *everything*, `run_pipeline` **short-circuits and returns `[]`**
  instead of handing an empty input set to the engine (a streaming runner blocks on empty input).
  This is the step that actually resumes.

  **Real-machine end-to-end verified** (real `XennaRunner` + real Ray cluster, CPU stage): a first
  run processed 3 tasks and wrote the ledger (`_ledger/<run_id>/`, 3 `done` records); a second run
  with the same inputs derived the **same `run_id`**, read the ledger, skipped all 3, and
  short-circuited (`nothing to run` → `[]`). The short-circuit was added precisely because the
  first end-to-end attempt showed Xenna hanging on an empty input set.
- **P4 — Convergence boundaries + agent query API** (`summary()` / `failed_tasks()`).
- **P5 (optional) — Unify NVCF workflow checkpointing** onto the same ledger, removing the
  separate coarse per-invocation checkpoint in
  [`operate_nvcf_functions.py`](../../../examples/workflow/operate_nvcf_functions.py).

---

## File change list

| File | Change |
|---|---|
| `core/utils/resume/run_ledger.py` | **New** — `TaskRecord`, `RunLedger` (append/merge/query), `run_id` derivation |
| `core/utils/resume/ledger_sink.py` | **New** — `LedgerSinkStage` / terminal-writer wrapper (option B mechanism) |
| `core/interfaces/stage_interface.py` | Add `PipelineTask.resume_key() -> str \| None` (default `None`) — the driver/sink join key (P1) |
| `core/interfaces/pipeline_interface.py` | `run_pipeline`: `--resume` input filtering; wire the sink wrapper (mirrors existing `stage_save_config` / `profiling` wrapping) |
| `core/interfaces/stage_contract.py` | Add `idempotent: bool` to the stage contract (opt-out of skipping for stages with external side effects) |
| `pipelines/common_pipeline_settings.py` | Add `--resume` CLI field (default off) |
| `core/utils/misc/stage_replay.py` | Reuse `TaskPathAllocator`; extend to `task_id` content-addressing |
| `tests/cosmos_curator/core/utils/resume/test_run_ledger.py` | **New** — round-trip, merge, resume-filter, run_id stability, fan-out granularity |

---

## Feasibility review (code-grounded)

An implementation-feasibility pass against the current code (2026-07) found the approach **sound
and well-matched to the execution model**. Verified in code:

- **Idempotent ids largely already exist.** Clip/video ids are deterministic
  `uuid5(NAMESPACE_URL, …)` and the metadata writer already names outputs by them, so P2 is an
  *audit*, not a rewrite (see [Idempotent artifact writes](#idempotent-artifact-writes-hard-prerequisite)).
- **Task granularity is naturally video-level.** `SplitPipeTask` nests `videos[].clips[]` in one
  task and the split pipeline is a linear stage chain with no task-level fan-out, so `done(video)`
  is a clean boundary — the clip-count-explosion concern does not arise for this pipeline.
- **Injection points reuse existing machinery.** `run_pipeline` owns `input_tasks` and already
  wraps stages (`stage_save_wrapper` / `profiling_wrapper`); adding a sink + driver filter fits
  the pattern and is runner-agnostic (Xenna + Ray Data).

Gaps found and now folded into this doc:

1. **Task identity** was assumed (`task_id_of`) but `PipelineTask` has no id → added the explicit
   [`resume_key()`](#task-identity-resume_key) hook and pulled it into P1.
2. **Ledger scale** at 100M+ was unaddressed → added the columnar/Bloom
   [read-path design](#ledger-scale-100m-tasks).
3. **Stale `EventLogger` reference** removed (no such class exists) — replaced with the OTel trace
   writer's per-worker-file convention.

Remaining watch-items are tracked below: exactly-once sink ordering vs partial multi-file
artifacts ([Risk 6](#risks--open-questions)) and the weak `describe()` contribution to `run_id`
([Risk 7](#risks--open-questions)).

### Repositioning after P1/P3 (code-grounded)

Implementing P1 (ledger + `resume_key`) and P3 (driver filter) surfaced that the **split
pipeline already cold-resumes** via output existence (above), and that it **chunks one video
into multiple `SplitPipeTask`s** sharing a `session_id` (`chunk_tasks`,
[`clip_extraction_stages.py`](../../../cosmos_curator/pipelines/video/clipping/clip_extraction_stages.py)).
Two consequences:

1. **Do not wire the ledger into the split pipeline.** It would duplicate the existing
   mechanism, and a `session_id`-level `resume_key` is *unsafe* under chunking — one finished
   chunk would mark the whole video done. (The initial P3 wiring was reverted for this reason.)
2. **The ledger is opt-in and belongs where cold resume is genuinely absent**, plus for
   failure/agent-query value everywhere. A pipeline adopts it only if (a) it lacks an
   output-existence skip and (b) its input tasks expose a `resume_key` at the **same granularity
   as the persisted unit** (no task-level fan-out between input and sink, or a fan-out-aware
   completion key — the latter is deferred, see [Fan-out](#fan-out-video--n-clips)).

The `--resume` CLI flag and `run_pipeline(resume=...)` filter remain available for adopting
pipelines; `PipelineTask.resume_key()` defaults to `None` (opt out) so nothing resumes by
accident.

**Cold-resume audit (2026-07) — where the ledger adds value:**

| Pipeline | Already cold-resumes? | Ledger candidate? |
|---|---|---|
| Video split | Yes — `extract_single_cam_split_tasks` (chunk-aware output existence) | No (covered) |
| Image annotate | Yes — `_get_already_processed_output_ids` (`image_pipe_input.py`) | No (covered) |
| Video sharding | Now yes via opt-in `--resume` | **Adopted (fan-in).** `ShardPipeTask.ledger_completion_keys()` → per-clip `uuid`s; `extract_shard_tasks` skips the empty-output guard + filters completed clips on resume; default behavior unchanged. See below. |
| Video dedup | No | Poor fit — RAFT actor pool, not `run_pipeline`/`PipelineTask`; would need a synthesized per-parquet key |
| Example `super_resolution` | No | **Adopted** — `SplitPipeTask.resume_key`, one task/video, deterministic output; `--resume` skips already-upscaled videos |
| Example `sam3_event` | No | Yes, low-effort (also `SplitPipeTask`) — not yet wired |

The `super_resolution` example is wired as the reference adopter (opt-in `--resume`).

**Fan-in completion model (implemented).** Because a shard's `part_num` is not stable across runs,
the shard is not a resumable unit — each packed clip (`ClipSample.uuid`) is. So
`PipelineTask.ledger_completion_keys()` (default `[resume_key()]`) is overridden by `ShardPipeTask`
to return one key per sample, and the sink records a `done` per key. This is the general primitive
for any fan-in/convergence stage.

**Sharding production integration (✅ implemented, opt-in via `--resume`).** `extract_shard_tasks`
now, when `resume=True`, skips the "refuse non-empty output" guard and filters out clips already
recorded as sharded (`filter_unsharded_clips` against the ledger's completed `uuid`s); the
existing `starting_part_num` logic appends the remaining clips as new parts. `_shard` derives a
stable `run_id` from the output-affecting shard params (`_shard_run_id_params`, independent of the
input set so it matches across the original run and its resume), reads the ledger to build the
skip-set, and passes a `LedgerConfig` so the run records per-clip completion. **Default behavior is
unchanged** (no `--resume` → no ledger, guard enforced). Accepted tradeoff: a crash mid-shard can
leave an **orphaned partial tar** (harmless, wasted space) — the re-run reshards the un-recorded
clips into a new `part_num` rather than overwriting.

## Risks & open questions

1. **`run_id` derivation stability is the linchpin.** Omitting an output-affecting factor →
   wrong resume (skipping tasks that should re-run). Mitigation: `input_fingerprint` as a second
   guard + conservative default (when in doubt, re-run), aligned with the "declare nothing → get
   everything" stance `IOSpec` takes in [`ray-data-runner.md`](ray-data-runner.md).
2. **Idempotent writes are mandatory.** Stages with non-idempotent external side effects are
   unsafe to skip. Add an `idempotent: bool` declaration to the contract; non-idempotent stages
   do not participate in skip-on-resume.
3. **Do not drift into a Data-Juicer reimplementation.** Keep actions to the two points
   (driver + sink). No per-op ledger, no taking over engine fault tolerance. Hot recovery always
   stays with Xenna.
4. **Concurrent ledger writes.** Many workers append at once → use append-only per-worker shard
   files (the same per-worker-file convention the OTel trace writer uses) and merge/compact on
   read; avoid a global lock. See [Ledger scale](#ledger-scale-100m-tasks).
5. **Relationship to `stage_replay`.** `stage_replay` persists tasks for debugging/benchmark
   isolation; the ledger persists *completion* for resume. They share `TaskPathAllocator` and the
   serializer, but serve different purposes — whether they eventually converge is deferred.
6. **Sink exactly-once & partial multi-file artifacts.** `done` must be appended only *after* the
   real writer persists all of a task's artifacts (order: write → append). A crash in between
   leaves partial artifacts and no record → the task re-runs and overwrites deterministically —
   safe **only because** names are content-addressed. Multi-file-per-video outputs must therefore
   each be uuid-keyed, not index-keyed (see [Idempotent artifact writes](#idempotent-artifact-writes-hard-prerequisite)).
7. **`describe()` contributes little to `run_id` today.** Only one stage (SAM3) declares `IOSpec`;
   the rest return a sparse contract. `run_id` correctness therefore rests on resolved params +
   **code version** (define precisely — e.g. installed package version or git sha) + input-set
   digest, not on stage contracts. Treat the contract term as a bonus, not the guarantee.

## Relationship to other designs

- **Complements [`ray-data-runner.md`](ray-data-runner.md).** The ledger is runner-agnostic
  (driver-level filtering + sink). On the Ray Data runner it pairs naturally with Arrow/Lance
  stage-boundary checkpointing; on Xenna it pairs with worker hot restart. Neither runner's
  operator layer changes.
- **Contrasts with Data-Juicer's event-sourcing + DAG resume.** That approach builds a durable
  state machine *above* the engine (partitions, convergence points, per-op checkpoints, a
  ~30-field event log). This proposal deliberately stays minimal by exploiting task independence
  and storage-backed idempotency, delegating hot recovery to the engine and live diagnosis to
  OpenTelemetry.
