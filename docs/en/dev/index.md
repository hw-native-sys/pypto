# Developer Documentation

How PyPTO is built: the IR, the pass pipeline, code generation, and the
infrastructure around them.

This is documentation for people working *on* the compiler. If you are writing
PyPTO programs, start with the [User Manual](../user/index.md).

## Sub-chapters

| Chapter | What it covers |
| ------- | -------------- |
| [IR](ir/index.md) | Node hierarchy, type system, operators, builder, parser, serialization, structural comparison |
| [Passes](passes/index.md) | The pass framework and every pass in the default pipeline, numbered in execution order |
| [Language](language/index.md) | The Python DSL syntax specification and external C++ kernel integration |
| [Code Generation](codegen/index.md) | Lowering IR to PTO-ISA dialect MLIR and to orchestration C++ |
| [Backend](backend/index.md) | Backend extensions, lowering pipelines and compile drivers |
| [Debug](debug/index.md) | Lowering IR to an executable PyTorch script for numerical validation |

## Top-level topics

| Page | What it covers |
| ---- | -------------- |
| [PTO Project Ecosystem](00-ecosystem.md) | The multi-repo toolchain — PyPTO, PTOAS, pto-isa, simpler, pypto-lib — and how they fit together |
| [Compile Profiling](01-compile-profiling.md) | Built-in wall-clock timing of the compilation pipeline |
| [Error Handling](02-error-handling.md) | `CHECK` vs `INTERNAL_CHECK`, PyPTO exception types, IR source locations in failures |
| [Logging](03-logging.md) | The two independent logging subsystems and which one a message came from |
| [Runtime DFX Flags](03-runtime-dfx.md) | The five runtime diagnostic sub-features exposed through `RunConfig` |
| [Replaying an Existing `build_output`](03-runtime-replay.md) | Re-run, edit, and re-measure a compiled build directory without recompiling |
| [Simulator Trace Cleaning](04-simulator-trace-cleaning.md) | Converting MindStudio Insight binary dumps into readable traces |
| [Worker Ring Sizing](05-runtime-ring-sizing.md) | How to set ring capacities for one-shot runs and reusable workers |
| [Persistent L3 execution](06-persistent-l3.md) | Reusing one worker across prepared distributed programs |
| [Memory Map](07-memory-map.md) | Rendering a pass dump into an interactive HTML map of on-chip memory |
| [Compile and Execution Entry Points](08-entry-points.md) | Every compile and execution entry point, the layer it belongs to, and when to reach for it |
| [Distributed Operators](distributed_ops.md) | The N6 distributed op family — typed DSL access to collectives and primitives |
| [PTOAS Op Status Matrix](ptoas-op-status.md) | Which public and compatibility PTOAS ops the compiler currently emits |
| [FP4](fp4.md) | Packed E2M1x2/E1M2x2 types, byte-carrier ABI, and existing E2M1 operator support |

## CI test jobs

Most jobs below use the name of their first suite in `tests/ci/suites.py`.
`ut` stands for unit tests and `st` for system tests. A shard is a group of test cases.
The two A2/A3 jobs run different groups (`shard-a` and `shard-b`) in parallel when runners are available.

| Job | Coverage |
| --- | -------- |
| `ut-host` | Host unit tests and repository lint tests |
| `st-codegen` | Code generation without device execution |
| `st-a2a3-shard-a` | Examples, test harness, general runtime tests, process-isolated tests and Torch-NPU interop |
| `st-a2a3-shard-b` | Operators, cross-core tests, paged attention, Torch-NPU eager and capture tests, and two-rank SHMEM |
| `st-a2a3-dist` | A2/A3 distributed and multi-card tests |
| `st-a5-onboard` | A5 hardware tests in CI Full |
| `test-sim` | PTOAS unit tests and simulator tests for A2/A3 and A5 |
| `st-a5-daily` | A5 hardware tests in Daily CI |

Shard A runs Torch-NPU interop with the other `st-a2a3-isolated` tests.
That suite and Shard B's `st-a2a3-torch-npu` each use two workers with one card per worker.
Both require `torch_npu` and run each test in its own process with `--forked`.

## One system-test worker per device

From an activated checkout, `python -m pytest tests/st/runtime/ops/test_gemv_a5.py --platform=a5 --device-workers=4`
requests four cards in one `task-submit` allocation. Each xdist worker receives one physical ID
through `device_ids`, `test_config.device_id` and its own `TASK_DEVICE`. Choose any positive count.
Inside an existing allocation the same command reuses its cards if the count matches.
`--task-queue-timeout` and `--task-max-time` set the queue and execution limits in seconds.
Use this mode for independent single-card tests. Collection and codegen-only runs do not reserve cards.

## Stream prepared hardware tests

CI Full overlaps preparation with device work for four suites. All use 16 preparation workers
and a batch size of 64 distinct compile keys. The host publishes a partial batch when the
oldest ready key reaches the wait limit or preparation ends.

| Suite | Device workers | Cards per worker | Partial batch wait |
| ----- | -------------: | ---------------: | -----------------: |
| `st-a2a3-shard-a` | 2 | 1 | 60 s |
| `st-a2a3-shard-b` | 1 | 1 | 10 s |
| `st-a2a3-dist` | 2 | 2 | 45 s |
| `st-a5-onboard` | 4 | 1 | 20 s |

For example, run the distributed suite from an activated checkout with access to the queue.

```bash
python -m tests.ci.run_suite --suite st-a2a3-dist --stream-batch-size 64 --stream-max-wait 45
```

Omit `--stream-batch-size` or set it to zero to wait for the full preparation manifest.
The default wait is 10 seconds. The host groups keys by platform and runtime. Each allocation
can consume up to four ready batches (`--stream-max-batches`, range 1–4). Set the limit to
one to release after each batch. Workers return their cards when no more work is ready.

For ordinary single-card selections, a worker runs compatible batches of prepared artifacts.
Pytest validates the recorded outputs on the host while a separate device pass handles deferred
items. A short final group can share that request when the batch limit exceeds one.

Multi-worker, multi-card and mixed selections run prepared tests through pytest. The runner
requests the suite's full worker topology, then checks which batches are ready at allocation
time. For example, two workers on four cards receive disjoint pairs. Each worker runs the
original test body, so distributed fixtures still control rank setup and validation. Multi-program
tests and isolated tests wait for all their inputs. If they share a compile key with other
tests, all users of that key stay together for final processing.

After preparation finishes, the default policy runs all remaining IDs in the ordinary pytest
pass and a separate isolated process on the same allocation. A blocked queue can therefore
turn the whole selection into a single request. A failed allocation or missing result fails the
suite without replaying device work. The merged JUnit report preserves the original test IDs.

The A2/A3 and A5 onboard suites show pytest headers, grouped progress, outcome counts and elapsed
times. Expand `Test cases` at the end of a suite in GitHub Actions to see the full pytest IDs,
including class names and parameters. The heading counts selected, skipped and missing results.
A missing result means pytest selected the case but did not report its completion. The list
covers the selected tests only. It cannot detect a test excluded before collection.

During streaming, the live bar tracks the entire suite. A named row marks a completed group.
`running...` and `complete` show cumulative counts. Live times and `TOTAL` use elapsed suite time.
For each group, `pytest=` measures the time from its first pytest report to its last teardown
in each pass. Overlapping intervals count once. Gaps between passes, device queue waits and
separate artifact execution are excluded.
`executed` counts device outputs awaiting validation. Only pytest results contribute to
`pass`, `fail`, `skip` and `xfail`. The host and deferred passes share one summary.

The `stream-logs/` directory in each suite artifact retains the full transcripts and
per-pass case lists. The two-rank SHMEM step groups rank results by runtime and stores its
preparation and device logs and per-rank JUnit reports in `st-a2a3-shmem-reports`.

Compare `total_sec` and the JUnit test IDs across runs. In the `streaming` section of `timings.json`,
`keys_executed_before_manifest` counts keys in batches completed before preparation finished.
`batch_allocations` counts successful requests, including the final native request when using xdist.
The separate deferred request for single-card artifact execution is excluded.
`batches_in_native_pass` counts batches combined with deferred items.
`batch_submit_sec` includes queue wait and startup, while `batch_execute_sec` measures the batch loop
inside the allocation. `prepare_execute_overlap_sec` includes queue wait. Neither interval measures
device utilization. Compile and golden worker seconds are summed over parallel workers.

## A5 onboard CI

`st-a5-onboard` prepares mixed-kernel, GEMV and MX cases using
`--collect-only --precompile-workers=16 --prepared-cases=DIR` while ready cases run.
This writes the compiled programs, inputs and golden outputs to a fresh directory in the checkout.
Four workers run the prepared tests with `--prepared-cases=DIR` and `--device-workers=4`.
Tests marked for process isolation run in a separate pytest invocation.
The HF32 test patches the compiler inside its test body and compiles there.

## Run A5 distributed CI on demand

On an open PR targeting `main`, post `/ci a5-distributed` as a new conversation
comment after automatic lint passes for the current PR head to run
`onboard-tests-a5-distributed` on its test merge. If lint is missing, running or
failed, post the command again after lint passes. Once lint passes, the request creates the
`ci/a5-distributed` check on the PR head before validating the test merge. Its second parent must
match that head. Its first parent can be up to 10 commits behind `main` and must still be in
`main`'s history. If validation fails, the check shows the reason and links to the workflow run.
After the device job runs, the same check links to its results and artifacts.
Repeated commands for the same PR head reuse an active or successful run. If a run ends without
success, including a timeout, post the command again. The new request closes any unfinished checks
from that run. New checks record their PR number so the command can also retire a pending check
after its workflow run is deleted. Rerunning the entire workflow publishes the current attempt's
check before device scheduling. A result-only retry completes the pending check directly.
Only the dedicated comment requests this job. When the PR contains
`tests/st/distributed/test_l3_urma_async.py`, it runs the suite on two A5 cards. Four-rank cases are skipped.
Otherwise it runs the bootstrap placeholder. A passing placeholder does not
verify hardware behavior.

## Comment-triggered full CI

Automatic lint and requested full CI both use the PR's GitHub test merge, including for forks.
Changes to workflow YAML, composite actions and `ci_control.py prepare` are exercised together
with the code they test. The PR-only `CI` workflow (`ci.yml`) runs `changes`, `toolchain`,
`pre-commit`, `clang-tidy` and `lint-gate`. The separate `Docs / build` check also runs.
Documentation-only PRs retain the automatic `clang-tidy` exemption.

The shared job definitions live in `ci-full.yml`. After editing its preparation or lint jobs,
run `python tests/lint/generate_ci_lint.py --write` to regenerate `ci.yml`. Pre-commit checks
that these files agree. A separate `CI Full PR` workflow records the merge SHA when the PR
opens, reopens or receives a new head. Its first attempt schedules no device tests or wheel builds.

Anyone who can comment on an open PR targeting this repository's `main` can request the full suite
by posting a new comment containing exactly

```text
/ci full
```

1. `CI Command` on `main` checks the current PR and its GitHub test merge. It waits up to
   60 seconds for GitHub to report consistent mergeability and parents. A conflicting PR or a
   change to the head during admission requires a new request.
2. The latest eligible automatic lint run must match the PR number, head, workflow ID and fork.
   Its base must still be in main's history. The workflow must succeed, including any lint job
   added by the PR. The command checks `pre-commit` and `clang-tidy` individually and accepts
   a skipped `clang-tidy` for verified docs-only changes. A newer failed, cancelled or unfinished
   run blocks reuse.
3. The command locates the matching `CI Full PR` run and verifies its immutable merge commit.
   The second parent must be the current PR head. The first parent supplies the actual tested
   base for path classification. Both the head and tested base may be at most **10 commits**
   behind live main, and main must still contain the tested base. This permits an eligible
   original PR snapshot when GitHub has refreshed the merge ref since lint ran.
4. Under the shared PR/head writer queue, the command binds `ci/full=pending` to the existing
   run ID and its next attempt, then requests a native rerun. GitHub retains that run's PR event,
   merge SHA and fork permissions. The caller loads `./.github/workflows/ci-full.yml` from the
   same commit. Preparation rechecks the head, merge, command binding and lint before tests start.

A repeated comment preserves a running request or a verified success that still satisfies the
freshness limit. A fresh binding gets one minute for its rerun to appear before another comment
can retry an interrupted request. A failed command receives a reply with the reason and a link
to the command logs. Editing an old comment does not start a new request.

Full CI reuses the verified lint result. Core tests run even for documentation-only PRs.
The suite includes unit, example, codegen, system, distributed, pypto-lib, A5 onboard and
simulator tests; self-hosted test jobs build or reuse wheels through each runner host's local
cache during job setup rather than running separate wheel warm-up jobs. `docs-examples` applies
to docs changes. A `PTOAS_VERSION` change requires both
`serving-guard-a2a3` and `serving-guard-a5`. They call `hw-native-sys/pypto-serving@main`
with the tested PyPTO merge SHA and select `unit-tests` on `npu-xp` and `v41-a5-smoke` on
`npu-a5`, respectively. Classification compares pinned commits and enables conditional tests
conservatively if the file list is unavailable or capped.

### Results and retries

GitHub attaches the full workflow's job checks and log links directly to the PR. `ci/full`
is the required commit status on the PR head. The command and the publishers load their
own code from `main` on GitHub-hosted runners. PR test jobs use read-only permissions and
`cache-mode: read`, and rely on each runner host's local wheel cache during setup rather than
cross-job wheel artifacts. Runner access policies govern which
self-hosted runners a PR-authored workflow can target.

`CI Full Status` verifies the bound run ID and attempt, the PR head and the merge parents.
It checks GitHub's record of the called `ci-full.yml` against the PR merge ref and SHA.
The current attempt's `full-result` must pass the job requirements from that revision, and
the tested base must still be fresh. Results from a partial native rerun include
retained dependencies from earlier attempts. An unbound run or an older attempt cannot settle
a newer request. The command starts the trusted `CI Full Progress` monitor before it
requests the rerun, so a lost rerun response can still be reconciled at completion.

Use **Re-run failed jobs** for the same revision, or post `/ci full` to rerun the full suite
after a failure. A new head needs fresh lint and a new comment. If GitHub's rerun window has
expired, update or reopen the PR to create a fresh run. If results are visible but the gate is
pending, run **Actions → CI Full Status → Run workflow** on `main` with the full run ID.
Use **CI Full Progress** with the same ID to resume monitoring.
Historical full runs dispatched on `main` from `ci-full.yml` or the earlier `ci.yml` retain
their original workflow, status recovery and per-job commit-status mirrors.

### Operator rollout

1. Keep the main ruleset's required `ci/full`, lint and review checks.
2. Merge the command handler, publishers and PR workflows into `main`. Issue comments use the
   handler installed on the default branch. Update or reopen existing PRs to create a
   `CI Full PR` run. This flow uses the repository's built-in token.
3. On a test PR, change a lint step or full job and verify its log after `/ci full`. Check
   a fork, a failing job, **Re-run failed jobs**, and the resulting `ci/full` status.

When migrating branch protection, keep any existing heavy-test requirements until the new
`ci/full` has passed on a test PR. Restore and verify the previous requirements before
removing `ci/full` during rollback. A merge queue requires separate `merge_group` support.

Pushes to `main` and manual runs of `CI Full` on `main` test that main revision. A manual
main run also exercises both serving guards. The comment entry point handles PR revisions.

## Automated PR Review

The `Neon Review` GitHub Actions workflow reviews only non-draft pull requests targeting `main` when
they are opened, reopened, updated, or marked ready for review. It uses the
trusted workflow from the default branch, checks out the pull request head as
untrusted input, and posts the result from a separate GitHub-hosted job.
These PR events create three checks. After `prepare` authorizes the PR, `neon-review` sends the
source, the diff for this review round and PR discussion to Gemini Neon. The `publish` job posts
one **Neon Review** on the examined commit. For an eligible PR, a complete passing review can
produce an approval from `github-actions[bot]`.

Findings with verified diff locations appear as inline review comments, which
can be replied to and resolved independently. Findings outside the diff, without
a location, or with an invalid location remain in the review summary. Reported
locations outside the diff link to the reviewed head or merge-base commit when
available. If optional location metadata requests fail, findings still appear
in the summary without inline anchors or unavailable links.
An identical inline comment from this workflow on the same commit is not posted
again. Each actionable finding prevents automatic approval, including unanchored findings.

### Discussion context and re-review

Every run fetches the current PR description, conversation comments, review
bodies, and all inline threads and replies, including resolved/outdated state.
The first Neon review covers the full PR on normal entry points and common supported boundaries.
A follow-up rechecks earlier findings at the current head and reviews only direct regressions in
commits since the last covered head. With an unchanged head it only reassesses earlier findings.
For unresolved non-inline findings, Neon cites the earlier review and gives a short status.
Gemini uses the discussion as evidence, reassesses disputed findings against expert explanations
and current code, and explains any remaining disagreement. A repeated actionable finding can cite
its own existing thread instead of posting a new inline comment; it still
prevents approval. The model judges semantic equivalence using the discussion;
the publisher verifies the reviewer marker and accepts only a workflow-bot root comment from this PR whose file
matches the finding or was renamed to the finding's current file according to
the PR file metadata. Matching line numbers or diff sides are not required.
Missing or oversized discussion input fails the run rather
than silently omitting context (the snapshot limit is 8 MiB).

P2 requires a PR-induced regression with a realistic trigger, an observable consequence and
a reason to fix it before merge. A finding outside the PR diff must trace a normal-pipeline
crash, silent wrong result or build failure directly to the change. P1 requires a mainline
silent wrong result, race, deadlock, definite crash or out-of-bounds access, injection, or broken
main build or submodule resolution. Diagnostic wording, documentation or test assertion
synchronization, xfail style and optional verifier parity are P3 and omitted.

Each finding identifies its trigger scope and whether it already reproduced at the PR merge base.
The publisher filters pre-existing issues, synthetic or unsupported Raw IR triggers, and explicit P3s
from the summary, inline comments and approval decision. A regression in the supported contract of a
public low-level API changed by the PR remains actionable.

Approval uses the discussion snapshot collected at the start of that review.
Later discussion changes do not invalidate an otherwise valid approval; request
another review after posting a correction when a new assessment is needed.

The PR author or a collaborator with write, maintain, or admin permission can
request another review without pushing for PRs targeting `main`. Add a **new PR Conversation comment**
containing this exact command on its own line (explanations can precede it):

```text
/ai-review
```

Quoted/fenced commands, edited comments, bots, ordinary issue comments, and
commands from other users do not start a review. After quoted text, leave a
blank line before the command: continuation lines remain inactive until that
boundary, even when they omit the `>` marker. Inline replies are included
as context but do not trigger the workflow: post the command in Conversation.

The comment run first looks for a verifiable `pull_request_target` run from
`Neon Review` or `Neon Review Retarget` for this PR's current head and base branch. It reuses a queued/running run,
or, when a rerun token is configured, reruns **all jobs** of a completed run. This updates the existing PR Actions checks and
rebuilds both context and result artifacts under the same attempt number.
The comment run itself remains a separate, short routing run; its Actions
summary links to the selected PR run. Requests for the same PR are serialized,
with up to 100 pending preparation jobs retained; further arrivals are canceled
when that queue is full.

Set the repository secret `AI_REVIEW_RERUN_TOKEN` to a fine-grained PAT with
**Actions: write** for this repository to refresh the original PR checks. Only the trusted
comment step receives it. Without this token, the command starts a standalone Neon review
and leaves the original checks in place. GitHub API failures are reported. Read-only lookup
uses `GITHUB_TOKEN` with **Actions: read** and **Checks: read**.

Routing starts from the PR number and fully paginates the current commit's
GraphQL `statusCheckRollup`, following Actions check runs to their workflow run
IDs by validating each workflow run's `resourcePath` against the exact repository
path. This avoids depending on a GraphQL integer width. Each page must still
refer to the requested PR head. It verifies the
workflow, event, base repository, and artifact's repository, PR number, head
SHA, and base ref, without relying on workflow-run source metadata. A changed
head stops routing, including standalone fallback.
A small identity artifact is retained for 30 days; discussion content still
expires after one day. An unexpired discussion snapshot can also verify a run. If no verifiable run exists within GitHub's 30-day rerun window, the
command falls back to standalone review and explicitly reports that existing
PR Actions checks will not be replaced. Reruns use the original workflow revision.
Only `gemini-review-target-*` and `gemini-review-context-*` identify runs from the Gemini-only
workflow. A command on a PR with only retired workflow runs starts a standalone Neon review.

Gemini keeps its conversation and checkpoint in two Docker volumes keyed by base repository ID
and PR number. It passes the saved `conversation_id` to `agy --conversation`. The trusted host
verifies the returned ID and records the covered head and PR merge base together. The driver
supplies an incremental diff only if that head is an ancestor and the merge base still matches.
A rewritten history, a missing or pre-Neon checkpoint, or an incomplete previous round requires a
fresh full-PR review. The full Git history and current discussion remain available in every round.

When a PR closes, `Neon Review Cleanup` removes `pypto-gemini-sessions-<repository-id>-<pr-number>`
and its `-index` volume, including for drafts, merged PRs and when reviews are disabled.
The 30-minute job reclaims Gemini containers and networks, then attempts to release the PR's
volumes under the same lock even if resource reconciliation fails. Either failure fails the job.
Gemini review and cleanup hold an exclusive lock per repository ID and PR number
through the checkpoint update or volume removal. Different PRs can run concurrently.

Before creating or resuming volumes, a trusted host query checks
the live PR state/head and its latest close event. Volume labels record that
close event, so a reopened PR starts fresh and delayed cleanup preserves its
new session while removing older volumes. A queued review of a closed, draft,
or superseded head skips without publishing an artifact. GitHub state can
change after a read; queued review and cleanup jobs recheck under the lock.

The host launcher labels temporary Gemini containers and private networks with the repository,
run and attempt IDs. An `always()` cleanup step removes this attempt's containers and private
network, including after cancellation. The session volumes and shared relay persist.

Before starting another review, trusted host code reconciles leftover resources
under the review lock. It queries GitHub with **Actions: read** permission
and removes resources only when their exact owning attempt is `completed` and
its repository and workflow identity match. Discovery uses ownership labels only;
legacy resources without complete labels require a one-time manual cleanup.
Active attempts and other repositories' resources are retained; API failures stop
startup before any stale-resource deletion. A runner outage can prevent the
`always()` step; reconciliation recovers Docker resources on the next review
on that host. It does not recover temporary credential files left by a host outage.

Administrators enable or disable reviews with the repository Actions variable
`NEON_REVIEW_ENABLED`. Set it to `true` to enable reviews or `false` to disable them.
Close-event session cleanup runs in either case.

Set the Neon review and approval variables before merging the cutover. When the replacement
workflows reach `main`, new PR events and `/ai-review` use Neon. Disable the retired workflows'
enable and approval variables at cutover if historical runs are still available for manual replay.
The separate GitHub App handles automatic Codex reviews and `@codex review`. Disable Code Review
for the repository in [Codex settings](https://chatgpt.com/codex/cloud/settings/code-review).

The Gemini job uses the existing self-hosted runner labelled `Linux`, `ARM64` and `cpu-codex`.
The trusted driver uses GitHub CLI (`gh`) for host-side state checks and the installed launcher at
`~/.local/share/pypto-gemini-review/run`. The model container receives no GitHub token.

Deploy these commands on the review runner before enabling the workflow:

```text
run review-session [--session-lock-fd FD] --model MODEL --effort high --session-volume VOLUME [--print-timeout 20m] [--conversation UUID] INPUT_DIR RESULTS_DIR
run auth-maintenance --model MODEL
```

The review workflow selects `gemini-4-neon-high` with high reasoning effort.
Account maintenance uses the same model ID. The launcher runs the pinned
image `localhost:5000/pypto-gemini-review@sha256:886e02ba2f1612d52f7c4ec76ff8b6d25e1b8c586be90ee3c006fcf52af0b99e`
as the existing non-root account with its Google OAuth snapshot and proxy. It mounts
`INPUT_DIR/workspace`, `discussion.json`, `schema.json` and `pr.diff` read-only at `/workspace`,
`/review-discussion.json`, `/review-schema.json` and `/pr.diff`. The runner fetches and verifies
the authorized Git objects, disables checkout hooks, and materializes repository symlinks as text.
Only the provider's conversation data belongs in the specified volume. Keep the separate checkpoint
volume, persistent OAuth store, other PR sessions and GitHub credentials outside the model container.
For CI, label only per-attempt containers and private networks using
`org.pypto.gemini-review.repository`, `.run` and `.attempt` (all with the same prefix), populated from
`GITHUB_REPOSITORY_ID`, `GITHUB_RUN_ID` and `GITHUB_RUN_ATTEMPT` in the launcher's environment.

Pass the trusted `INPUT_DIR/prompt.txt` to `agy -p` with the selected model, effort,
`--output-format json` and `--json-schema /review-schema.json`. Use a trusted workspace configuration
and opt out of repository-provided instructions, skills and commands. For a saved conversation pass
the exact UUID. Save native stdout to `RESULTS_DIR/result.json` and keep stderr private. Propagate
the CLI exit status. The driver validates `SUCCESS`, the conversation ID and `structured_output`
before uploading the review as `response.txt`.
If a review field fails validation, the Actions log shows its path within `structured_output`,
the reason, what the validator expected and the JSON type it received. The diagnostic keeps model
text and unrecognized field names private.
The original `run review` remains available for standalone diff reviews. The native response format is described in the [Antigravity CLI headless reference](https://antigravity.google/docs/cli/headless/).

For each call, CI passes the open PR lock to the host launcher using `--session-lock-fd`.
The launcher verifies the descriptor against the PR's lock file and keeps it on the host.
The driver also holds `ci.lock` in shared mode for compatibility with older drivers that lock it
exclusively. The launcher takes its separate OAuth lock while copying credentials for a review.

CI passes `--print-timeout 20m`. The host allows 21 minutes for that call and the job allows
50 minutes including checkout and lock acquisition. On failure, the driver reads
`~/.local/state/pypto-gemini-review/diagnostics/<repository-id>/<run-id>/<run-attempt>/call-<n>/summary.json`
and logs the exit status, timeout flag and recognized error codes with their retry flags.
Each call requires at least 31 minutes left in the job, including 21 minutes for the host and
10 minutes for result verification, upload retries and cleanup. For an explicitly retryable
failure, the driver checks the budget before and after a 10-second wait and retries at most once.
A print timeout ends the review for this run.

The Actions log records when the driver waits for and acquires the PR session lock, and when each
host launcher call starts and exits. The exit line includes the status and elapsed time.
The driver also labels resource reconciliation, PR session preparation, checkpoint reads and
checkpoint writes. A host command failure shows the stage and exit code even if no call directory exists.
To include the actual `agy` process times, the host can atomically write `timing.json` alongside
that call's `summary.json`. Write `agy_started_at` as soon as process start is observed, then
add `agy_finished_at` on exit. Both fields are UTC timestamps such as `2026-11-30T08:00:00.123456Z`.
The driver reports each timestamp once, including a start observed while the launcher is still
running. A cancellation can leave only the last observed stage in the Actions log.

For a private failure snapshot, the host can journal the current turn's step indices, types,
states and timestamps as they occur. After a failure or cancellation, use the journal and
observed exit information to record the last completed step, any active tools and the time
since the last event in `failure.json`. Keep the journal outside the temporary results directory
so the snapshot can be reconstructed after cleanup. Mark gaps as unknown and omit prompt text,
tool arguments, output and credentials.

For acceptance, use separate test volumes and fresh containers. Resume the first conversation
and recall a random value from its previous turn. Start a second PR and check isolation. Verify a
finding against a source file and the discussion, and test maintenance with no PR data.
During a running test review, invoke `cleanup_ai_review_resources.py --current-gemini` once with the
same run identifiers. Verify that its containers and private network disappear, its session volume
remains and the shared relay stays healthy. The cleaner retries a still-present ID for up to
20 seconds when Docker reports a concurrent removal or a network endpoint is still detaching.
If Google requires interactive authorization, run `~/.local/share/pypto-gemini-review/run login` over SSH.

The standalone CI helpers in `.github/scripts/` support Python 3.8 and newer.
Their type annotations are deferred so importing them does not require Python
3.9 built-in generics or Python 3.10 union operators. This compatibility is
limited to these host-side scripts; PyPTO itself still requires Python 3.10+.
The helper tests run as part of the regular Python 3.10 unit-test job. CI has no
dedicated Python 3.8 helper-test check. The review workflow uses the host
interpreter and does not install Python or depend on the Python version inside
the review container.

Gemini gets three result-upload attempts, each limited to two minutes. After failures it waits
10 and then 30 seconds, replacing any partial artifact for the same run and attempt. If all
uploads fail, the Gemini check fails and the publisher withdraws any earlier automatic approval
on the current revision.

`Neon Review Auth Maintenance` runs weekly or via **Run workflow**. The Gemini launcher's
`auth-maintenance` command runs a trusted prompt with no PR mounts and persists any required
Google token refresh under its OAuth lock. Review containers use temporary credential snapshots.

### Automatic approval

Set the repository Actions variable `NEON_REVIEW_AUTO_APPROVE=true` and allow GitHub Actions
to create and approve pull requests. Set it to `false` for feedback only. Required CI checks still apply.
PRs authored by `github-actions[bot]` receive comments instead of approvals,
because GitHub does not allow authors to approve their own PRs.

The trusted Gemini driver reviews the authorized head and requests structured JSON from
`agy --json-schema`. The prompt, schema and publisher come from the workflow commit
(`github.workflow_sha`). An approval requires a schema-valid, complete Neon review from the
current attempt with no findings left after the policy filter. The publisher checks the head SHA,
base branch name and reviewed merge base before approving. Retargeting to another branch at the same
SHA invalidates the review.

Invalid, empty, oversized, inconsistent, or incomplete output never approves.
The publisher does not read branch protection rules, CI results, or mergeability
to decide whether to approve. An `APPROVE` records the code-review result; it
does not merge the PR. GitHub evaluates configured CI checks and conflicts
separately when a merge is requested. The workflow does not require the head to
be up to date with the base before approving.
The review body records the examined base SHA, but an ordinary advance of that
branch does not invalidate approval when the merge base stays the same. A base
rewrite that changes the merge base invalidates the review because it changes
the reviewed diff. GitHub's configured stale-review rule may independently
dismiss an approval if the merge base introduces new changes after publication.
If merge-base verification fails, the publisher keeps findings visible in a
`COMMENT` summary without unverified inline anchors, and withholds approval.
The publisher checks revisions again after approval and dismisses its approval
if an update raced with publication or verification failed. A replacement review
withdraws this workflow's earlier approval even if Gemini fails or the artifact is missing.
The workflow preserves human approvals.

`Neon Review Retarget` handles PR edits. When the base branch changes,
its GitHub-hosted job runs only trusted workflow-revision code and
revokes active approvals issued by this workflow or its predecessor, even when reviews are disabled, the
PR is a draft, or a bot retargets it. A fresh eligible review starts only after
invalidation succeeds. Title/body-only edits do not start review or cancel an
existing review. Invalidation has a separate concurrency group that does not
cancel running jobs when another event arrives. GitHub event delivery and job scheduling are asynchronous, so
revocation is not atomic with the base edit.

Changes under `.github`, `.claude`, `.codex`, or `.agents`, and changes to
`AGENTS.md`, `AGENTS.override.md`, `CLAUDE.md`, or `.gitmodules` require human review. The
publisher also requires human review for changes to the root `runtime` submodule gitlink,
including a pointer update, removal, replacement or rename. It checks both paths on renames.
Automatic approval requires a complete, verifiable changed-file list.

Automatic approval is an AI assessment, not proof of correctness. Prompt
injection and missed defects remain possible even with structured output.
Enabling the Actions approval setting applies repository-wide to workflows
with pull-request write permission. The existing credential snapshot inside
the isolated reviewer can still be exposed in encoded output. Prefer a credential-isolating API proxy for public-repository
review infrastructure. No model process receives the GitHub approval token.

The workflow must be merged into the default branch before these changes take
effect; pull-request-target runs use the default-branch workflow. Validate the
first clean review on a controlled PR and verify the review's commit ID and
`APPROVED` state before relying on it as a merge gate.

## See Also

- [PTO ISA reference](../reference/index.md) — the hardware model the backend targets.
- [Runtime documentation](https://www.pypto.ai/simpler/) — the scheduler that executes compiled programs.
