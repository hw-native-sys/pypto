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
| [Per-Task Ring Sizing](05-runtime-ring-sizing.md) | The three ring-size overrides on `RunConfig` and when to tune them |
| [Persistent L3 execution](06-persistent-l3.md) | Reusing one worker across prepared distributed programs |
| [Memory Map](07-memory-map.md) | Rendering a pass dump into an interactive HTML map of on-chip memory |
| [Compile and Execution Entry Points](08-entry-points.md) | Every compile and execution entry point, the layer it belongs to, and when to reach for it |
| [Distributed Operators](distributed_ops.md) | The N6 distributed op family — typed DSL access to collectives and primitives |
| [PTOAS Op Status Matrix](ptoas-op-status.md) | Which public and compatibility PTOAS ops the compiler currently emits |
| [FP4](fp4.md) | Packed E2M1x2/E1M2x2 types, byte-carrier ABI, and existing E2M1 operator support |

## Run A5 distributed CI on demand

On an open PR targeting `main`, post `/ci a5-distributed` as a new conversation
comment after automatic lint passes for the current PR head to run
`onboard-tests-a5-distributed` on its test merge. If lint is missing, running or
failed, the request ends before device scheduling. Post the command again after lint passes. The
`ci/a5-distributed` check on the PR head links to the run and its artifacts.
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

The PR-only `CI` workflow (`ci.yml`) runs `changes`, `toolchain`, `pre-commit`
and `clang-tidy`, followed by a lightweight `lint-gate`. The separate `Docs / build` check also runs. Documentation-only
PRs retain the automatic `clang-tidy` exemption. No device tests or wheel builds
start automatically for PRs. Heavy jobs are defined only in `CI Full`
(`ci-full.yml`), so automatic PR runs do not create skipped heavy-test checks.
The shared preparation and lint job definitions live in `ci-full.yml`;
`python tests/lint/generate_ci_lint.py --write` regenerates the PR workflow.
Pre-commit verifies that the generated file is current, preserving identical
lint behavior for PRs and main without maintaining two implementations.

Automatic PR runs, including forks, always select lint and load their controller
from the trusted PR base SHA. Editing `ci_control.py` in the PR therefore does
not change tier selection. The helper must already exist on main. Tier selection
does not depend on repository variables, which can be empty in fork PR runs.

This is a scheduling convention for the existing `pull_request` flow, not a
complete protection against malicious runner use. A PR can still modify its
workflow, remove a job condition, or add a job that targets an available runner.
The `/ci full` command validates the PR revision, and its result publisher
verifies the trusted dispatch, but neither restricts arbitrary PR-authored workflows.
Enforcing that boundary requires separate GitHub runner access policies and
trusted workflow restrictions. Those administrative settings are unchanged.

Anyone who can comment on a PR, including external contributors without
repository write access, can post exactly this comment in the PR conversation:

```text
/ci full
```

The `CI Command` workflow requires an open PR targeting this repository's `main`
branch and dispatches `CI Full` from trusted `main`. It fixes the PR head, base and test-merge SHAs and
verifies both GitHub's current test-merge SHA and its parents before any tests start. Fork PRs are supported.
The full-test base is read from the actual test merge's first parent, not the
PR's cached `base.sha` or an assumed current main. Its second parent must match
the current PR head. An existing GitHub merge snapshot may be used when its base
is an ancestor of live `refs/heads/main` and is **0–10 commits behind**; a snapshot
11 or more commits behind, rewritten history, or an unknown distance is rejected.
The dispatch inputs and run title record this actual tested base. Lint selection
uses the newest automatic run for the same PR head whose base remains in main history.
Before allowing full CI, the command compares the pinned PR head with live main:
**0–10 commits behind is allowed; 11 or more is rejected**. Only commits present on
main but missing from the PR count; the PR's own commits do not. A rejected
comment receives a reply with the count and instructions to rebase onto latest
main, wait for lint, and post `/ci full` again. The check runs before dispatch or
writing pending, and full preparation repeats it so manual PR dispatch cannot
bypass the limit. Automatic lint and main push CI are unaffected.
When GitHub is still computing the merge or its parents do not match the PR
head, the command polls every five seconds within a 60-second retry window on a
GitHub-hosted runner. An eligible older-base snapshot is accepted immediately.
The initial head and live main ref remain fixed during that wait: a changed
revision, closed PR, invalid target or confirmed conflict stops the request.
Full preparation verifies the exact pinned merge and base again, including
mergeability and both distances against live main. Conflicts require updating
the branch, waiting for lint and posting `/ci full` again. API errors, invalid
revisions, and ineligible snapshot bases are not retried as merge computation.
If validation or dispatch fails, a separate job replies in the PR with the
reason and a link to the command run's logs. Only that job has comment-write
permission; the admission job remains read-only. The reply is deduplicated for
each command run attempt. If failure occurs before the script can report a
reason, the reply points to the logs. The Actions summary also records the error.
After a timeout, post a new `/ci full` comment; editing an existing comment does
not trigger the command. Check whether dispatch already created a full run before
retrying an API failure.
An identical request already queued/running is not dispatched again. The command
validates the run linked by the current status before searching run history,
so a bound request is honored even before the run list indexes it. This also
recognizes a native rerun while the status still shows its previous failure,
including when main has advanced.
A verified successful full result for the same head that still meets the freshness
limit also makes the comment a no-op,
so another commenter cannot reset a green gate. Comment
access allows users to request device tests; it does not grant repository write
or merge permission, and duplicate detection is not a general rate limit.
After PR and revision checks, the command writes `ci/full=pending`
before dispatching, clearing any previous success while the publisher is queued.
A read-only admission job validates the PR and pins the head before joining
the publisher's PR/head queue. Inside that queue, the command checks the PR
and its revision again, writes pending, dispatches, and binds the pending status to
the returned run ID. A moved head is rejected rather than written under the wrong lock.
If the initial status write fails, no run is dispatched. If dispatch or run-ID
binding fails, the pending marker and full run title share the command run ID
and attempt. An accepted run can therefore publish its own result even after a
lost response; older runs cannot clear a newer command's marker. If no run was
created, retry `/ci full`. Legacy markers without a request ID still require
manual recovery. Publishers preserve the bound newer run even when run-history
searches have not yet indexed it.

The comment opens the downstream test stage after `pre-commit` and `clang-tidy`
have passed in the latest matching automatic PR run. Matching includes the PR
number, head SHA, workflow identity and fork identity. Event base snapshots may
differ; only bases that are ancestors of live main are eligible. The newest
eligible run wins, including failures and cancellations, so rewritten main
history cannot reuse orphaned lint. A docs-only PR
may reuse a skipped `clang-tidy` after its changed paths are verified. Missing,
running or failed lint rejects the request; it does not reserve a runner while
waiting. Changes to the PR head require matching lint again. Main advancing
without a head change does not rerun lint; full tests use the pinned main merge
while reusing lint for that head.

The downstream run skips both lint jobs. A lightweight gate verifies their
reuse before tests start; revision checks and toolchain preparation still run.
For PRs, `/ci full` selects tests from the diff from the tested base to its pinned test merge. Changes limited to
`docs/`, Markdown or `mkdocs.yml` reuse lint. Touching `docs/` also runs the manual's executable
blocks in `docs-examples`. The separate `Docs / build` workflow builds the site on PR updates.
Standalone distributed simulator examples and the A5 register examples (`01_register_add_mul.py` and
`10_register_softmax.py`) run only `examples-tests`. The `basics`, `kernels` and `orchestration` packages load their examples on
import, and project tests load the A5 SIMT examples directly. Changes to those examples also run
the repository's unit, codegen and system tests, including distributed and A5 jobs. Changes to
`examples/models/qwen3_tp/weights.py` select its CPU weight tests. A PR touching both
documentation and covered examples runs the applicable checks from both groups.

Other code, including examples outside those checks and removed or renamed example scripts,
selects the full unit, example, codegen, system, distributed, pypto-lib, A5 and wheel jobs.
An unavailable, empty or capped comparison also selects the full suites. For an example change,
CI checks that the pinned base uses the same tests tree, including the simulator and its consumers, before narrowing the run.
A `PTOAS_VERSION` change requires
both `serving-guard-a2a3` and `serving-guard-a5` to pass. They select `unit-tests` and `v41-a5-smoke`, respectively,
from the serving CI workflow on `hw-native-sys/pypto-serving@main` and pass the tested PyPTO merge SHA.
PyPTO passes `runner-labels` to select `npu-xp` for A2/A3 and `npu-a5` for A5. Serving maintains the model tests
and device configuration. A manual full run on PyPTO `main` without PR inputs tests the dispatched
commit and requires both selected serving jobs to report success.
A failed wheel warm-up is advisory because test
jobs build locally if necessary; every applicable test must succeed.

### Results and retries

The PR keeps its original lint checks and displays each downstream job as an
independent `full / <job name>` commit status in the PR checks list, including
matrix legs and direct links to the original job logs. These are not jobs added
to the lint workflow. Commit statuses avoid the check-suite grouping and
overridden Details links of check runs created with Actions' `GITHUB_TOKEN`.
Queued and running jobs both display pending, with the phase in the description;
skipped/neutral jobs display success with their actual conclusion in the description.
Only `ci/full` determines whether the required tests passed.
Commits tested before the rollout may also display the historical `full / serving-guard` status.
`CI Full Progress` reads GitHub metadata on a GitHub-hosted runner and refreshes
these statuses roughly once a minute for one active full run, without executing PR code or giving test jobs write tokens. No
monitor runs while waiting for a comment. Polling slows down with concurrent
monitors and the shared API budget, reserving 200 requests for gate writers and
other automation; transient API errors, including initial run-ID resolution,
use bounded backoff. Each live monitor is bounded to five
hours; the finalizer explicitly dispatches reconciliation even after a monitor
failure or timeout. Progress checks are informational: require `ci/full` for
merge, not every `full / ...` check (some tests are conditional or advisory).

Native reruns publish to the same `full / ...` contexts, including results retained
from earlier attempts. GitHub displays the latest value once per context; its
status history is append-only. Unchanged results are not posted repeatedly.
The full workflow retains execution history, and each status links to its effective
job. A trusted router serializes progress writers per PR commit, so old runs cannot
overwrite newer writers. Historical check runs from the previous publisher remain
on their original commit; update the PR branch to get a clean status-only display.

`ci/full` is a commit status on the PR head, initialized by `CI Command` and
updated by `CI Full Status`. After binding the full run ID, `CI Command` explicitly
dispatches `CI Full Progress`. The monitor requests status publication when it
exits after identifying a trusted PR-full source; ordinary manual main CI does
not request a PR status publisher. The source ID is retained if later monitoring
fails, so that failure still requests reconciliation. The isolated `full-result`
job also dispatches both publishers, including
after failed tests and native reruns. Its status request waits for the source
run to complete before entering the writer queue, retrying failed status reads
within its five-minute polling window. Failure to dispatch informational job
checks does not change the test result. This avoids relying on
`workflow_run` delivery for runs dispatched with `GITHUB_TOKEN`; those events
remain a supplementary path. No additional token or App configuration is needed.
It stays pending while full runs and succeeds only after the `full-result`
job confirms all applicable tests passed. Skipped, missing, failed or cancelled
required tests cannot satisfy it. The publisher runs on a fresh GitHub-hosted
runner, reads GitHub metadata, and never executes PR code or downloads artifacts.
Before joining the status writer concurrency group, the router validates the
event's main branch, workflow identity and repository, then reads its exact run
attempt through REST to resolve the full-run title. Webhook display titles are
not used as job-level filters. The router passes the validated identity to the
writer, which re-reads live state before publishing. Unrelated
runs cannot displace a pending publisher. Commands and publishers use the same
`queue: max` concurrency group, so older events cannot replace an already queued
completion writer. GitHub permits 100 waiting jobs per group; excess arrivals are
cancelled, and a cancelled command or completion publisher must be retried.

If tests passed but `ci/full` remains pending because publication was missed,
run **Actions → CI Full Status → Run workflow** on `main`, supplying the existing
full workflow run ID as `run_id`. This only reconciles metadata; it does not
dispatch tests or use a device runner. It uses the same PR/head/base checks and
writer queue, preserves newer requests, and cannot turn an obsolete or failed
run green. This recovery entry becomes available after the updated workflow is
merged into main. Missing per-job checks can similarly be reconciled with
**Actions → CI Full Progress → Run workflow** and the same `run_id`.

Test jobs do not hold status-write or Actions-write tokens. Both `CI` and `CI Full`
workflows declare `cache-mode: read`: GitHub's cache service prevents cache
writes, including direct API calls from PR code. Hosted wheel sharing uses
artifacts from the same run, with separate names for each producer attempt.
Expired/missing artifacts fall back to building locally. This also makes CI's
main-branch cache access read-only; other workflows and self-hosted disk caches
retain their existing policies.

Use **Re-run failed jobs** on the full run in GitHub Actions. The original test
revision is preserved; the finalizer combines successful dependencies from the
previous attempt with rerun results. If only the finalizer is missing, rerun that
job too. The finalizer explicitly requests result publication, and the publisher
ignores superseded requests. Reruns made after the live monitor has exited
reconcile per-job checks when the finalizer finishes; to resume live progress,
dispatch `CI Full Progress` with the existing run ID. Rerunning an old run keeps
its original workflow code, so runs created before this fix still need the
manual recovery entry. A previously successful run may retain its green status
during a native rerun if no start event is delivered; use a new PR revision when
a fresh merge-gating evaluation is required.
If the router's run lookup fails but the event's origin and full PR title can
still be verified, it queues a failure-only update so an old green gate cannot
survive that lookup failure. This path preserves verified newer writers and
cannot grant success from event data. Events without a verifiable PR identity
are rejected; per-job progress retains its API retry behavior.
If publication finds that the PR has moved to another head, closed, or changed
its target, it invalidates the original tested head unless a verified newer request owns its
status. Resetting or reopening the PR cannot revive an old green rerun result.
Only dispatches from `main` can block a
duplicate request or supersede an earlier one; feature-ref dispatches are ignored.
Duplicate detection scans all statuses together from the PR creation time, splitting
creation-time ranges at GitHub’s search limit. Moving between unfinished statuses
cannot hide an existing request from that scan.
A rerun of an old request cannot cancel a
newer request. A new commit needs a new `/ci full` comment. If main advances during
the run, per-job results keep syncing and `ci/full` remains pending until completion.
A successful result applies the same limit to both the PR head and the actual
tested base: 0–10 missing main commits is allowed; 11 or more for either fails with
a rebase explanation in the status description.
Rewritten main history that no longer contains the tested base also fails.
Repeated comments preserve an ongoing run for the same head, or a successful result
that still meets this limit. This check is made at publication time; an already
published success is not automatically invalidated by a later main push. Requiring
an up-to-date branch at merge time is a separate ruleset policy, unchanged here.
Changed-path classification compares the test merge with its first parent. If `main` moved
a file after the PR branched, CI uses the path where the merge applies the edit. If the comparison fails
or reaches GitHub’s 300-file limit, all conditional checks are enabled.

If the live-run lookup fails, the publisher validates the GitHub event’s workflow,
repository, branch, and run identity before invalidating the gate. Event data
can never grant success; a verified newer published request or later attempt of
the same run is still preserved. Later attempts are verified through their exact
attempt metadata, not trusted solely from the status URL.
If a run-history lookup hits GitHub's search limit, or workflow/PR/job metadata cannot
be read, the publisher preserves a verifiably newer published request or attempt; otherwise
it marks `ci/full` failed. An old
green result must not survive an unverifiable rerun. Post `/ci full` again to
create a recent request with a small history window.
The external `pr-rerun` service remains unchanged: it can still rerun eligible
ordinary PR CI, but does not discover/authorize these dispatched full runs.

`main` pushes and manual full runs without PR inputs execute `CI Full`.
Daily CI and Gemini Review keep their existing policies. Manual PR inputs are
intended for the comment handler; leave all four empty to run CI against main.
Publishers accept full runs created in either `ci-full.yml` or the former
combined `ci.yml`, verifying each path against its workflow ID. Older run IDs
remain recoverable, and native reruns keep their original workflow. Newer-run
ordering across the split uses original creation times, not the independent
workflow run counters. Automatic lint runs can never publish full success.

### Operator rollout

The old repository variable `CI_COMMENT_TIERS_ENABLED` is no longer used as an
activation switch. PR runs always use lint; setting, clearing or changing that
variable does not enable automatic full CI. No GitHub App secret, public webhook
endpoint or service update is needed.

1. Ensure the main ruleset requires `ci/full`, keeping `pre-commit`, `clang-tidy`
   and existing review requirements. Select the GitHub Actions source where
   available. Keep the former heavy-test requirements until the checks below
   pass. The comment handler and controller must already be installed on main
   so the rollout PR can satisfy `ci/full` before merging.
2. Merge the updated workflows and helpers onto `main`.
   Update the test PR branch to include this version and let its automatic lint
   finish. Older runs without the PR/head/base lint title cannot be reused. Existing
   historical skipped checks are not deleted; the clean job list applies to new
   runs using the split workflows. The `ci.yml` identity and lint job names stay
   unchanged, allowing the rollout PR to reuse lint through the old main controller.
3. On a test PR, post `/ci full`. Validate fork checkout, an actual failing test,
   **Re-run failed jobs**, and the resulting `ci/full` commit status. Confirm
   external commenters can trigger full, invalid PRs cannot launch it, and
   stale-head results cannot approve a newer revision.
   Do not require the dispatch job `full-result`
   itself: it belongs to the main workflow revision, not the PR head.
4. Once `ci/full` is required, remove the former individual heavy-test contexts
   from the required list, including the `unit-tests` matrix context. They may
   be skipped or absent in lint runs; coverage is now enforced by `ci/full`.

For rollback, restore automatic full CI in the workflow/controller code; clearing
the old variable has no effect. Keep the `ci/full` requirement until the previous
heavy-test requirements have been restored and verified on a new run.
This implementation targets the current PR merge flow, not merge queues;
`merge_group` support is required before enabling a merge queue.

## Automated PR Review

The `Gemini Review` GitHub Actions workflow reviews only non-draft pull requests targeting `main` when
they are opened, reopened, updated, or marked ready for review. It uses the
trusted workflow from the default branch, checks out the pull request head as
untrusted input, and posts the result from a separate GitHub-hosted job.
These PR events create three checks. After `prepare` authorizes the PR, `gemini-review` sends the
source, the diff for this review round and PR discussion to Gemini Neon. The `publish` job posts
one **Gemini Review** on the examined commit. For an eligible PR, a complete passing review can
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
The first Gemini review covers the full PR on normal entry points and common supported boundaries.
A follow-up rechecks earlier findings at the current head and reviews only direct regressions in
commits since the last covered head. With an unchanged head it only reassesses earlier findings.
For unresolved non-inline findings, Gemini cites the earlier review and gives a short status.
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
`Gemini Review` or `Gemini Review Retarget` for this PR's current head and base branch. It reuses a queued/running run,
or, when a rerun token is configured, reruns **all jobs** of a completed run. This updates the existing PR Actions checks and
rebuilds both context and result artifacts under the same attempt number.
The comment run itself remains a separate, short routing run; its Actions
summary links to the selected PR run. Requests for the same PR are serialized,
with up to 100 pending preparation jobs retained; further arrivals are canceled
when that queue is full.

Set the repository secret `AI_REVIEW_RERUN_TOKEN` to a fine-grained PAT with
**Actions: write** for this repository to refresh the original PR checks. Only the trusted
comment step receives it. Without this token, the command starts a standalone Gemini review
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
workflow. A command on a PR with only retired workflow runs starts a standalone Gemini review.

Gemini keeps its conversation and checkpoint in two Docker volumes keyed by base repository ID
and PR number. It passes the saved `conversation_id` to `agy --conversation`. The trusted host
verifies the returned ID and records the covered head and PR merge base together. The driver
supplies an incremental diff only if that head is an ancestor and the merge base still matches.
A rewritten history, a missing or pre-Neon checkpoint, or an incomplete previous round requires a
fresh full-PR review. The full Git history and current discussion remain available in every round.

When a PR closes, `Gemini Review Cleanup` removes `pypto-gemini-sessions-<repository-id>-<pr-number>`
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

Gemini Review keeps `NEON_REVIEW_ENABLED` and `NEON_REVIEW_AUTO_APPROVE` for reviews and automatic
approvals. Keep their configured values through the rename. If historical runs can still be replayed,
disable only the variables for workflows retired before the rename.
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

`Gemini Review Auth Maintenance` runs weekly or via **Run workflow**. The Gemini launcher's
`auth-maintenance` command runs a trusted prompt with no PR mounts and persists any required
Google token refresh under its OAuth lock. Review containers use temporary credential snapshots.

### Automatic approval

Set the repository Actions variable `NEON_REVIEW_AUTO_APPROVE=true` and allow GitHub Actions
to create and approve pull requests. Set it to `false` for feedback only. Required CI checks still apply.
PRs authored by `github-actions[bot]` receive comments instead of approvals,
because GitHub does not allow authors to approve their own PRs.

The trusted Gemini driver reviews the authorized head and requests structured JSON from
`agy --json-schema`. The prompt, schema and publisher come from the workflow commit
(`github.workflow_sha`). An approval requires a schema-valid, complete Gemini review from the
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

`Gemini Review Retarget` handles PR edits. When the base branch changes,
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
