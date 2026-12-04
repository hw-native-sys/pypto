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
| [Backend](backend/index.md) | Per-architecture dispatch through `BackendHandler` |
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
Full includes the reused lint result, wheel warm-up, unit, example, codegen, system, distributed,
pypto-lib and A5 onboard tests, plus simulator tests. Core tests execute even for documentation-only
PRs. `docs-examples` applies when documentation changes. A `PTOAS_VERSION` change requires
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
Changed-path classification compares the pinned base and head SHAs, so later
PR pushes cannot change which conditional tests run. If the comparison fails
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
Daily CI and AI Review keep their existing policies. Manual PR inputs are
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

The `AI Review` GitHub Actions workflow reviews only non-draft pull requests targeting `main` when
they are opened, reopened, updated, or marked ready for review. It uses the
trusted workflow from the default branch, checks out the pull request head as
untrusted input, and posts the result from a separate GitHub-hosted job.
These PR events create four checks. After `prepare` authorizes the PR, `codex-review`
and `gemini-review` run in parallel. The shared `publish` job posts each successful
result on the reviewed commit. Both models receive the complete source, merge-base-to-head diff and discussion. When both
models pass and the PR is eligible, `github-actions[bot]` submits one **AI Review**
approval. Gemini feedback is labeled **Gemini Review** and Codex findings appear under **Codex Review**.

Findings from either reviewer with verified diff locations appear as inline review comments, which
can be replied to and resolved independently. Findings outside the diff, without
a location, or with an invalid location remain in the review summary. Reported
locations outside the diff link to the reviewed head or merge-base commit when
available. If optional location metadata requests fail, findings still appear
in the summary without inline anchors or unavailable links.
An identical inline comment from this workflow on the same commit is not posted
again. Location validation does not affect the approval policy: any finding
still prevents automatic approval.

### Discussion context and re-review

Every run fetches the current PR description, conversation comments, review
bodies, and all inline threads and replies, including resolved/outdated state.
Both reviewers use the discussion as evidence. They must reassess disputed findings against expert explanations and current code,
and explain any remaining disagreement. A repeated actionable finding can cite
its own existing thread instead of posting a new inline comment; it still
prevents approval. The model judges semantic equivalence using the discussion;
the publisher verifies the reviewer marker and accepts only a workflow-bot root comment from this PR whose file
matches the finding or was renamed to the finding's current file according to
the PR file metadata. Matching line numbers or diff sides are not required.
Missing or oversized discussion input fails the run rather
than silently omitting context (the snapshot limit is 8 MiB).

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
Actions also accepts the existing `@pypto-codex review` command.

The comment run first looks for a verifiable `pull_request_target` run from
`AI Review` or `AI Review Retarget` for this PR's current head and base branch. It reuses a queued/running run,
or reruns **all jobs** of a completed run (including successful runs when a new
assessment is requested). This updates the existing PR Actions checks and
rebuilds both context and result artifacts under the same attempt number.
The comment run itself remains a separate, short routing run; its Actions
summary links to the selected PR run. Requests for the same PR are serialized,
with up to 100 pending preparation jobs retained; further arrivals are canceled
when that queue is full.

Set the repository secret `AI_REVIEW_RERUN_TOKEN` to a fine-grained PAT with
**Actions: write** for this repository. Existing installations can keep using
`CODEX_REVIEW_RERUN_TOKEN` as a fallback. The token is
used only by the trusted preparation step for comment commands, never passed
to the PR checkout or review container. Missing credentials or API failures
fail visibly instead of silently leaving PR checks unchanged. Read-only lookup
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
expires after one day. Older runs can be verified from an unexpired discussion
snapshot. If no verifiable run exists within GitHub's 30-day rerun window, the
command falls back to standalone review and explicitly reports that existing
PR Actions checks will not be replaced. Reruns use the original workflow revision.
Review commands skip pre-rename, Codex-only runs and start a standalone AI Review
when no matching two-model workflow run exists.

Each reviewer keeps its own conversation and checkpoint in two Docker volumes, keyed by the
base repository ID and PR number. Codex resumes the saved root session with `codex exec resume`.
Gemini passes the saved `conversation_id` to `agy --conversation`. The trusted host checks the
returned ID before advancing the checkpoint. Every turn checks the full diff, source and latest
discussion. If the runner loses the volumes, both reviewers can start fresh using that snapshot.

When a PR closes, `AI Review Cleanup` deletes each reviewer's
`pypto-<provider>-sessions-<repository-id>-<pr-number>` volume and its `-index` companion,
whether merged or unmerged, including draft or
bot-authored PRs and when reviews are disabled. Codex uses one runner lock for review, cleanup and
credential maintenance. Gemini review and cleanup share an exclusive lock per repository ID and PR
number through the checkpoint update or volume removal. Different PRs can run concurrently.
Before creating or resuming volumes, a trusted host query checks
the live PR state/head and its latest close event. Volume labels record that
close event, so a reopened PR starts fresh and delayed cleanup preserves its
new session while removing older volumes. A queued review of a closed, draft,
or superseded head skips without publishing an artifact. GitHub state can
change after a read; queued review and cleanup jobs recheck under the lock.

Ephemeral review containers and private networks carry provider-specific repository, run and attempt
labels. Their identities are recorded before startup. Shell traps and a separate
`always()` step remove this attempt's containers, private network and credential
snapshots, including when the review is cancelled. Session volumes and the shared
egress network/relay are preserved.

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
`AI_REVIEW_ENABLED`. Set it to `true` to enable reviews or `false` to disable them.
If unset, the workflow reads `CODEX_REVIEW_ENABLED`. Close-event session cleanup runs in either case.

Both review jobs require a dedicated self-hosted runner labelled `Linux`,
`ARM64`, and `cpu-codex`. The runner provides the following host-managed
resources, none of which come from the pull request:

- GitHub CLI (`gh`) for trusted host-only state checks; its read token is never
  passed to the model container
- `/home/ci-runner/.codex-ci/auth.json`, readable only by the runner account
- the digest-pinned review and proxy images in the local registry
- the `pypto-codex-egress` Docker network
- a healthy `pypto-codex-proxy-relay` container on relay port `17895`
- a loopback-only mixed proxy on `127.0.0.1:7895`

The trusted Gemini driver calls the installed launcher at `~/.local/share/pypto-gemini-review/run`.
Deploy these commands on the review runner before enabling the workflow:

```text
run review-session [--session-lock-fd FD] --model MODEL --effort medium --session-volume VOLUME [--print-timeout 20m] [--conversation UUID] INPUT_DIR RESULTS_DIR
run auth-maintenance --model MODEL
```

The review workflow selects `gemini-4-hydrogen-medium` with medium reasoning effort.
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

Each Codex review checks out the exact PR head into a fresh, full Git repository in a
unique directory, without reusing the runner's cached object store. Before
starting the container, the host fetches the complete base, head, and trusted
workflow history, rejects shallow or partial clones, verifies reachable objects,
and renders the full merge-base-to-head diff, including binary contents. Missing
objects fail the job before review starts; the container does not need Git fetch
access. The temporary checkout is removed after the review.

Codex runs as UID/GID `1002:1003` in a read-only container with a read-only
repository mount, dropped capabilities, resource limits, and an internal Docker
network. The GitHub token with pull-request write access is available only to
the separate publishing job. Review output is rejected if it contains an exact
long-form value from the Codex credential and is labelled as automated,
untrusted content when posted.

Both reviewers share three result-upload attempts, each limited to two minutes. Failed
attempts wait 10 and then 30 seconds before retrying, replacing any leftover
artifact with the same run-specific name. Retries stop after a successful upload
or cancellation. If all attempts fail, that reviewer’s check fails. The other reviewer’s feedback can still be published.

The `AI Review Auth Maintenance` workflow runs weekly or via **Run workflow**. Independent jobs
check the ChatGPT and Google accounts. The Gemini launcher's `auth-maintenance` command runs a
trusted prompt in an empty environment with no PR mounts and persists any required token refresh
under its OAuth lock. Normal review containers continue to use temporary credential snapshots.

### Automatic approval

Set the repository Actions variable `AI_REVIEW_AUTO_APPROVE=true` and allow GitHub Actions
to create and approve pull requests. Set it to `false` for feedback only. During migration,
clear `CODEX_REVIEW_AUTO_APPROVE` so manual reruns of historical Codex-only workflows
cannot issue approvals. The new workflow falls back to that variable only when the new
variable is unset and always requires both models. Required CI checks still apply.
PRs authored by `github-actions[bot]` receive comments instead of approvals,
because GitHub does not allow authors to approve their own PRs.

The workflow checks out the authorized snapshot's exact head SHA and requests structured
JSON through `codex exec --output-schema` and `agy --json-schema`. The shared prompt, schema and publisher
come from the commit supplying the workflow file (`github.workflow_sha`),
independently of the PR's base revision. The publisher requires two validated
`pass` verdicts with empty findings from the same run and attempt, after checking the head SHA, base branch name, and
reviewed merge base are unchanged. Retargeting to a different branch at the
same SHA also invalidates the review, because the reviewed target branch has changed.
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
withdraws this workflow's earlier approval even if a model fails or an artifact is missing.
The other model's available feedback is still published. Human approvals are preserved.

`AI Review Retarget` handles PR edits. When the base branch changes,
its GitHub-hosted job runs only trusted workflow-revision code and
revokes earlier joint and historical Codex approvals, even when reviews are disabled, the
PR is a draft, or a bot retargets it. A fresh eligible review starts only after
invalidation succeeds. Title/body-only edits do not start review or cancel an
existing review. Invalidation has a separate concurrency group that does not
cancel running jobs when another event arrives. GitHub event delivery and job scheduling are asynchronous, so
revocation is not atomic with the base edit.

Changes under `.github`, `.claude`, `.codex`, or `.agents`, and changes to
`AGENTS.md`, `AGENTS.override.md`, `CLAUDE.md`, or `.gitmodules` require human review. Renaming those
files does not bypass this restriction. If the complete changed-file list
cannot be verified, automatic approval is withheld.

Automatic approval is an AI assessment, not proof of correctness. Prompt
injection and missed defects remain possible even with structured output.
Enabling the Actions approval setting applies repository-wide to workflows
with pull-request write permission. The existing credential snapshot inside
the isolated reviewer and exact-string leak filter do not eliminate encoded
credential leaks. Prefer a credential-isolating API proxy for public-repository
review infrastructure. No model process receives the GitHub approval token.

The workflow must be merged into the default branch before these changes take
effect; pull-request-target runs use the default-branch workflow. Validate the
first clean review on a controlled PR and verify the review's commit ID and
`APPROVED` state before relying on it as a merge gate.

## See Also

- [PTO ISA reference](../reference/index.md) — the hardware model the backend targets.
- [Runtime documentation](https://www.pypto.ai/simpler/) — the scheduler that executes compiled programs.
