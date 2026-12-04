# REST API

`kfleet serve` exposes the JSON API that the web panel uses. It is meant for the panel and for local
scripts. For automation, the CLI with `--json` is usually simpler (see [`AGENTS.md`](../AGENTS.md)).

**Access rules.** Requests must arrive with a `Host` header naming the server (`127.0.0.1`, `localhost`,
`::1`, the bind address, or a name added with `--allow-host`). Requests that carry an `Origin` header must be
same-origin. `POST` bodies must be `Content-Type: application/json`. There is no CORS support and no
authentication, so keep the server on loopback.

Responses are JSON, except the live log stream (`text/event-stream`) and `format=html` reports. Errors look like `{"error": "..."}` with a 4xx or 5xx status.
Account objects never include credentials: `credentials` is always `{}`.

## Status

| Method | Path | Description |
|---|---|---|
| GET | `/api/status` | Version, Kaggle CLI info, active account, counts, notebook/output/staging dirs, and `worker` (`running`, `pid`, `owner`, `heartbeat_at`, `heartbeat_age_seconds`, `stale`, `last_tick`) |

## Accounts

| Method | Path | Body | Description |
|---|---|---|---|
| GET | `/api/accounts` | | All accounts with `usage` (`gpu_hours`, `tpu_hours`, `active_jobs`) for the current quota week, plus `quota_window_start`, `quota_reset_at` and `quota_resets_in_seconds` |
| POST | `/api/accounts` | `{username, api_key, label?, make_active?, notes?}` | Add an API-key account |
| POST | `/api/accounts/import` | | Import `~/.kaggle/kaggle.json` / `credentials.json` |
| POST | `/api/accounts/login` | `{label?, make_active?}` | Browser sign-in on the server machine (blocks until done) |
| POST | `/api/accounts/login/start` | `{label?, make_active?}` | Start a link sign-in. Returns `{session, url}`. |
| POST | `/api/accounts/login/finish` | `{session, code}` | Finish it with the code Kaggle shows |
| POST | `/api/accounts/login/cancel` | `{session}` | Abandon a link sign-in |
| GET | `/api/accounts/:id` | | One account (`:id` may be the username) |
| DELETE | `/api/accounts/:id` | | Remove the account's local sandbox |
| POST | `/api/accounts/:id/switch` | | Make it the active account |
| POST | `/api/accounts/:id/test` | | Check that the credentials authenticate as this account |

## Notebooks

| Method | Path | Description |
|---|---|---|
| GET | `/api/notebooks` | Discovered notebooks (`?path=DIR` to scan another directory) |
| GET | `/api/notebooks/:name` | Metadata plus a preview of the first 5 cells |

## Confirmed Save & Run All

The Experiment Controller uses a two-step flow. `POST /api/runs` is disabled (410); it cannot be used to bypass the confirmation boundary.

| Method | Path | Body | Description |
|---|---|---|---|
| POST | `/api/preflight` | Notebook and run options | Read-only checks and a short-lived, single-use confirmation token; no job is submitted |
| GET | `/api/confirmations` | | Confirmation records with tokens redacted |
| GET | `/api/confirmations/:id` | | One confirmation with its token redacted |
| GET | `/api/confirmations/recovery-required` | | Ambiguous submissions and orphaned reservations requiring operator review; tokens are redacted |
| POST | `/api/confirmations/:id/confirm` | `{"token": "..."}` | Consume the confirmation and submit once |
| POST | `/api/confirmations/:id/cancel` | `{}` | Cancel an unconsumed pending confirmation |
| POST | `/api/confirmations/:id/reconcile` | See below | Manually resolve an ambiguous outcome; this never submits a run |

The `/api/preflight` body uses the `RunOptions` fields: `notebook`, `account_id`,
`title`, optional `slug`, `accelerator`, accelerator/network flags, source lists,
`params`, and optional `version_label`. `title` names the Kaggle kernel;
`slug` is normally generated from it. `version_label` is a KaggleFleet-local
display label of at most 50 characters. It is persisted with the Job and shown
in Jobs/notifications, but it is not sent to Kaggle and does not set Kaggle.com's
official Version Name. See [Version Labels](version-labels.md).

**Visibility warning:** Save & Run All submissions created through KaggleFleet
are configured as Public on Kaggle. Do not submit credentials, API keys, private
datasets, confidential code or sensitive outputs.


A `202` response from `confirm` means the result is uncertain. Do not retry. Inspect the exact kernel's Kaggle version history. If no run was created, the operator can send:

```json
{
  "resolution": "not_submitted",
  "acknowledgement": "I_VERIFIED_NO_RUN_ON_KAGGLE",
  "note": "Checked the exact kernel version history; no matching run exists."
}
```

If a run exists, it can be attached to the local UNKNOWN job only after the operator inspects that exact kernel and version and submits:

```json
{
  "resolution": "submitted",
  "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
  "remote_version_id": "123456789",
  "observed_status": "RUNNING",
  "note": "Checked this exact kernel version page in Kaggle UI; it is running."
}
```

`remote_version_id` must be the numeric Kaggle version ID. `observed_status` must be `SUBMITTED`, `QUEUED`, `RUNNING`, `COMPLETE`, `ERROR` or `CANCELLED`. The local job must be linked to the same confirmation, account, notebook and kernel. A different version cannot later be attached to that job. Repeated attestation may update the observed state for the same version while the job is non-terminal; terminal states cannot be moved backwards.

This submitted resolution is an operator attestation, not an automated Kaggle verification. Because the current CLI status, logs, output and delete commands address the latest kernel version rather than a pinned version, those operations remain disabled for operator-attested jobs. The exact version ID and evidence note are retained in the confirmation history. An orphaned confirmation without a local job record cannot be resolved as submitted; keep its target blocked and investigate/restore local job storage.

## Runs

| Method | Path | Body / query | Description |
|---|---|---|---|
| GET | `/api/runs` | `?limit=50&account=<id>` | Internal and discovered external jobs, newest first |
| POST | `/api/runs` | | Disabled (410); use the confirmed Save & Run All flow above |
| GET | `/api/runs/:id` | `?refresh=1` | One job. Submitted, queued or running jobs are refreshed from Kaggle automatically. |
| GET | `/api/runs/:id/logs` | | Kernel logs: raw `logs`, plain `text` and parsed `progress` |
| GET | `/api/runs/:id/logs/stream` | | Live logs as Server-Sent Events (see below) |
| GET | `/api/runs/:id/monitor` | | Poll through the injected status provider and return an uncertainty-aware snapshot |
| GET | `/api/runs/:id/outputs` | Internal: `?version=<positive integer>`; external: omit `version` | List files for the exact internal version or the guarded latest external run |
| POST | `/api/runs/:id/download-zip` | `{"zip": "metrics.zip", "destination": "...", "version"?, "overwrite"?}` | Download one selected ZIP; never extracts it or downloads checkpoints |
| POST | `/api/runs/:id/download` | `{output_path?}` | Disabled (410); use `/outputs` then `/download-zip` |
| POST | `/api/runs/:id/stop` | `{confirm: true, save_outputs?}` | Stop an internal run by **deleting its kernel** on Kaggle; external runs return `409` |
| GET | `/api/runs/:id/files` | `?path=rel/path` | Without `path`: the downloaded files. With it: a preview |
| GET | `/api/runs/:id/report` | `?format=json\|md\|html` | Run report (`html` is a standalone page) |

**Monitor and ZIP outputs.** `GET /api/runs/:id/monitor` uses the injected monitor provider. The normal
server remains CLI-backed unless a programmatic caller supplies an account-routed provider. Internal runs
require a positive exact version (recorded by push acknowledgement or explicitly selected for outputs).
Discovered external runs use their `lastRunTime` identity and the account-isolated CLI's latest-run
output listing; omit `version` for them. `GET /api/runs` includes `run_origin` (`kagglefleet` or `external`)
and, for external jobs, `external_run_key`. `POST /api/runs/:id/download-zip` downloads one chosen `.zip`
without extracting it and refuses silent overwrite. `POST /api/runs/:id/download` returns `410` so the
REST API cannot trigger a bulk output fetch. This does not disable the existing CLI/queue auto-download
behavior for eligible internal runs.

**Stopping a run.** Kaggle has no public cancel call, so `POST /api/runs/:id/stop` deletes an internal
run's kernel on Kaggle, with its earlier versions and their outputs. The body must contain `"confirm": true`
(otherwise `400`). Output Kaggle still has for the kernel is downloaded first unless
`"save_outputs": false`. External runs return `409` and are never deleted by KaggleFleet; the member stops
them directly on Kaggle.com. For an internal run, the reply is `{"success": true, "stopped", "job",
"kernel_deleted", "saved_outputs", "warnings", "cancelled_chunks"}`. `stopped` is `false`, and nothing
is deleted, when the run had already ended on Kaggle. A job that is not `QUEUED`/`RUNNING` gives `400`,
and a delete Kaggle refuses gives `502` with the job unchanged.

`GET /api/runs` adds `progress` to queued and running jobs, parsed from the stored log snippet (no Kaggle
call): `{"kind": "epoch", "current": 3, "total": 10, "percent": 30.0, "metrics": {"loss": 0.41}}`, or
`null`. `kind` is `epoch`, `step` or `percent`.

**Live logs.** `GET /api/runs/:id/logs/stream` is a `text/event-stream` for internal jobs. Every 15 seconds
the server fetches the log from Kaggle and sends `log` (`{"append": "new text"}`, or `{"reset": "full text"}`
when the log no longer starts with what was sent), `status` (`{"status": "RUNNING"}`) and `progress`
events. It ends with `end` (`{"reason": "finished" | "timeout" | "error", "status": ...}`) when the run
finishes or after 30 minutes. At most 4 streams can be open at once (`429` otherwise). External-run logs
are snapshot refreshes only; the latest-run timestamp is verified before and after each request.

**Files.** Only outputs inside the server's outputs directory are served (`403` otherwise). Paths with
`..`, absolute paths and symbolic links are refused with `403`. A preview is `{"kind": "text", "text",
"truncated"}` (first 64 KB), `{"kind": "table", "columns", "rows", "truncated"}` (first 50 rows),
`{"kind": "image", "data_uri"}` (up to 4 MB) or `{"kind": "binary", "note"}`.

**Reports.** `format=html` returns the self-contained HTML page with
`Content-Security-Policy: default-src 'none'; img-src data:; style-src 'unsafe-inline'; sandbox`, so the
page cannot run scripts. `json` returns `{"report": {...}}` and `md` also has `rendered`.

Direct submission through `POST /api/runs` is intentionally disabled so a caller cannot skip the
Preflight → Review → Confirm boundary. The endpoint returns `410` with the confirmation workflow path.
Queued runs continue to use the separate `/api/queue` API below.

## Queue

Queued runs are pushed by the background worker when their dependencies have finished and their account
has a free session. See the README's "Queue and background worker" section for the rules.

| Method | Path | Body / query | Description |
|---|---|---|---|
| GET | `/api/queue` | `?all=1` | Pending items (all items with `all=1`), `counts` per state, and `worker` status |
| POST | `/api/queue` | see below | Queue a run. Nothing is pushed yet. |
| DELETE | `/api/queue` | `?pending=1` | Remove finished items; with `pending=1` also cancel pending ones |
| GET | `/api/queue/:id` | | One item |
| DELETE | `/api/queue/:id` | | Cancel a `PENDING` item (`409` if it was already pushed) |
| POST | `/api/queue/:id/priority` | `{"priority": 3}` | Change a `PENDING` item's priority (`400` otherwise) |

`POST /api/queue` accepts the standard run options plus queue-specific fields:

```jsonc
{
  "notebook": "02_train.ipynb",
  "account_id": "auto",
  "depends_on": ["q_20261130_101200_nb-00-data-p_3f2a"],   // queue item ids or job ids / slugs
  "on_failure": "stop",          // or "continue"
  "priority": 0,
  "attach_outputs": true,        // attach dependencies' outputs; runs on their account
  "bridge_outputs": false,       // allow another account: copy outputs there as a private dataset
  "params": {"lr": 0.0003},
  "max_chains": 3,               // chunks for a run longer than 12 h
  "stop_file": "DONE"
}
```

It returns `201 {"success": true, "item": {...}}`. Notebook preflight failures return `409` with
`preflight`, an unknown notebook `404`, and an unknown account or dependency `400`.

## Sweeps

| Method | Path | Body | Description |
|---|---|---|---|
| POST | `/api/sweeps` | see below | Queue one run per combination of `grid` values |
| GET | `/api/sweeps/:id` | | The sweep's queue items |

```jsonc
{
  "notebook": "train.ipynb",
  "account_id": "auto",
  "grid": {"lr": [0.0001, 0.0003], "seed": [1, 2]},
  "params": {"epochs": 10},      // shared by every run
  "max_runs": 16,                // refuse larger grids
  "dry_run": false               // true: return the plan, queue nothing (200)
}
```

Any other `POST /api/queue` field is also accepted. Each run gets its own kernel slug (for example
`nb-train-lr-0-0001-seed-1`). The response is `201 {"success": true, "sweep_id": "sw_...", "count": 4,
"runs": [{"item_id", "slug", "params"}]}`.

## Pipelines

| Method | Path | Body | Description |
|---|---|---|---|
| GET | `/api/pipelines` | | Pipeline runs, newest first |
| POST | `/api/pipelines` | `{"definition": {...}, "validate_only": false}` | Validate, then queue every stage |
| GET | `/api/pipelines/:id` | | Overall `state` and `stages_detail` |
| DELETE | `/api/pipelines/:id` | | Cancel the stages that have not started |

`definition` is the content of a `fleet.json` file (see the README). Notebook paths are resolved against
the server's notebooks directory. An invalid definition returns `400 {"error", "errors": [...]}` and
queues nothing.

## Reports

| Method | Path | Query | Description |
|---|---|---|---|
| GET | `/api/reports/usage` | `?since=week` | The `kfleet report usage` data |
| GET | `/api/reports/compare` | `?jobs=id1,id2[&format=html]` | Compare two or more runs |

## Watchdog

| Method | Path | Body | Description |
|---|---|---|---|
| GET | `/api/watchdog` | | Settings, last sign-in check per account, next digest time |
| POST | `/api/watchdog/check` | `{"account_id"?}` | Check sign-ins now (one read-only Kaggle call per account) |
| POST | `/api/watchdog/config` | `{"auth_check_hours"?, "digest_hours_before_reset"?}` | Change settings (`0` = off) |

Check results are `{"account_id", "username", "result": "valid" | "invalid" | "unknown", "message",
"previous_status", "status", "alerted"}`. `unknown` means Kaggle could not be asked (network error, rate
limit); it never changes the account's status.
| POST | `/api/watchdog/digest` | `{"send": false}` | The quota digest; `send: true` sends it now (`409` without a channel) |

## Notifications

| Method | Path | Body | Description |
|---|---|---|---|
| GET | `/api/notifications` | | Channels with secrets masked, `events`, `available_events`, `command_allowed` |
| POST | `/api/notifications/telegram` | `{"bot_token", "chat_id"}` | Set the Telegram channel |
| POST | `/api/notifications/webhook` | `{"url"}` | Set the webhook channel |
| POST | `/api/notifications/command` | `{"run"}` | Set the shell-command channel (`403` unless the server is bound to loopback) |
| POST | `/api/notifications/events` | `{"events": ["QUEUE_ADDED", "PUSHED", "SUBMISSION_UNKNOWN", "KAGGLE_QUEUED", "RUNNING", ...]}` | Choose the events that notify |
| POST | `/api/notifications/test` | | Send a test message; `{"success", "results"}` |
| DELETE | `/api/notifications/:channel` | | Remove `telegram`, `webhook` or `command` |

Every change returns the masked settings. Bot tokens and webhook URLs are never returned.

## Datasets

| Method | Path | Body / query | Description |
|---|---|---|---|
| POST | `/api/datasets/sync` | `{"path", "account_id"?, "slug"?, "title"?, "message"?}` | Upload a folder on the server as a private dataset (or a new version); waits until Kaggle has processed it |
| GET | `/api/datasets/status` | `?ref=owner/slug&account_id=` | Whether the dataset exists and its status |

## Accounts (editing)

`POST /api/accounts/:id/update` with `{"label"?, "quota_notes"?, "notes"?}` changes those fields. A number
of hours in `quota_notes` sets the account's weekly GPU quota estimate.
