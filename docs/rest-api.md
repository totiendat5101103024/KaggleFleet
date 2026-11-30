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

## Runs

| Method | Path | Body / query | Description |
|---|---|---|---|
| GET | `/api/runs` | `?limit=50&account=<id>` | Jobs, newest first |
| POST | `/api/runs` | see below | Stage and push a notebook, then watch it in the background |
| GET | `/api/runs/:id` | `?refresh=1` | One job. Queued or running jobs are refreshed from Kaggle automatically. |
| GET | `/api/runs/:id/logs` | | Kernel logs: raw `logs`, plain `text` and parsed `progress` |
| GET | `/api/runs/:id/logs/stream` | | Live logs as Server-Sent Events (see below) |
| POST | `/api/runs/:id/download` | `{output_path?}` | Download outputs (defaults to `<outputs dir>/<slug>`) |
| POST | `/api/runs/:id/stop` | `{confirm: true, save_outputs?}` | Stop a queued/running run by **deleting its kernel** on Kaggle (see below) |
| GET | `/api/runs/:id/files` | `?path=rel/path` | Without `path`: the downloaded files. With it: a preview |
| GET | `/api/runs/:id/report` | `?format=json\|md\|html` | Run report (`html` is a standalone page) |

**Stopping a run.** Kaggle has no public cancel call, so `POST /api/runs/:id/stop` deletes the kernel on
Kaggle, with its earlier versions and their outputs. The body must contain `"confirm": true` (otherwise
`400`). Output Kaggle still has for the kernel is downloaded first unless `"save_outputs": false`. The
reply is `{"success": true, "stopped", "job", "kernel_deleted", "saved_outputs", "warnings",
"cancelled_chunks"}`. `stopped` is `false`, and nothing is deleted, when the run had already ended on
Kaggle. A job that is not `QUEUED`/`RUNNING` gives `400`, and a delete Kaggle refuses gives `502` with the
job unchanged.

`GET /api/runs` adds `progress` to queued and running jobs, parsed from the stored log snippet (no Kaggle
call): `{"kind": "epoch", "current": 3, "total": 10, "percent": 30.0, "metrics": {"loss": 0.41}}`, or
`null`. `kind` is `epoch`, `step` or `percent`.

**Live logs.** `GET /api/runs/:id/logs/stream` is a `text/event-stream`. Every 15 seconds the server
fetches the log from Kaggle and sends `log` (`{"append": "new text"}`, or `{"reset": "full text"}` when the
log no longer starts with what was sent), `status` (`{"status": "RUNNING"}`) and `progress` events. It
ends with `end` (`{"reason": "finished" | "timeout" | "error", "status": ...}`) when the run finishes or
after 30 minutes. At most 4 streams can be open at once (`429` otherwise).

**Files.** Only outputs inside the server's outputs directory are served (`403` otherwise). Paths with
`..`, absolute paths and symbolic links are refused with `403`. A preview is `{"kind": "text", "text",
"truncated"}` (first 64 KB), `{"kind": "table", "columns", "rows", "truncated"}` (first 50 rows),
`{"kind": "image", "data_uri"}` (up to 4 MB) or `{"kind": "binary", "note"}`.

**Reports.** `format=html` returns the self-contained HTML page with
`Content-Security-Policy: default-src 'none'; img-src data:; style-src 'unsafe-inline'; sandbox`, so the
page cannot run scripts. `json` returns `{"report": {...}}` and `md` also has `rendered`.

`POST /api/runs` body:

```jsonc
{
  "notebook": "02_train.ipynb",
  "account_id": "bob",          // or "auto"
  "strip_outputs": false,
  "force": false,
  "accelerator": "NvidiaTeslaT4",
  "enable_gpu": true,
  "enable_internet": true,
  "auto_download": true,
  "max_runtime_hours": 4,
  "dataset_sources": ["bob/preprocessed-data"],
  "title": "optional",
  "slug": "optional",
  "params": {"lr": 0.0003, "seed": 1},   // notebook variables injected into the uploaded copy
  "max_chains": 1,                        // >1: queue the next chunk (needs a worker)
  "stop_file": "DONE"                     // with max_chains: stop early once a chunk writes it
}
```

With `max_chains` above 1, the response also has `next_chunk`, the queue item id of chunk 2.

`params` may also be a list of `"NAME=VALUE"` strings, parsed like `--param` (`["lr=3e-4"]` gives the
number `0.0003`). `"local_data": ["/path/to/folder"]` uploads each folder as a private dataset of the run's
account and attaches it, after preflight passes (like `run push --local-data`); the response then has
`datasets`. `"bridge_outputs": true` on `/api/queue` implies `attach_outputs`, as `--bridge` does.

It returns `201 {"success": true, "job": {...}}`. The background worker (in `kfleet serve`, or a separate
`kfleet worker`) then polls the run and, if `auto_download` is set, downloads its outputs. If Kaggle rejects the push, the job comes back with
`"status": "ERROR"` and an `error_message`.

`"account_id": "auto"` lets the server pick the account: valid, fewer than 2 active runs, and the most
estimated quota left. The job then has `"auto_routed": true`.

Preflight checks run before anything is pushed. If one fails, the response is
`409 {"error": "...", "preflight": [{"level": "error", "code": "no_code", "message": "..."}]}` and no
quota is used. The codes are `notebook_invalid`, `no_code`, `account_invalid`, `account_busy`,
`quota_exhausted`, `params_invalid`, plus the warnings `quota_low` and `large_outputs`. Send `"force": true` to push anyway.
Warnings and forced checks are returned in `job.preflight_warnings`.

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

`POST /api/queue` takes the same body as `POST /api/runs` plus:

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
| POST | `/api/notifications/events` | `{"events": ["COMPLETE", ...]}` | Choose the events that notify |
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
