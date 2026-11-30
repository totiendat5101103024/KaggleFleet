# REST API

`kfleet serve` exposes the JSON API that the web panel uses. It is meant for the panel and for local
scripts. For automation, the CLI with `--json` is usually simpler (see [`AGENTS.md`](../AGENTS.md)).

**Access rules.** Requests must arrive with a `Host` header naming the server (`127.0.0.1`, `localhost`,
`::1`, the bind address, or a name added with `--allow-host`). Requests that carry an `Origin` header must be
same-origin. `POST` bodies must be `Content-Type: application/json`. There is no CORS support and no
authentication, so keep the server on loopback.

Responses are JSON. Errors look like `{"error": "..."}` with a 4xx or 5xx status.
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
| GET | `/api/runs/:id/logs` | | Kernel logs |
| POST | `/api/runs/:id/download` | `{output_path?}` | Download outputs (defaults to `<outputs dir>/<slug>`) |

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
  "slug": "optional"
}
```

It returns `201 {"success": true, "job": {...}}`. The background worker (in `kfleet serve`, or a separate
`kfleet worker`) then polls the run and, if `auto_download` is set, downloads its outputs. If Kaggle rejects the push, the job comes back with
`"status": "ERROR"` and an `error_message`.

`"account_id": "auto"` lets the server pick the account: valid, fewer than 2 active runs, and the most
estimated quota left. The job then has `"auto_routed": true`.

Preflight checks run before anything is pushed. If one fails, the response is
`409 {"error": "...", "preflight": [{"level": "error", "code": "no_code", "message": "..."}]}` and no
quota is used. The codes are `notebook_invalid`, `no_code`, `account_invalid`, `account_busy`,
`quota_exhausted`, plus the warnings `quota_low` and `large_outputs`. Send `"force": true` to push anyway.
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

`POST /api/queue` takes the same body as `POST /api/runs` plus:

```jsonc
{
  "notebook": "02_train.ipynb",
  "account_id": "auto",
  "depends_on": ["q_20261130_101200_nb-00-data-p_3f2a"],   // queue item ids or job ids / slugs
  "on_failure": "stop",          // or "continue"
  "priority": 0,
  "attach_outputs": true         // attach dependencies' outputs; runs on their account
}
```

It returns `201 {"success": true, "item": {...}}`. Notebook preflight failures return `409` with
`preflight`, an unknown notebook `404`, and an unknown account or dependency `400`.
