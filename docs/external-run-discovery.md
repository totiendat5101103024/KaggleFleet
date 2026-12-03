# External Kaggle Run Discovery and Offline Recovery

**Updated:** 2026-12-03
**Implementation:** `src/kaggle_fleet/external_runs.py`, `worker.py`, `kaggle_runner.py`, `storage.py`

## 1. Purpose

KaggleFleet can track two run origins in one Dashboard history:

- `kagglefleet`: submitted through KaggleFleet.
- `external`: started directly on Kaggle.com by an enabled, valid account already linked to KaggleFleet.

External runs are persisted as normal `JobRecord` objects with `run_origin="external"` and an `external_run_key`. The external record identity is based on account ID, kernel reference and normalized Kaggle `lastRunTime`.

## 2. Account isolation and scan loop

The discovery worker queries each account through that account's own `AccountManager.run_kaggle()` credential context. It does not borrow another member's Kaggle credentials.

- Default interval: 120 seconds.
- Runs from `kfleet serve` when the embedded worker is enabled, and from `kfleet worker`.
- Uses Kaggle's owned-kernel listing sorted by run date in CSV mode.
- Page size is at most 200; the updated scanner follows pages up to a defensive 1000-page ceiling.
- A repeated page fingerprint is treated as a pagination error instead of looping indefinitely.
- Only rows whose kernel owner matches the linked account's username are considered.

Illustrative CLI query shape:

```bash
kaggle kernels list --mine --page 1 --page-size 200 --sort-by dateRun --csv
```

The implementation increments `--page` while rows continue to fill the page. Kaggle's list endpoint reports each kernel's latest run, not an immutable list of every execution event.

## 3. Discovery checkpoint

Private runtime checkpoint:

```text
~/.kaggle_fleet/external_discovery.json
```

The per-account map stores the last observed run timestamp for each kernel reference. The offline-sync update also stores:

```text
_last_successful_scan_at
```

This watermark is advanced only after a successful account listing/processing pass. Accounts with an empty kernel list still receive a watermark after a successful scan.

## 4. Offline catch-up behavior

On a later scan, if a kernel reference was not present in the prior account checkpoint and its latest run timestamp is after the previous successful-scan watermark (with the internal-run match tolerance), KaggleFleet imports it as a recovery candidate. This catch-up path is not limited to the 12-hour first-install bootstrap window, so a laptop that remained off for more than 12 hours can still recover newly observed kernels, subject to Kaggle's available latest-run data.

### Legacy checkpoint migration

For a checkpoint that predates watermarks, the scanner derives a conservative prior-scan lower bound from the newest valid `lastRunTime` already persisted for that account. After a successful scan, it writes the new watermark. This is a migration heuristic based on the old checkpoint contents, not an exact timestamp of the previous machine scan.

### First-install bootstrap

When an account has no previous checkpoint, KaggleFleet avoids importing all historical kernels:

- only recent runs inside the 12-hour bootstrap window are considered;
- Kaggle status must resolve to a recognized active or terminal status before import;
- at most 25 status checks per account are attempted per scan;
- pending candidates are persisted and retried on later scans;
- candidates are not discarded solely because the host stayed offline or the status endpoint remained temporarily unavailable beyond 12 hours;
- deferred and temporarily unresolved candidates are rotated so repeated failures do not starve later candidates.

## 5. Import and lifecycle behavior

The external importer creates a stable job ID derived from the account ID, kernel reference and normalized run timestamp. Repeated scans of the same latest run do not create duplicate records.

- Initial notification: `EXTERNAL_RUN_DETECTED`.
- Later observed transitions: `KAGGLE_QUEUED`, `RUNNING`, `COMPLETE`, `ERROR`, `CANCELLED` as applicable.
- External runs do not emit `PUSHED`, because KaggleFleet did not perform the push.
- The worker reconciles external jobs even before `started_at` is known.
- Imported jobs are visible through the existing `/api/runs` endpoint and Dashboard run history.

## 6. Notification delivery recovery

Lifecycle notifications use the durable notification outbox implemented in `KaggleRunner` and `StorageEngine`.

- Outbox file: `~/.kaggle_fleet/notification_outbox.json`.
- Each event is persisted before send attempts.
- Event identity is derived from the job ID and event type.
- Failed channel state and attempt count are stored for later retries.
- A notification lock serializes delivery attempts for one event across processes.
- The worker retries pending events before scanning and reconciling more jobs, up to 200 entries per tick.
- Successfully delivered channels are not needlessly repeated when another channel is still failing.
- After successful delivery, the event is recorded in the job's `notification_events` list and removed from the outbox.

The delivery model is at-least-once oriented, not exactly-once. A duplicate can occur if the remote service accepted the message but its response was lost before the local outbox receipt was committed.

## 7. External monitoring and output safeguards

External jobs do not have a KaggleFleet push acknowledgement and therefore use the account-isolated Kaggle CLI status/log/output path rather than the internal MCP exact-version path.

- Status, logs, output listing and individual ZIP operations verify `lastRunTime` before and after requests.
- If a new run supersedes the requested run during an operation, the old record is marked uncertain and the response/download is discarded.
- Live logs use `kaggle kernels logs OWNER/SLUG --follow` with repeated latest-run identity checks during streaming.
- Automatic/bulk output downloads are disabled for external jobs.
- Individual output ZIPs are available only while that external run remains the latest run for the kernel.
- Stop/delete is refused for external runs because the existing Kaggle CLI stop path is destructive to the kernel and its history. The owner stops the external run on Kaggle.com.

## 8. Limits and interpretation

1. Kaggle exposes the latest run timestamp per kernel, not a complete run-event history. Multiple external launches of the same kernel between two scans may collapse to the latest one.
2. The listing scanner is bounded to 1000 pages of up to 200 rows per page. This is a defensive ceiling, not unlimited history coverage.
3. First-install bootstrap intentionally imports only recent history; the 12-hour window applies to first-seen legacy history, not to the post-watermark catch-up path.
4. The internal/external origin-correlation window is a five-minute heuristic. Close independent launches of the same kernel can be ambiguous.
5. External run history remains visible after supersession, but latest-run-only logs and outputs are refused for the old record.
6. Offline recovery depends on Kaggle still exposing the kernel in its owned-kernel listing and the latest timestamp/status being queryable after the host returns.

## 9. Local validation recorded on 2026-12-03

| Check | Result |
|---|---:|
| Focused external/worker/notification/Telegram integration group | **176 passed** |
| Full suite after offline-sync patch | **605 passed, 27 subtests passed** |
| Notification regression group after Ruff correction | **95 passed** |
| Python `compileall` | Passed |
| `ruff check src tests` | All checks passed |
| `git diff --check` | Passed |

The 605-test full suite was run before the later Telegram polling-diagnostics and send-retry patches. Those later changes were covered by separate Telegram-focused test runs (25 passed and 60 passed respectively); the full suite was not rerun after those last Telegram-only changes in this record.
