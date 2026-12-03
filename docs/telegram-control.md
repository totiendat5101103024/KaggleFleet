# Telegram Control Center and Private Dashboard Access

**Updated:** 2026-12-03
**Implementation:** `src/kaggle_fleet/telegram_control.py`, `notifications.py`, `kaggle_runner.py`, `worker.py`

## 1. Overview

KaggleFleet supports two Telegram directions:

1. Outgoing lifecycle notifications via the existing `Notifier.send()` path.
2. Incoming private commands and inline-button callbacks via a background long-polling receiver started by `kfleet serve`.

The Telegram receiver and run worker are separate threads owned by the same `kfleet serve` process. The receiver is read-only; it is not a remote job-control shell.

No Telegram SDK is required; the integration uses the Python standard-library HTTP client.

## 2. Initial setup

Configure the bot with a private one-to-one chat ID:

```bash
kfleet notify telegram --chat-id YOUR_PRIVATE_TELEGRAM_CHAT_ID
kfleet notify test
```

Open the bot's private chat and send `/start`. The configured Telegram destination must be the numeric ID of that private chat. In a private chat, the chat ID and sender ID match.

KaggleFleet ignores groups, channels and other senders. If a webhook is already configured for the bot, the receiver checks `getWebhookInfo` and does not delete or replace the webhook. Outgoing notifications can still work, but long polling will not start until the deployment that owns the webhook removes or migrates it.

## 3. Commands and menu

Use `/start` or `/menu` for the inline-button menu. Commands are registered using Telegram `setMyCommands`.

| Command | Function |
|---|---|
| `/start`, `/menu` | Open the menu |
| `/help` | Show help and safety boundaries |
| `/status` | Service/worker heartbeat and job counts |
| `/runs` | Recent internal and external runs |
| `/quota` | Select an account and read actual Kaggle GPU/TPU quota |
| `/accounts` | Linked account status and quota shortcuts |
| `/logs JOB_ID` | Fetch a bounded log snapshot |
| `/outputs JOB_ID` | List output names/sizes for a completed run |
| `/dashboard` | Open the configured HTTPS Dashboard URL |

Job notifications can include Status and Logs callback buttons, an Outputs button for completed/downloaded jobs, a valid Kaggle notebook URL, and—when configured—a Dashboard HTTPS URL button.

## 4. Authentication and privacy

- Only the configured private chat is authorized. Both Telegram `chat.id` and `from.id` must match the configured chat ID.
- Group chats, channels, and other users are ignored.
- The bot is read-only: it cannot push notebooks, stop/delete kernels, switch accounts, enable/disable members, edit credentials or change settings.
- `/quota` uses the existing `AccountManager.get_actual_quota` path and its five-minute cache. It does not substitute local GPU-hour estimates for Kaggle's actual quota.
- `/logs` is bounded and snapshot-only. Live logs remain in the Dashboard.
- `/outputs` lists output files; exact-version ZIP download remains in the Dashboard.
- `telegram-control.json` persists the update offset and a SHA-256 token fingerprint, not the token itself. Runtime state and lock files are created in the private state directory.
- One process lock per state directory prevents concurrent pollers from consuming the same bot updates.
- If the Telegram channel is removed/reconfigured through Dashboard settings, the receiver follows the current notifier and stops polling with the old token.

## 5. Polling diagnostics and reconnection policy

The polling diagnostics update improves observability without logging token-bearing request URLs.

- HTTP failures include a safe HTTP status and, when available, Telegram's description.
- Network failures include the API method and safe exception/OS details such as exception type and `errno`.
- The bot token is redacted from diagnostic text.
- Retry starts at 3 seconds and doubles after failures, capped at 60 seconds (`3, 6, 12, 24, 48, 60`). A successful polling request resets the delay to 3 seconds.
- A transient update-handling failure is logged without terminating the polling thread.

If logs show HTTP 409 for `getUpdates`, check whether another process or webhook consumer is polling the same bot. Do not start another KaggleFleet service instance against the same state directory. If logs show `ConnectionResetError`, DNS or TLS errors, check the network path; retries can recover transient failures but cannot repair a persistent upstream/network block.

## 6. Outgoing Telegram send retry

The outgoing `sendMessage` path uses bounded retry for transient failures:

- Retryable HTTP codes: `408`, `425`, `429`, `500`, `502`, `503`, `504`.
- Connection-level `URLError` and `OSError` failures are retried.
- Delays are 1 and 2 seconds, giving at most three attempts in one send call.
- Authentication/configuration failures such as HTTP 401 are not retried.
- Error details are sanitized so the bot token is not exposed through the token-bearing API URL.

This local retry is intentionally bounded. The durable notification outbox is responsible for subsequent recovery if all three attempts fail.

## 7. Durable notification outbox

The run lifecycle notification pipeline persists events to:

```text
~/.kaggle_fleet/notification_outbox.json
```

An event is stored before delivery, keyed by job ID and event type. The record tracks the payload, attempts and failed channels. When only one channel fails, retry targets that channel instead of repeatedly sending to channels that already succeeded.

The worker calls `retry_pending_notifications()` at the beginning of each tick, before external discovery and status reconciliation, with a maximum batch size of 200 events per tick. Successfully delivered events are added to the job's `notification_events` receipt list and removed from the outbox.

The outbox improves recovery across temporary outages and service restarts but does not provide exactly-once delivery. If Telegram accepts a message and the response is lost before local success is persisted, a retry can produce a duplicate.

## 8. Optional private Dashboard access

For access from another authorized device, use an approved private
network gateway such as Tailscale Serve in tailnet-only mode.

Keep the Dashboard bound to localhost. Configure the exact approved
hostname using `kfleet serve --allow-host HOSTNAME`. This option is
a Host-header allow-list, not user authentication.

Do not use Tailscale Funnel or expose port 8080 to the public Internet.
Keep deployment-specific hostnames, device names, usernames, local
paths, process IDs and systemd configuration in private operator notes.

See [AGENT_SERVER_SETUP.md](AGENT_SERVER_SETUP.md) for general deployment
guidance.
