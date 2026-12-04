# Telegram Control Center and Private Dashboard Access

**Updated:** 2026-12-03
**Implementation:** `src/kaggle_fleet/telegram_control.py`, `notifications.py`, `kaggle_runner.py`, `worker.py`

## 1. Overview

KaggleFleet supports two Telegram directions:

1. Outgoing lifecycle notifications via the existing `Notifier.send()` path.
2. Incoming private commands and inline-button callbacks via a background long-polling receiver started by `kfleet serve`.

The Telegram receiver and run worker are separate threads owned by the same `kfleet serve` process. The receiver is read-only; it is not a remote job-control shell.

Job-linked lifecycle messages include a Kaggle version only when confirmed, plus
the optional KaggleFleet Version Label. The same version context is included in
the generic webhook payload used for Discord-compatible webhooks. The label is
local KaggleFleet metadata, not Kaggle.com's official Version Name; see
[Job Version Labels](version-labels.md).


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

## 8. Optional private Dashboard access through Tailscale

KaggleFleet only sends a Dashboard URL to Telegram when
`KAGGLE_FLEET_DASHBOARD_URL` contains a valid HTTPS URL. Do not use `localhost`
or `127.0.0.1` for a phone link.

For private mobile access, an operator can use **Tailscale Serve** to proxy HTTPS
to the loopback Dashboard:

```bash
sudo tailscale serve --bg http://127.0.0.1:8080
sudo tailscale serve status
```

Keep the service tailnet-only. Do not use Tailscale Funnel, public port
forwarding, or an unauthenticated public reverse proxy. The Dashboard has no
built-in authentication; `--allow-host` validates the Host header but is not
an authentication mechanism.

Set the URL and allow-list to the operator's own MagicDNS hostname. For example,
replace `your-device.your-tailnet.ts.net` with the actual hostname assigned by
the operator's tailnet:

```ini
[Service]
Environment="KAGGLE_FLEET_DASHBOARD_URL=https://your-device.your-tailnet.ts.net"
```

Start KaggleFleet with the matching `--allow-host` value, while retaining the
member's existing service options:

```bash
kfleet serve --allow-host your-device.your-tailnet.ts.net
```

Verify the approved Host header locally:

```bash
curl -sS -i \\
  -H 'Host: your-device.your-tailnet.ts.net' \\
  http://127.0.0.1:8080/api/status
```

The server machine, Tailscale daemon, Serve mapping and KaggleFleet service must
remain online for the phone to reach the Dashboard. A service restart reloads
the Telegram receiver, worker and Dashboard URL environment. Before restarting,
check for active or queued runs. Do not start a second worker for the same state
directory.

### Dashboard troubleshooting

| Symptom | Check |
|---|---|
| Telegram notification has no Dashboard button | Confirm `KAGGLE_FLEET_DASHBOARD_URL` is configured and uses HTTPS |
| Dashboard opens but says `Server unreachable` | Confirm `--allow-host` matches the hostname and the Host-header probe returns HTTP 200 |
| Phone cannot connect | Confirm the phone and server are on the same tailnet, Serve is active, and the local Dashboard returns HTTP 200 |
| Dashboard is offline when the server is off | Expected: Serve proxies to a local service, so the server and KaggleFleet must be running |

## 9. Useful operational checks

```bash
# Telegram receiver and worker are threads inside the same service process
systemctl --user is-active kagglefleet.service
systemctl --user show --no-pager kagglefleet.service -p MainPID -p ExecStart

# Tailnet device list and private Serve mapping
tailscale status
sudo tailscale serve status

# Check local Dashboard API through the operator's approved Tailscale Host header
curl -sS -i \\
  -H 'Host: your-device.your-tailnet.ts.net' \\
  http://127.0.0.1:8080/api/status | head -n 15
```

A service restart reloads the Telegram receiver, worker and Dashboard URL environment. Before restarting, check for active or queued runs. Do not start a second worker for the same state directory.

## 10. Deployment validation checklist

Validate each channel separately; a successful Dashboard response does not prove
that Telegram polling or webhook delivery is available.

- `systemctl --user is-active kagglefleet.service` reports `active`.
- `curl http://127.0.0.1:8080/api/status` returns HTTP 200 locally.
- `kfleet notify test` reports the expected result for each configured channel.
- A new test Job emits the expected lifecycle events and includes only a confirmed
  Kaggle version number plus its optional KaggleFleet Version Label.
- Telegram polling diagnostics are checked independently from outgoing
  `sendMessage` delivery; temporary network failures do not prove that webhook
  delivery failed.
