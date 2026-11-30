# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `kfleet worker`: a background loop that polls every queued or running job (including ones pushed by
  earlier processes), downloads outputs of finished runs, sends notifications and pushes queued runs.
  One worker per state directory (`worker.lock`), with a heartbeat in `worker.json`. `--once` runs a
  single pass for cron. `kfleet worker status`, `kfleet doctor` and `GET /api/status` report it.
- `kfleet serve` runs the same worker loop unless a separate worker is running (`--no-worker` turns it off).
- A persistent run queue: `kfleet queue add|list|cancel|clear` and `GET/POST/DELETE /api/queue`, with
  `--after` dependencies, `--on-failure stop|continue`, `--priority` and `--attach-outputs`. The
  dispatcher keeps each account under 2 active runs, retries pushes Kaggle turns down for temporary
  reasons with exponential backoff, waits for the quota reset when quota is used up, and never retries a
  push whose outcome is unknown.
- Jobs record `auto_download`, `download_dir` and `queue_item_id`.

### Changed
- `run push` without `--watch` now records whether outputs should be downloaded (`--no-download` to opt
  out), so a running worker downloads them when the run completes.
- `POST /api/runs` no longer starts a per-job watcher thread when a worker is running.

## [0.2.0] - 2026-11-30

### Added
- `--account auto` for `run push` (and `"account_id": "auto"` in `POST /api/runs`, the web panel's
  "Auto-pick best account" option) picks a valid account with a free session slot and the most estimated
  quota left. Jobs record `auto_routed`.
- Preflight checks before every push: a notebook with no code, an account whose sign-in failed, an
  account with 2 active runs, or an exhausted weekly quota blocks the push before Kaggle is contacted.
  Low quota and large saved outputs produce warnings. `--force` (`"force": true`) pushes anyway. The API
  returns `409` with the `preflight` results.
- `--strip-outputs` (and a web panel switch) uploads a copy of the notebook without saved cell outputs.
- Notifications through Telegram, webhooks (Slack, Discord) and local shell commands: `kfleet notify`,
  per-run `--on-complete` / `--on-error`, and credential masking in message text.
- `kfleet report usage` writes per-account quota and job reports as Markdown, HTML, CSV or JSON.

### Changed
- `run push --account <name>` with an unknown account is now an error instead of silently using the
  active account.

## [0.1.2] - 2026-11-22

### Changed
- Metadata-only patch release to rerun the production release and deployment pipeline.

## [0.1.1] - 2026-11-22

### Changed
- Allow renewing credentials in place for invalid Kaggle accounts during login.
- Make PyPI publishing retry-safe so an existing distribution does not fail the release workflow.

## [0.1.0] - 2026-11-21

First public release.

### Added
- Multiple Kaggle accounts on one machine, each in an isolated credential sandbox (per-account `KAGGLE_CONFIG_DIR` and `HOME`).
- Account sign-in through the browser (sandboxed `kaggle auth login`), sign-in with a link and code, API keys, and import from `~/.kaggle`.
- `kfleet account test` checks the identity Kaggle reports, not just that a login works.
- Notebook discovery, staging, and `kernel-metadata.json` generation, with dataset, competition, kernel and model sources.
- Push, status, logs and output download for Kaggle kernels, plus a `--watch` mode.
- Local web panel (`kfleet serve`) with accounts, estimated weekly GPU hours per account, launches, jobs and logs.
- `--json` output on every command, plus `kfleet doctor`, for scripts and AI agents. See `AGENTS.md`.
- Cross-process file locking for the state files, so the CLI and the web panel can run at the same time.
- Web panel protection against cross-site requests and DNS rebinding.
- Published on PyPI as `kaggle-fleet` (`pipx install kaggle-fleet`), with a tag-driven release workflow using PyPI Trusted Publishing.
