"""Discover runs started directly on Kaggle by linked KaggleFleet accounts.

Discovery uses only the official Kaggle CLI with each account's isolated
credential environment. It records one latest-run key per owned kernel and
imports a run only when its last-run timestamp changes. Per-account scan
watermarks let a later scan distinguish new kernels created during a host
offline window from old history. The first scan still seeds old history and
imports only recent runs confirmed by Kaggle, avoiding a flood of notifications
on first installation.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from .models import JobRecord, JobStatus, SourceMode, utc_now_iso

_DISCOVERY_STATE_NAME = "external_discovery.json"
_DISCOVERY_SCHEMA_VERSION = 1
_KERNEL_REF_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}/[a-z0-9][a-z0-9-]{1,49}$")
_HEADER_NORMALIZER = re.compile(r"[^a-z0-9]")
_BOOTSTRAP_WINDOW = timedelta(hours=12)
# Kaggle timestamps and the worker's first status observation are not
# guaranteed to be identical. This small window correlates known Fleet pushes
# without suppressing later runs started independently on Kaggle.
_INTERNAL_RUN_MATCH_WINDOW = timedelta(minutes=5)


def normalize_last_run_time(value: Any) -> str | None:
    """Normalize Kaggle's lastRunTime field to a stable UTC ISO timestamp."""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        # Some Kaggle CLI releases print a space-separated timestamp.
        for pattern in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
            try:
                parsed = datetime.strptime(raw, pattern)
                break
            except ValueError:
                parsed = None
        if parsed is None:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def _timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_kernel_list_csv(raw: str) -> list[dict[str, str]]:
    """Parse `kaggle kernels list --csv` across harmless CLI banner lines."""
    if not isinstance(raw, str) or not raw.strip():
        # Kaggle CLI versions may print no rows and no header for an empty
        # account. An empty listing is a valid discovery result.
        return []
    lines = raw.splitlines()
    header_index: int | None = None
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            fields = next(csv.reader([line]))
        except (csv.Error, StopIteration):
            continue
        headers = {_HEADER_NORMALIZER.sub("", field.lower()) for field in fields}
        if "ref" in headers and headers.intersection({"lastruntime", "lastrun"}):
            header_index = index
            break
    if header_index is None:
        raise ValueError("Kaggle kernel listing is missing ref/lastRunTime CSV columns.")

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_index:])))
    field_map = {
        _HEADER_NORMALIZER.sub("", name.lower()): name
        for name in (reader.fieldnames or [])
    }
    ref_key = field_map.get("ref")
    time_key = field_map.get("lastruntime") or field_map.get("lastrun")
    title_key = field_map.get("title")
    if not ref_key or not time_key:
        raise ValueError("Kaggle kernel listing has invalid CSV columns.")

    records: list[dict[str, str]] = []
    seen: set[str] = set()
    try:
        for row in reader:
            ref = str(row.get(ref_key) or "").strip()
            if not ref or ref in seen:
                continue
            if not _KERNEL_REF_RE.fullmatch(ref):
                continue
            run_key = normalize_last_run_time(row.get(time_key))
            if not run_key:
                continue
            seen.add(ref)
            title = str(row.get(title_key) or "").strip()[:300] if title_key else ""
            records.append({"ref": ref, "title": title, "last_run_time": run_key})
    except (csv.Error, UnicodeError) as exc:
        raise ValueError("Kaggle kernel listing contains malformed CSV data.") from exc
    return records


def list_owned_kernels(account_manager: Any, account: Any, page_size: int = 200) -> list[dict[str, str]]:
    """List all account-owned kernels, newest runs first, via its isolated Kaggle CLI."""
    if not 1 <= int(page_size) <= 200:
        raise ValueError("Kernel discovery page_size must be between 1 and 200.")
    page_size = int(page_size)
    rows_by_ref: dict[str, dict[str, str]] = {}
    page_fingerprints: set[tuple[tuple[str, str], ...]] = set()
    page = 1

    # The CLI returns at most one (latest-run) row per kernel on each page.
    # Paginate so accounts with more than 200 kernels do not silently lose
    # older entries that were run during the Fleet host's offline window.
    while page <= 1000:
        proc = account_manager.run_kaggle(
            account,
            [
                "kernels", "list", "--mine", "--page", str(page),
                "--page-size", str(page_size), "--sort-by", "dateRun", "--csv",
            ],
            timeout=90,
        )
        if proc.returncode != 0:
            # Do not reflect CLI output: it may contain account or environment data.
            raise RuntimeError("Kaggle kernel discovery command failed.")
        page_rows = parse_kernel_list_csv(proc.stdout or "")
        if not page_rows:
            break

        fingerprint = tuple((row["ref"], row["last_run_time"]) for row in page_rows)
        if fingerprint in page_fingerprints:
            raise RuntimeError("Kaggle kernel discovery pagination repeated a page.")
        page_fingerprints.add(fingerprint)

        for row in page_rows:
            previous = rows_by_ref.get(row["ref"])
            if previous is None or _timestamp(row["last_run_time"]) > _timestamp(
                previous["last_run_time"]
            ):
                rows_by_ref[row["ref"]] = row

        if len(page_rows) < page_size:
            break
        page += 1
    else:
        raise RuntimeError("Kaggle kernel discovery exceeded the 1000-page safety limit.")

    return list(rows_by_ref.values())


class ExternalRunDiscovery:
    """Import latest-run changes for enabled, valid linked Kaggle accounts."""

    def __init__(
        self,
        runner: Any,
        *,
        interval_seconds: int = 120,
        page_size: int = 200,
        bootstrap_status_limit: int = 25,
    ) -> None:
        if interval_seconds < 30:
            raise ValueError("External discovery interval must be at least 30 seconds.")
        if not 1 <= page_size <= 200:
            raise ValueError("External discovery page_size must be between 1 and 200.")
        if bootstrap_status_limit < 0:
            raise ValueError("bootstrap_status_limit cannot be negative.")
        self.runner = runner
        self.interval_seconds = int(interval_seconds)
        self.page_size = int(page_size)
        self.bootstrap_status_limit = int(bootstrap_status_limit)
        self._last_scan_monotonic = 0.0

    @staticmethod
    def _matches_internal_run(
        account_id: str,
        kernel_ref: str,
        run_key: str,
        local_jobs: list[JobRecord],
    ) -> bool:
        """Identify a recent lastRunTime already represented by a Fleet push.

        Kaggle's list endpoint exposes the latest run time per kernel, not the
        launcher. Correlate it with the submit/start timestamps on an existing
        internal JobRecord using a narrow tolerance. The discovered timestamp
        is still checkpointed, so a later Kaggle.com run on the same kernel is
        detected as a new run.
        """
        try:
            observed = _timestamp(run_key)
        except (TypeError, ValueError):
            return False

        for job in local_jobs:
            if (
                job.account_id != account_id
                or job.kernel_id.casefold() != kernel_ref.casefold()
                or job.run_origin == "external"
                or job.submission_phase == "rejected"
            ):
                continue

            # Old JobRecords may predate submission_phase; their persisted
            # submit/start timestamps still provide usable provenance.
            anchors = (job.started_at, job.submitted_at, job.push_invoked_at)
            for anchor in anchors:
                if not anchor:
                    continue
                try:
                    if abs(observed - _timestamp(anchor)) <= _INTERNAL_RUN_MATCH_WINDOW:
                        return True
                except (TypeError, ValueError):
                    continue
        return False

    def scan(self, *, force: bool = False) -> dict[str, Any]:
        """Scan accounts when due and import unseen external latest runs."""
        import time

        now_mono = time.monotonic()
        summary: dict[str, Any] = {
            "skipped": False,
            "accounts_scanned": 0,
            "kernels_seen": 0,
            "imported": 0,
            "bootstrap_imported": 0,
            "recovered_since_last_scan": 0,
            "errors": [],
        }
        if not force and now_mono - self._last_scan_monotonic < self.interval_seconds:
            summary["skipped"] = True
            return summary
        self._last_scan_monotonic = now_mono

        storage = self.runner.storage
        state = storage.load_document(
            _DISCOVERY_STATE_NAME,
            lambda: {"schema_version": _DISCOVERY_SCHEMA_VERSION, "accounts": {}},
        )
        if (
            state.get("schema_version") != _DISCOVERY_SCHEMA_VERSION
            or not isinstance(state.get("accounts"), dict)
        ):
            summary["errors"].append("external discovery state has an invalid structure")
            return summary

        state_accounts = state["accounts"]
        pending_accounts = state.get("pending_bootstrap", {})
        if not isinstance(pending_accounts, dict):
            pending_accounts = {}
            state["pending_bootstrap"] = pending_accounts
        dirty = False
        account_manager = self.runner.account_manager
        try:
            accounts = account_manager.list_accounts()
        except Exception:
            summary["errors"].append("could not load linked Kaggle accounts")
            return summary

        from .kaggle_runner import kernel_state

        for account in accounts:
            if not getattr(account, "enabled", True):
                continue
            if str(getattr(account, "status", "")).lower() != "valid":
                continue
            try:
                local_jobs = self.runner.list_jobs_strict(
                    account_id=account.id, limit=10_000
                )
            except Exception as exc:
                summary["errors"].append(
                    f"@{getattr(account, 'username', 'account')}: local job state unavailable "
                    f"({type(exc).__name__})"
                )
                continue
            try:
                # Capture the lower bound before querying Kaggle. Any kernel
                # first seen after a prior successful scan and run since that
                # checkpoint is a catch-up candidate, regardless of how long
                # the Fleet host was offline.
                account_scan_started_at = utc_now_iso()
                rows = list_owned_kernels(account_manager, account, self.page_size)
            except Exception as exc:
                summary["errors"].append(
                    f"@{getattr(account, 'username', 'account')}: discovery failed ({type(exc).__name__})"
                )
                continue

            summary["accounts_scanned"] += 1
            summary["kernels_seen"] += len(rows)
            account_state = state_accounts.get(account.id)
            if not isinstance(account_state, dict):
                account_state = {}
            previous_scan_at = normalize_last_run_time(
                account_state.get("_last_successful_scan_at")
            )
            if previous_scan_at is None:
                # Migrate older checkpoints written before scan watermarks
                # existed. Since the CLI sorts by latest run time, the newest
                # persisted run key is a conservative lower bound for runs
                # first observed after that legacy scan.
                legacy_run_times = [
                    normalized
                    for key, value in account_state.items()
                    if isinstance(key, str) and not key.startswith("_")
                    for normalized in [normalize_last_run_time(value)]
                    if normalized is not None
                ]
                if legacy_run_times:
                    previous_scan_at = max(legacy_run_times, key=_timestamp)
            pending_items = pending_accounts.get(account.id, [])
            if not isinstance(pending_items, list):
                pending_items = []
            queued_refs = {
                item.get("ref") for item in pending_items
                if isinstance(item, dict) and isinstance(item.get("ref"), str)
            }
            for row in rows:
                ref = row["ref"]
                owner, slug = ref.split("/", 1)
                if owner.casefold() != str(account.username).casefold():
                    # `--mine` should be account-owned only; fail closed if CLI data differs.
                    continue
                run_key = row["last_run_time"]
                previous_key = account_state.get(ref)

                # Do not duplicate a KaggleFleet push as an external run.
                # Still checkpoint its lastRunTime so a later direct Kaggle.com
                # execution of this same kernel is detected normally.
                if self._matches_internal_run(
                    account.id, ref, run_key, local_jobs
                ):
                    if normalize_last_run_time(previous_key) != run_key:
                        account_state[ref] = run_key
                    continue

                if previous_key is None:
                    account_state[ref] = run_key
                    # A kernel that first appears after the previous complete
                    # account scan may have been created and run while this
                    # machine was offline. Import it even when it is older
                    # than the first-install bootstrap window.
                    seen_since_checkpoint = False
                    if previous_scan_at:
                        try:
                            seen_since_checkpoint = _timestamp(run_key) >= (
                                _timestamp(previous_scan_at) - _INTERNAL_RUN_MATCH_WINDOW
                            )
                        except ValueError:
                            seen_since_checkpoint = False
                    if seen_since_checkpoint:
                        if self._import_run(account, owner, slug, row, JobStatus.SUBMITTED):
                            summary["imported"] += 1
                            summary["recovered_since_last_scan"] += 1
                        continue

                    # On first sight, seed old history. Only import a run that is
                    # recent and that Kaggle still reports as active or just finished.
                    try:
                        recent = _timestamp(run_key) >= (
                            datetime.now(timezone.utc) - _BOOTSTRAP_WINDOW
                        )
                    except ValueError:
                        recent = False
                    if recent and ref not in queued_refs:
                        pending_items.append({
                            "ref": ref,
                            "last_run_time": run_key,
                            "title": row.get("title") or slug,
                        })
                        queued_refs.add(ref)
                    continue

                normalized_previous = normalize_last_run_time(previous_key)
                if normalized_previous == run_key:
                    continue
                try:
                    is_newer = _timestamp(run_key) > _timestamp(normalized_previous or "")
                except ValueError:
                    is_newer = False
                if not is_newer:
                    continue

                account_state[ref] = run_key
                if self._import_run(account, owner, slug, row, JobStatus.SUBMITTED):
                    summary["imported"] += 1

            # Process a bounded number of recent first-seen kernels per scan.
            # Keep unprocessed/temporarily unparseable candidates for the next
            # scan instead of silently losing them after checkpointing.
            deferred_pending: list[dict[str, str]] = []
            retry_pending: list[dict[str, str]] = []
            bootstrap_checks = 0
            for candidate in pending_items:
                if not isinstance(candidate, dict):
                    continue
                ref = candidate.get("ref")
                run_key = normalize_last_run_time(candidate.get("last_run_time"))
                if not isinstance(ref, str) or not run_key:
                    continue
                if account_state.get(ref) != run_key:
                    # A newer run for this slug superseded this bootstrap candidate.
                    continue
                owner, separator, slug = ref.partition("/")
                if not separator or owner.casefold() != str(account.username).casefold():
                    continue
                # A pending bootstrap candidate was already proven recent when
                # it entered persistent state. Do not expire it merely because
                # the host stayed offline or Kaggle's status endpoint was
                # temporarily unavailable for more than the bootstrap window.
                if bootstrap_checks >= self.bootstrap_status_limit:
                    deferred_pending.append({
                        "ref": ref,
                        "last_run_time": run_key,
                        "title": str(candidate.get("title") or slug)[:300],
                    })
                    continue
                bootstrap_checks += 1
                status = self._query_status(account, ref, kernel_state)
                if status not in {
                    JobStatus.QUEUED, JobStatus.RUNNING,
                    JobStatus.COMPLETE, JobStatus.ERROR, JobStatus.CANCELLED,
                }:
                    # A transient status or still-initializing kernel is retried
                    # on later discovery cycles; do not discard it based on age.
                    retry_pending.append({
                        "ref": ref,
                        "last_run_time": run_key,
                        "title": str(candidate.get("title") or slug)[:300],
                    })
                    continue
                row = {
                    "ref": ref,
                    "title": str(candidate.get("title") or slug)[:300],
                    "last_run_time": run_key,
                }
                if self._import_run(account, owner, slug, row, status):
                    summary["imported"] += 1
                    summary["bootstrap_imported"] += 1

            # Rotate candidates that were not queried ahead of candidates
            # that were queried but remain temporarily unresolved. This
            # prevents the first batch of transient failures from starving
            # every later candidate when the per-scan limit is reached.
            remaining_pending = deferred_pending + retry_pending
            if remaining_pending:
                pending_accounts[account.id] = remaining_pending
            else:
                pending_accounts.pop(account.id, None)
            # Persist a watermark even for accounts with an empty kernel list.
            # This distinguishes a genuinely new kernel discovered after an
            # offline interval from old history during later scans.
            account_state["_last_successful_scan_at"] = account_scan_started_at
            state_accounts[account.id] = account_state
            dirty = True

        state["pending_bootstrap"] = pending_accounts
        if dirty:
            try:
                storage.save_document(_DISCOVERY_STATE_NAME, state)
            except Exception:
                summary["errors"].append("could not persist external discovery checkpoint")
        return summary

    def _query_status(self, account: Any, kernel_ref: str, kernel_state: Any) -> str | None:
        try:
            proc = self.runner.account_manager.run_kaggle(
                account, ["kernels", "status", kernel_ref], timeout=30
            )
            if proc.returncode != 0:
                return None
            return kernel_state((proc.stdout or proc.stderr or "").strip(), kernel_ref)
        except Exception:
            return None

    def _import_run(
        self,
        account: Any,
        owner: str,
        slug: str,
        row: dict[str, str],
        initial_status: str,
    ) -> bool:
        run_key = row["last_run_time"]
        identity = "\0".join((account.id, row["ref"], run_key))
        job_id = "ext_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
        if self.runner.get_job(job_id) is not None:
            return False

        now = utc_now_iso()
        job = JobRecord(
            id=job_id,
            account_id=account.id,
            username=account.username,
            kernel_slug=slug,
            kernel_id=row["ref"],
            title=row.get("title") or slug,
            notebook_path=row["ref"],
            staging_path="",
            accelerator="Unknown",
            enable_gpu=False,
            enable_internet=False,
            status=JobStatus.SUBMITTED,
            created_at=run_key,
            submitted_at=run_key,
            source_mode=SourceMode.KAGGLE_REMOTE,
            run_origin="external",
            external_run_key=run_key,
            auto_download=False,
        )
        if initial_status in (JobStatus.RUNNING, JobStatus.COMPLETE, JobStatus.ERROR,
                              JobStatus.CANCELLED):
            job.started_at = run_key
        if initial_status in (JobStatus.COMPLETE, JobStatus.ERROR, JobStatus.CANCELLED):
            job.status = initial_status
            job.completed_at = now
        elif initial_status == JobStatus.RUNNING:
            job.status = JobStatus.RUNNING
        elif initial_status == JobStatus.QUEUED:
            job.status = JobStatus.QUEUED

        self.runner.save_job(job)
        self.runner.notify_status_transition(None, job)
        if job.status != JobStatus.SUBMITTED:
            self.runner.notify_status_transition(JobStatus.SUBMITTED, job)
        return True
