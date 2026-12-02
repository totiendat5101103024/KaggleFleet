"""
Headless Kaggle kernel runner, status monitor, and output downloader.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from . import config
from .account_manager import AccountManager
from .models import Account, JobRecord, JobStatus, RunOptions, utc_now_iso
from .notebook_manager import NotebookManager, inject_parameters
from .storage import StorageEngine
from .source_manager import sha256_file

_FINISHED = (JobStatus.COMPLETE, JobStatus.DOWNLOADED, JobStatus.ERROR, JobStatus.CANCELLED)
_ACTIVE = (
    JobStatus.SUBMITTED, JobStatus.STAGING, JobStatus.QUEUED,
    JobStatus.RUNNING, JobStatus.UNKNOWN,
)
_PUSH_VERSION = re.compile(
    r"\bKernel version\s+(\d+)\s+successfully pushed\b", re.IGNORECASE
)
# Runs `stop_job` may end: the ones live on Kaggle.
STOPPABLE = (JobStatus.SUBMITTED, JobStatus.QUEUED, JobStatus.RUNNING)
_LOG_TIME = re.compile(r'"time"\s*:\s*([0-9]+(?:\.[0-9]+)?)')
_QUOTA_NOTE = re.compile(r"(\d+(?:\.\d+)?)\s*h", re.IGNORECASE)
# `kaggle kernels status` prints: <user>/<slug> has status "KernelWorkerStatus.RUNNING"
_STATUS_TOKEN = re.compile(r'status\s+"(?:KernelWorkerStatus\.)?([A-Za-z_]+)"', re.IGNORECASE)
_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{1,49}$")


def kernel_state(output: str, kernel_id: str = "") -> str | None:
    """
    JobStatus from `kaggle kernels status` output, or None when it can't be
    told. Only the status token is read: the kernel id at the start of the
    line (e.g. "alice/autocomplete-bert") must never decide the state.
    """
    m = _STATUS_TOKEN.search(output or "")
    if m:
        token = m.group(1).upper()
        if token.startswith("CANCEL"):
            return JobStatus.CANCELLED
        return {"COMPLETE": JobStatus.COMPLETE, "RUNNING": JobStatus.RUNNING,
                "QUEUED": JobStatus.QUEUED, "NEW_SCRIPT": JobStatus.QUEUED,
                "ERROR": JobStatus.ERROR}.get(token)
    # Unknown output format: fall back to keywords, with the kernel id removed.
    text = (output or "").replace(kernel_id, "").lower() if kernel_id else (output or "").lower()
    for word, status in (("complete", JobStatus.COMPLETE), ("running", JobStatus.RUNNING),
                         ("queue", JobStatus.QUEUED), ("cancel", JobStatus.CANCELLED),
                         ("fail", JobStatus.ERROR), ("error", JobStatus.ERROR)):
        if word in text:
            return status
    return None


def validate_slug(slug: str | None) -> str | None:
    """Kernel slugs end up in file paths and kernel ids: lowercase letters, digits and dashes."""
    if slug is None or slug == "":
        return None
    if not _SLUG.match(slug):
        raise ValueError(f"Invalid kernel slug '{slug}': use 2-50 lowercase letters, digits and "
                         "dashes, starting with a letter or digit.")
    return slug

# Values of --account / "account_id" that ask KaggleFleet to pick the account.
AUTO_ACCOUNT_VALUES = ("auto", "__auto__")
# Preflight warns when fewer estimated quota hours than this are left.
QUOTA_LOW_HOURS = 2.0


class PreflightError(ValueError):
    """A push was blocked by preflight checks. `checks` holds every result."""

    def __init__(self, checks: list[dict[str, str]]) -> None:
        self.checks = checks
        errors = [c["message"] for c in checks if c["level"] == "error"]
        super().__init__("Preflight failed: " + " ".join(errors) +
                         " Pass --force (or \"force\": true) to push anyway.")


def empty_usage() -> dict[str, Any]:
    return {"gpu_hours": 0.0, "tpu_hours": 0.0, "active_jobs": 0}


def run_kind(options: RunOptions | None) -> str | None:
    """'gpu', 'tpu' or None (CPU-only) for a run that has not been created yet."""
    if options is None:
        return "gpu"
    acc = config.normalize_accelerator(options.accelerator).lower()
    if acc.startswith("tpu"):
        return "tpu"
    if not options.enable_gpu or acc in ("", "none"):
        return None
    return "gpu"


def quota_hours(account: Account, kind: str) -> float:
    """Weekly quota estimate for `kind` ('gpu'/'tpu'); `quota_notes` like '40h' overrides GPU."""
    if kind == "tpu":
        return config.DEFAULT_TPU_QUOTA_HOURS
    m = _QUOTA_NOTE.search(account.quota_notes or "")
    return float(m.group(1)) if m else config.DEFAULT_GPU_QUOTA_HOURS


def _source_text(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src or "")


def accelerator_kind(job: JobRecord) -> str | None:
    """'gpu', 'tpu' or None (CPU-only run) -- Kaggle meters GPU and TPU separately."""
    acc = (job.accelerator or "").lower()
    if acc.startswith("tpu"):
        return "tpu"
    if not job.enable_gpu or acc in ("", "none"):
        return None
    return "gpu"


def quota_info(now: Any = None) -> dict[str, Any]:
    """When the current Kaggle quota week started and when it next resets (UTC)."""
    from datetime import datetime, timezone

    now = now or datetime.now(timezone.utc)
    start, reset = config.quota_window(now)
    return {
        "quota_window_start": start.isoformat(),
        "quota_reset_at": reset.isoformat(),
        "quota_resets_in_seconds": int((reset - now).total_seconds()),
    }


def runtime_from_logs(logs: str) -> float | None:
    """
    Execution time in seconds from `kaggle kernels logs` output.

    Each log entry carries "time": seconds since the session started, so the
    largest one is how long the kernel ran (queue time is excluded).
    """
    times = [float(m) for m in _LOG_TIME.findall(logs or "")]
    return max(times) if times else None


class KaggleRunner:
    """Manages Kaggle CLI execution, tracking job status, logs, and artifacts."""

    def __init__(
        self,
        account_manager: AccountManager | None = None,
        notebook_manager: NotebookManager | None = None,
        storage: StorageEngine | None = None,
        outputs_dir: str | Path | None = None,
        notifier: Any | None = None,
    ) -> None:
        self.storage = storage or StorageEngine()
        self.outputs_dir = Path(outputs_dir or config.DEFAULT_OUTPUTS_DIR).resolve()
        self.account_manager = account_manager or AccountManager(storage=self.storage)
        self.notebook_manager = notebook_manager or NotebookManager()
        self._lock = threading.RLock()
        self.notifier = notifier

    # -- smart account selection -----------------------------------------------

    def resolve_account(self, account_id: str | None, options: RunOptions | None = None
                        ) -> tuple[Account, bool]:
        """
        (account, auto_routed) for a run. ``account_id`` may be an id, a
        username, ``"auto"`` (see `select_best_account`) or empty for the
        active account. An id that matches nothing is an error, never a
        silent fallback to another person's account.
        """
        if account_id and account_id.strip().lower() in AUTO_ACCOUNT_VALUES:
            return self.select_best_account(options), True
        if account_id:
            account = self.account_manager.get_account(account_id)
            if not account:
                raise ValueError(f"Account '{account_id}' not found.")
            return account, False
        account = self.account_manager.get_active_account()
        if not account:
            raise ValueError("No Kaggle account found. Please add or activate an account first.")
        return account, False

    def select_best_account(self, options: RunOptions | str | None = None) -> Account:
        """
        Pick the account for a new run: `status == "valid"`, fewer than
        `MAX_ACCELERATOR_SESSIONS` active jobs (for GPU/TPU runs), then the
        most estimated quota hours left this week for that accelerator, then
        the fewest active jobs, then the least recently used.

        Raises ``ValueError`` if no account qualifies.
        """
        kind = run_kind(options) if not isinstance(options, str) else run_kind(
            RunOptions(notebook="", accelerator=options))
        valid = [a for a in self.account_manager.list_accounts() if a.status == "valid"]
        if not valid:
            raise ValueError("No valid accounts available for --account auto. "
                             "Run `kfleet account test` or sign in again.")
        usage = self.gpu_usage_by_account()
        candidates = []
        for a in valid:
            u = usage.get(a.id, empty_usage())
            if kind and u["active_jobs"] >= config.MAX_ACCELERATOR_SESSIONS:
                continue
            left = quota_hours(a, kind or "gpu") - u[f"{kind or 'gpu'}_hours"]
            candidates.append((-left, u["active_jobs"], a.last_used_at or "", a))
        if not candidates:
            raise ValueError(
                f"Every valid account already has {config.MAX_ACCELERATOR_SESSIONS} active "
                "sessions. Wait for one to finish (refresh with `kfleet run status <job>`)."
            )
        candidates.sort(key=lambda t: t[:3])
        return candidates[0][3]

    # -- preflight checks ------------------------------------------------------

    def preflight_check(
        self,
        options: RunOptions,
        account: Account | None = None,
        nb_data: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        """
        Checks to run before spending a push. Returns a list of
        ``{"level": "error" | "warning", "code": ..., "message": ...}``.
        Errors block the push unless ``options.force``; warnings never do.
        """
        checks: list[dict[str, str]] = []

        def add(level: str, code: str, message: str) -> None:
            checks.append({"level": level, "code": code, "message": message})

        if nb_data is None:
            try:
                _, nb_data = self.notebook_manager.inspect_notebook(options.notebook)
            except (OSError, ValueError) as e:
                add("error", "notebook_invalid", str(e))
                nb_data = None
        if nb_data is not None:
            cells = nb_data.get("cells")
            if not isinstance(cells, list):
                add("error", "notebook_invalid", "Notebook JSON has no 'cells' list.")
                cells = []
            code = [c for c in cells if isinstance(c, dict) and c.get("cell_type") == "code"]
            if not any(_source_text(c).strip() for c in code):
                add("error", "no_code", "Notebook has no non-empty code cells; nothing would run.")
            out_bytes = sum(len(json.dumps(c.get("outputs") or [])) for c in code)
            if out_bytes >= config.LARGE_OUTPUTS_BYTES and not options.strip_outputs:
                add("warning", "large_outputs",
                    f"Notebook carries {out_bytes / 1e6:.1f} MB of saved cell outputs. "
                    "Use --strip-outputs to upload a copy without them.")

        if options.params:
            from .notebook_manager import validate_params
            try:
                validate_params(options.params)
            except ValueError as e:
                add("error", "params_invalid", str(e))

        kind = run_kind(options)
        if account is not None:
            if account.status == "invalid":
                add("error", "account_invalid",
                    f"Account '{account.username}' failed its last sign-in test.")
            u = self.gpu_usage_by_account().get(account.id, empty_usage())
            if kind and u["active_jobs"] >= config.MAX_ACCELERATOR_SESSIONS:
                add("error", "account_busy",
                    f"Account '{account.username}' already has {u['active_jobs']} active runs "
                    f"(Kaggle allows {config.MAX_ACCELERATOR_SESSIONS}). Use --account auto, wait, "
                    "or refresh stale jobs with `kfleet run status <job>`.")
            if kind:
                quota = quota_hours(account, kind)
                used = u[f"{kind}_hours"]
                label = kind.upper()
                if used >= quota:
                    add("error", "quota_exhausted",
                        f"Account '{account.username}' has used ~{used:.1f} of {quota:.0f} {label} "
                        "hours this week (estimate).")
                elif quota - used < QUOTA_LOW_HOURS:
                    add("warning", "quota_low",
                        f"Account '{account.username}' has ~{quota - used:.1f} {label} hours left "
                        "this week (estimate).")

        if options.force:
            for c in checks:
                if c["level"] == "error" and c["code"] not in ("notebook_invalid", "params_invalid"):
                    c["level"] = "warning"
                    c["message"] += " (ignored: --force)"
        return checks

    def _notify(self, event_type: str, job: JobRecord, message: str) -> None:
        """Fire a notification if a notifier is attached. Never raises."""
        if not self.notifier:
            return
        try:
            from .notifications import NotificationEvent
            self.notifier.send(NotificationEvent(
                event_type=event_type,
                message=message,
                job_id=job.id,
                kernel_slug=job.kernel_slug,
                username=job.username,
                kernel_url=f"https://www.kaggle.com/code/{job.kernel_id}" if job.kernel_id else None,
            ))
        except Exception:
            pass  # notifications must never break the main workflow

    def _notify_once(self, event_type: str, job: JobRecord, message: str) -> None:
        """Atomically claim a per-job event so concurrent pollers cannot duplicate it."""
        if not self.notifier:
            return
        try:
            claimed = False
            with self._lock, self.storage.transaction():
                doc = self.storage.load_jobs_strict()
                for raw in doc["jobs"]:
                    if raw.get("id") != job.id:
                        continue
                    sent = list(raw.get("notification_events") or [])
                    if event_type in sent:
                        job.notification_events = sent
                        return
                    sent.append(event_type)
                    raw["notification_events"] = sent
                    job.notification_events = sent
                    self.storage.save_jobs(doc)
                    claimed = True
                    break
            if claimed:
                self._notify(event_type, job, message)
        except Exception:
            pass  # notifications must never break the main workflow

    def list_jobs(self, account_id: str | None = None, limit: int = 50) -> list[JobRecord]:
        """List past and current jobs for display, newest first.

        This retains the legacy corruption fallback for history views. Use
        ``list_jobs_strict`` when the result controls whether a run may start.
        """
        with self._lock:
            doc = self.storage.load_jobs()
            jobs = [JobRecord.from_dict(j) for j in doc.get("jobs", [])]
            if account_id:
                jobs = [j for j in jobs if j.account_id == account_id]
            jobs.sort(key=lambda j: j.created_at or "", reverse=True)
            return jobs[:limit]

    def list_jobs_strict(
        self,
        account_id: str | None = None,
        limit: int = 50,
    ) -> list[JobRecord]:
        """List jobs for safety decisions; damaged state raises an error."""
        with self._lock:
            doc = self.storage.load_jobs_strict()
            jobs = [JobRecord.from_dict(j) for j in doc["jobs"]]
            if account_id:
                jobs = [job for job in jobs if job.account_id == account_id]
            jobs.sort(key=lambda job: job.created_at or "", reverse=True)
            return jobs[:limit]

    def gpu_usage_by_account(self, now: Any = None) -> dict[str, dict[str, Any]]:
        """
        Accelerator hours per account in the current Kaggle quota week.

        Kaggle's weekly quota resets at a fixed moment (see
        `config.quota_window`), so only time since the last reset counts.
        A run's length uses Kaggle log runtime when known (`runtime_seconds`);
        otherwise it uses the confirmed RUNNING -> observed-end interval, capped
        at Kaggle's 12 h session limit. A run that finishes between polls can be
        estimated from log runtime. SUBMITTED/QUEUED wait time is not billed as
        execution time. GPU and TPU quotas are separate. Only jobs launched
        through KaggleFleet are counted.
        """
        from datetime import datetime, timedelta, timezone

        now = now or datetime.now(timezone.utc)
        since, _ = config.quota_window(now)
        cap = timedelta(seconds=config.KAGGLE_SESSION_LIMIT_SECONDS)
        usage: dict[str, dict[str, Any]] = {}

        def parse(ts: str | None):
            if not ts:
                return None
            try:
                return datetime.fromisoformat(ts)
            except ValueError:
                return None

        for job in self.list_jobs_strict(limit=10_000):
            u = usage.setdefault(job.account_id, empty_usage())
            if job.status in (JobStatus.SUBMITTED, JobStatus.QUEUED, JobStatus.RUNNING):
                u["active_jobs"] += 1
            kind = accelerator_kind(job)
            if kind is None:
                continue
            start = parse(job.started_at)
            if start is None and job.runtime_seconds is not None:
                completed = parse(job.completed_at)
                if completed is not None:
                    start = completed - timedelta(seconds=max(0.0, float(job.runtime_seconds)))
            if start is None:
                continue
            if job.runtime_seconds is not None:
                end = start + timedelta(seconds=max(0.0, float(job.runtime_seconds)))
                observed = parse(job.completed_at)
                if observed is not None:
                    # The hub sees a run end at or after its real end, so a
                    # longer log time belongs to some other run.
                    end = min(end, observed)
            elif job.status == JobStatus.QUEUED:
                continue                          # not using quota yet
            else:
                end = parse(job.completed_at)
                if end is None:
                    if job.status != JobStatus.RUNNING:
                        continue                  # finished but never observed
                    end = now
            end = min(end, start + cap, now)
            start = max(start, since)
            if end > start:
                u[f"{kind}_hours"] += (end - start).total_seconds() / 3600
        for u in usage.values():
            u["gpu_hours"] = round(u["gpu_hours"], 2)
            u["tpu_hours"] = round(u["tpu_hours"], 2)
        return usage

    def refresh_runtimes(self) -> int:
        """
        Fill in `runtime_seconds` from Kaggle logs for finished accelerator
        jobs in the current quota week that don't have it yet. Makes one
        `kaggle kernels logs` call per such job. Returns how many were updated.
        """
        since, _ = config.quota_window()
        updated = 0
        jobs = self.list_jobs_strict(limit=10_000)  # newest first
        latest = {}
        for job in jobs:
            latest.setdefault(job.kernel_id, job.id)
        for job in jobs:
            # `kernels logs` returns the newest version's logs only, so a job
            # that was re-pushed under the same slug can't be measured.
            if (job.runtime_seconds is not None or not (job.started_at or job.submitted_at)
                    or latest[job.kernel_id] != job.id
                    or accelerator_kind(job) is None
                    or job.status not in _FINISHED
                    or (job.completed_at or job.started_at or job.submitted_at) < since.isoformat()):
                continue
            if self._record_runtime(job):
                self.save_job(job)
                updated += 1
        return updated

    def _record_runtime(self, job: JobRecord, logs: str | None = None) -> bool:
        """Set job.runtime_seconds from its Kaggle logs. Returns True if set."""
        if logs is None:
            account = self.account_manager.get_account(job.account_id)
            if not account:
                return False
            try:
                proc = self.account_manager.run_kaggle(
                    account, ["kernels", "logs", job.kernel_id], timeout=60,
                )
            except Exception:
                return False
            if proc.returncode != 0:
                return False
            logs = proc.stdout or ""
        runtime = runtime_from_logs(logs)
        if runtime is None:
            return False
        job.runtime_seconds = round(runtime, 1)
        return True

    def get_job(self, job_id: str) -> JobRecord | None:
        """
        A job by id or, failing that, by kernel slug or kernel id. A slug that
        was pushed several times (re-runs, chunks of a chained run) means its
        newest job.
        """
        with self._lock:
            jobs = self.storage.load_jobs_strict()["jobs"]
            for j in jobs:
                if j.get("id") == job_id:
                    return JobRecord.from_dict(j)
            matches = [j for j in jobs if job_id and job_id in (j.get("kernel_slug"), j.get("kernel_id"))]
            if not matches:
                return None
            return JobRecord.from_dict(max(matches, key=lambda j: j.get("created_at") or ""))

    def _superseded(self, job: JobRecord) -> bool:
        """True when a newer job pushed the same kernel (so Kaggle reports that one)."""
        if not job.kernel_id or not (job.submitted_at or job.started_at):
            return False
        for j in self.storage.load_jobs_strict()["jobs"]:
            if (j.get("kernel_id") == job.kernel_id and j.get("id") != job.id
                    and (j.get("submitted_at") or j.get("started_at"))
                    and (j.get("created_at") or "") > (job.created_at or "")):
                return True
        return False

    def save_job(self, job: JobRecord) -> None:
        """Persist updated job record to storage."""
        with self._lock, self.storage.transaction():
            doc = self.storage.load_jobs_strict()
            jobs_list = doc["jobs"]
            updated = False
            for idx, item in enumerate(jobs_list):
                if item.get("id") == job.id:
                    record = job.to_dict()
                    record["notification_events"] = list(dict.fromkeys(
                        list(item.get("notification_events") or [])
                        + list(job.notification_events or [])
                    ))
                    job.notification_events = record["notification_events"]
                    if item.get("stopped_at") and not job.stopped_at:
                        # `run stop` deleted the kernel while this copy was being
                        # polled; a stale RUNNING must not bring the job back.
                        for key in ("status", "stopped_at", "completed_at", "error_message"):
                            record[key] = item.get(key)
                    jobs_list[idx] = record
                    updated = True
                    break
            if not updated:
                jobs_list.append(job.to_dict())
            doc["jobs"] = jobs_list
            self.storage.save_jobs(doc)

    def _save_new_job_if_target_available(
        self,
        job: JobRecord,
        *,
        reservation_id: str | None = None,
    ) -> None:
        """Atomically check target conflicts and persist a new job."""
        with self._lock, self.storage.transaction():
            jobs_doc = self.storage.load_jobs_strict()
            jobs = jobs_doc["jobs"]

            for raw in jobs:
                existing = JobRecord.from_dict(raw)
                same_target = bool(
                    (job.kernel_id and job.kernel_id == existing.kernel_id)
                    or (
                        job.notebook_id
                        and job.notebook_id == existing.notebook_id
                    )
                )

                # Preserve 0.4.0's legacy same-kernel rerun behavior.
                # Strict target fencing applies whenever either record belongs
                # to the Experiment Controller or carries source provenance.
                strict_target = bool(
                    job.notebook_id
                    or job.source_hash
                    or job.reservation_id
                    or existing.notebook_id
                    or existing.source_hash
                    or existing.reservation_id
                )
                active = existing.status in _ACTIVE or (
                    existing.status_uncertain
                    and existing.status not in _FINISHED
                )
                if strict_target and same_target and active:
                    raise ValueError(
                        f"Job '{existing.id}' is {existing.status}"
                        f"{' (uncertain)' if existing.status_uncertain else ''} "
                        "for this notebook/kernel; inspect Kaggle before "
                        "starting another run."
                    )

            # Strict loading is intentional: corrupt confirmation state must
            # never be interpreted as an empty reservation list.
            pending = self.storage.load_pending_runs().get("confirmations", [])
            for confirmation in pending:
                if confirmation.get("status") != "submitting":
                    continue
                if (
                    reservation_id
                    and confirmation.get("confirmation_id") == reservation_id
                ):
                    continue

                same_target = bool(
                    (job.kernel_id and job.kernel_id == confirmation.get("kernel_id"))
                    or (
                        job.notebook_id
                        and job.notebook_id == confirmation.get("notebook_id")
                    )
                )
                if same_target:
                    raise ValueError(
                        f"Confirmation '{confirmation.get('confirmation_id')}' "
                        "is already submitting for this notebook/kernel; "
                        "wait for it to resolve."
                    )

            jobs.append(job.to_dict())
            jobs_doc["jobs"] = jobs
            self.storage.save_jobs(jobs_doc)

    def submit_job(
        self,
        options: RunOptions,
        queue_item_id: str | None = None,
        chain_index: int | None = None,
        *,
        expected_source_hash: str | None = None,
        notebook_id: str | None = None,
        reservation_id: str | None = None,
    ) -> JobRecord:
        """
        Resolve the account, run preflight, prepare staging and atomically
        register the job after checking for active target conflicts.

        Raises PreflightError when a check fails and options.force is off.
        """
        account, auto_routed = self.resolve_account(options.account_id, options)

        # Controller-created runs must stage from the exact confirmed snapshot.
        # Validate it before inspection and before any job is registered.
        if expected_source_hash is not None:
            if (
                not isinstance(expected_source_hash, str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected_source_hash)
            ):
                raise ValueError("Invalid expected source hash.")

            source_candidate = Path(options.notebook).expanduser()
            if source_candidate.is_symlink() or not source_candidate.is_file():
                raise ValueError("Confirmed source snapshot is missing or invalid.")

            if sha256_file(source_candidate) != expected_source_hash:
                raise ValueError(
                    "Source snapshot hash does not match the confirmed preflight."
                )

        nb_info, nb_data = self.notebook_manager.inspect_notebook(options.notebook)
        checks = self.preflight_check(options, account, nb_data)
        if any(c["level"] == "error" for c in checks):
            raise PreflightError(checks)

        slug = validate_slug(options.slug) or nb_info.slug
        title = options.title or nb_info.title
        kernel_id = f"{account.username}/{slug}"

        job_ts = time.strftime("%Y%m%d_%H%M%S")
        job_id = f"job_{job_ts}_{slug[:12]}_{uuid.uuid4().hex[:4]}"

        staging_path = self.notebook_manager.prepare_staging(
            job_id=job_id,
            notebook_path=nb_info.path,
            options=options,
            account=account,
        )

        try:
            staged_hash = None
            staged_metadata_hash = None
            expected_staged_hash = expected_source_hash

            if expected_source_hash is not None:
                if staging_path.is_symlink() or not staging_path.is_dir():
                    raise ValueError("Invalid staging directory.")

                staged_notebook = staging_path / Path(nb_info.path).name
                if staged_notebook.is_symlink() or not staged_notebook.is_file():
                    raise ValueError("Staged notebook is missing or invalid.")

                # Reproduce the intended transformations independently from
                # the file written by prepare_staging(). This allows approved
                # strip_outputs/params changes without accepting arbitrary
                # staging mutations.
                if options.strip_outputs or options.params:
                    expected_data = nb_data
                    if options.strip_outputs:
                        expected_data = self.notebook_manager.strip_cell_outputs(
                            expected_data
                        )
                    if options.params:
                        expected_data = inject_parameters(
                            expected_data,
                            options.params,
                        )

                    expected_bytes = json.dumps(
                        expected_data,
                        indent=1,
                    ).encode("utf-8")
                    expected_staged_hash = hashlib.sha256(
                        expected_bytes
                    ).hexdigest()

                staged_hash = sha256_file(staged_notebook)
                if staged_hash != expected_staged_hash:
                    raise ValueError(
                        "Staged notebook hash does not match the expected "
                        "source snapshot and approved transformations."
                    )

                metadata_path = staging_path / "kernel-metadata.json"
                if metadata_path.is_symlink() or not metadata_path.is_file():
                    raise ValueError("Staged kernel metadata is missing or invalid.")
                try:
                    staged_metadata = json.loads(
                        metadata_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError("Staged kernel metadata is not valid JSON.") from exc

                expected_metadata = self.notebook_manager.generate_kernel_metadata(
                    options, account, staged_notebook
                )
                if staged_metadata != expected_metadata:
                    raise ValueError(
                        "Staged kernel metadata does not match the approved run configuration."
                    )
                staged_metadata_hash = sha256_file(metadata_path)

            accelerator = config.normalize_accelerator(options.accelerator)

            job = JobRecord(
                id=job_id,
                account_id=account.id,
                username=account.username,
                kernel_slug=slug,
                kernel_id=kernel_id,
                title=title,
                notebook_path=nb_info.path,
                staging_path=str(staging_path),
                accelerator=accelerator,
                enable_gpu=options.enable_gpu,
                enable_internet=options.enable_internet,
                dataset_sources=options.dataset_sources,
                competition_sources=options.competition_sources,
                kernel_sources=options.kernel_sources,
                model_sources=options.model_sources,
                status=JobStatus.QUEUED,
                created_at=utc_now_iso(),
                auto_routed=auto_routed,
                preflight_warnings=[c["message"] for c in checks],
                auto_download=options.auto_download,
                download_dir=str(self.outputs_dir / slug),
                queue_item_id=queue_item_id,
                params=dict(options.params or {}),
                strip_outputs=options.strip_outputs,
                chain_index=chain_index,
                notebook_id=notebook_id,
                source_hash=expected_source_hash,
                staged_notebook_hash=staged_hash,
                staged_metadata_hash=staged_metadata_hash,
                local_snapshot_path=(
                    str(Path(options.notebook).expanduser().resolve())
                    if expected_source_hash is not None else None
                ),
                reservation_id=reservation_id,
            )

            self._save_new_job_if_target_available(
                job,
                reservation_id=reservation_id,
            )
            return job

        except Exception:
            shutil.rmtree(staging_path, ignore_errors=True)
            raise

    def push_job(
        self,
        job_id: str,
        timeout: int | None = None,
        accelerator: str | None = None,
        notify_rejection: bool = True,
    ) -> JobRecord:
        """
        Push one prepared job with durable submission intent.

        The target lock serializes pushes for the same Kaggle account/kernel.
        A persisted invocation marker makes retries fail closed after crashes.
        """
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")

        # Controller source and metadata integrity is verified after the
        # process-wide target lock is acquired, immediately before the
        # durable push marker is written.
        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise ValueError(f"Account '{job.account_id}' for job not found")

        target_acc = config.normalize_accelerator(accelerator or job.accelerator)
        cmd = ["kernels", "push", "-p", str(job.staging_path)]
        if target_acc and target_acc != "None":
            cmd.extend(["--accelerator", target_acc])
        if timeout:
            cmd.extend(["-t", str(int(timeout))])

        with self.storage.target_lock(job.account_id, job.kernel_id):
            # Re-read after acquiring the process-wide target lock.
            with self._lock, self.storage.transaction():
                doc = self.storage.load_jobs_strict()
                jobs = doc["jobs"]
                index = next(
                    (i for i, item in enumerate(jobs) if item.get("id") == job_id),
                    None,
                )
                if index is None:
                    raise ValueError(f"Job '{job_id}' not found")

                job = JobRecord.from_dict(jobs[index])

                # A previously invoked push must never be repeated for this
                # same JobRecord. A stale invocation is conservatively UNKNOWN.
                if job.push_invoked_at and job.submission_phase != "rejected":
                    if job.submission_phase == "push_invoked":
                        job.status = JobStatus.UNKNOWN
                        job.status_uncertain = True
                        job.submission_phase = "outcome_unknown"
                        job.error_message = (
                            "A previous process stopped after recording push "
                            "invocation. Inspect Kaggle before retrying."
                        )
                        job.last_log_snippet = job.error_message
                        jobs[index] = job.to_dict()
                        doc["jobs"] = jobs
                        self.storage.save_jobs(doc)
                    return job

                # Verify the latest persisted controller provenance while the
                # target lock is held. This closes the pre-lock mutation window.
                if (
                    job.source_hash is not None
                    or job.local_snapshot_path is not None
                ):
                    try:
                        self._verify_controller_source_integrity(job)
                    except (OSError, ValueError, TypeError) as exc:
                        job.status = JobStatus.ERROR
                        job.status_uncertain = False
                        job.error_message = (
                            f"Source integrity verification failed: {exc}"
                        )
                        job.last_log_snippet = job.error_message
                        jobs[index] = job.to_dict()
                        doc["jobs"] = jobs
                        self.storage.save_jobs(doc)
                        return job

                # Legacy jobs already acknowledged before durable markers were
                # introduced must not be pushed again under the same job ID.
                if job.started_at:
                    return job

                # An unresolved push for this target fences every other job.
                for raw in jobs:
                    if raw.get("id") == job.id:
                        continue
                    existing = JobRecord.from_dict(raw)
                    if (
                        existing.account_id != job.account_id
                        or existing.kernel_id.casefold() != job.kernel_id.casefold()
                    ):
                        continue

                    unresolved = (
                        existing.status == JobStatus.UNKNOWN
                        or (
                            existing.status_uncertain
                            and existing.status not in _FINISHED
                        )
                        or (
                            existing.push_invoked_at is not None
                            and existing.submission_phase not in (
                                "acknowledged",
                                "rejected",
                            )
                        )
                    )
                    if unresolved:
                        job.status = JobStatus.ERROR
                        job.status_uncertain = False
                        job.submission_phase = "blocked_by_uncertain_target"
                        job.error_message = (
                            f"Job '{existing.id}' has an uncertain push outcome "
                            "for this account/kernel. Inspect Kaggle before "
                            "starting another run."
                        )
                        job.last_log_snippet = job.error_message
                        jobs[index] = job.to_dict()
                        doc["jobs"] = jobs
                        self.storage.save_jobs(doc)
                        return job

                # Durable write-ahead marker: if the process dies from this
                # point onward, recovery must assume Kaggle may have received
                # the request.
                job.remote_version_before = job.remote_version_after
                job.remote_version_after = None
                job.remote_version_source = None
                job.output_version_selected = None
                job.status_uncertain = False
                job.submission_phase = "push_invoked"
                job.push_invoked_at = utc_now_iso()
                job.exit_code = None
                job.error_message = None
                jobs[index] = job.to_dict()
                doc["jobs"] = jobs
                self.storage.save_jobs(doc)

            try:
                proc = self.account_manager.run_kaggle(
                    account, cmd, timeout=300,
                )

                stdout = (proc.stdout or "").strip()
                stderr = (proc.stderr or "").strip()
                output = "\n".join(
                    part for part in (stdout, stderr) if part
                ).strip()

                # Kaggle can report an explicit rejection while returning 0.
                rejected = "kernel push error" in output.lower()

                if proc.returncode == 0 and not rejected:
                    # Push acknowledgement is not proof that execution started.
                    job.status = JobStatus.SUBMITTED
                    job.submitted_at = utc_now_iso()
                    job.started_at = None
                    job.exit_code = 0
                    job.error_message = None
                    job.status_uncertain = False
                    job.submission_phase = "acknowledged"

                    version_match = _PUSH_VERSION.search(output)
                    if version_match:
                        job.remote_version_after = version_match.group(1)
                        job.remote_version_source = "push_ack"

                    job.last_log_snippet = output

                elif rejected:
                    job.status = JobStatus.ERROR
                    job.exit_code = proc.returncode
                    job.error_message = (
                        output or "Kaggle explicitly rejected the kernel push."
                    )
                    job.status_uncertain = False
                    job.submission_phase = "rejected"
                    job.last_log_snippet = job.error_message

                    if notify_rejection:
                        self._notify_once(
                            "ERROR",
                            job,
                            f"Kaggle rejected the push: {job.error_message}",
                        )

                else:
                    # A non-zero exit without an explicit rejection does not
                    # prove that Kaggle failed to accept the request.
                    job.status = JobStatus.UNKNOWN
                    job.exit_code = proc.returncode
                    job.status_uncertain = True
                    job.submission_phase = "outcome_unknown"
                    job.error_message = (
                        "Push outcome is unknown (uncertain): Kaggle may have received "
                        "the request. Inspect Kaggle before retrying."
                    )
                    job.last_log_snippet = output or job.error_message

            except Exception as exc:
                # Timeout, process interruption, and transport errors after
                # invocation begins are ambiguous, never safe-to-retry errors.
                job.status = JobStatus.UNKNOWN
                job.status_uncertain = True
                job.submission_phase = "outcome_unknown"
                job.error_message = (
                    "Push outcome is unknown (uncertain): the local client did not "
                    "receive a reliable result. Inspect Kaggle before retrying. "
                    f"Details: {exc}"
                )
                job.last_log_snippet = job.error_message

            self.save_job(job)
            if job.submission_phase == "acknowledged":
                version = (f" Kaggle version {job.remote_version_after}."
                           if job.remote_version_after else "")
                self._notify_once(
                    "PUSHED",
                    job,
                    f"Kaggle accepted the notebook push for {job.kernel_id}.{version} "
                    "Waiting for Kaggle to schedule execution.",
                )
            return job

    def _verify_controller_source_integrity(
        self,
        job: JobRecord,
    ) -> None:
        """Verify the confirmed snapshot and the exact staged Kaggle notebook."""

        if not job.source_hash or not job.local_snapshot_path:
            raise ValueError("Incomplete source provenance.")

        snapshot_path = Path(job.local_snapshot_path).expanduser()

        if snapshot_path.is_symlink() or not snapshot_path.is_file():
            raise ValueError("Source snapshot is missing or invalid.")

        snapshot_hash = sha256_file(snapshot_path)
        if snapshot_hash != job.source_hash:
            raise ValueError("Source snapshot hash has changed.")

        staging_dir = Path(job.staging_path).expanduser()

        if staging_dir.is_symlink() or not staging_dir.is_dir():
            raise ValueError("Staging directory is missing or invalid.")

        metadata_path = staging_dir / "kernel-metadata.json"

        if metadata_path.is_symlink() or not metadata_path.is_file():
            raise ValueError("Staging metadata is missing or invalid.")

        if (
            not isinstance(job.staged_metadata_hash, str)
            or not re.fullmatch(r"[0-9a-f]{64}", job.staged_metadata_hash)
        ):
            raise ValueError("Confirmed staging metadata hash is missing or invalid.")

        metadata_hash = sha256_file(metadata_path)
        if metadata_hash != job.staged_metadata_hash:
            raise ValueError("Staging metadata integrity hash has changed.")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        if not isinstance(metadata, dict):
            raise ValueError("Invalid Kaggle kernel metadata.")

        is_tpu = str(job.accelerator).startswith("Tpu")
        expected_metadata_fields = {
            "id": job.kernel_id,
            "is_private": "true",
            "language": "python",
            "kernel_type": "notebook",
            "enable_gpu": "true" if job.enable_gpu and not is_tpu and job.accelerator != "None" else "false",
            "enable_tpu": "true" if is_tpu else "false",
            "enable_internet": "true" if job.enable_internet else "false",
            "dataset_sources": job.dataset_sources or [],
            "competition_sources": job.competition_sources or [],
            "kernel_sources": job.kernel_sources or [],
            "model_sources": job.model_sources or [],
        }
        for field, expected_value in expected_metadata_fields.items():
            if metadata.get(field) != expected_value:
                raise ValueError(
                    f"Staging metadata field {field!r} differs from the confirmed run."
                )

        code_file = metadata.get("code_file")

        if (
            not isinstance(code_file, str)
            or not code_file
            or "/" in code_file
            or "\\" in code_file
            or Path(code_file).name != code_file
            or Path(code_file).suffix.lower() != ".ipynb"
        ):
            raise ValueError("Invalid notebook filename in staging metadata.")

        if code_file != snapshot_path.name:
            raise ValueError(
                "Staging metadata points to a different notebook filename."
            )

        staged_notebook = staging_dir / code_file

        if staged_notebook.is_symlink() or not staged_notebook.is_file():
            raise ValueError("Staged notebook is missing or invalid.")

        staged_hash = sha256_file(staged_notebook)
        expected_staged_hash = job.staged_notebook_hash or job.source_hash

        if not expected_staged_hash or staged_hash != expected_staged_hash:
            raise ValueError("Staged notebook hash has changed.")

    def check_status(self, job_id: str) -> JobRecord:
        """Query Kaggle for latest kernel status via `kaggle kernels status`."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")

        if job.remote_version_source == "operator_attestation":
            # The operator attached an exact Kaggle version, but the current CLI
            # status command addresses only the latest kernel version. Never let
            # a newer external push overwrite the manually observed state.
            return job

        if job.status == JobStatus.UNKNOWN and job.status_uncertain:
            # An unacknowledged submission has no trustworthy version selector.
            # The latest kernel status could belong to a different run.
            return job

        account = self.account_manager.get_account(job.account_id)
        if not account:
            return job
        # `kernels status` always describes the slug's NEWEST version. A finished
        # job, or one whose slug was pushed again since, would take on the status
        # of a different run (a DOWNLOADED job turning RUNNING, an ERROR turning
        # COMPLETE), so neither is queried.
        if job.status in _FINISHED or self._superseded(job):
            return job

        try:
            proc = self.account_manager.run_kaggle(
                account, ["kernels", "status", job.kernel_id], timeout=30,
            )

            output = (proc.stdout or proc.stderr or "").strip()

            # A failed query (network outage, 404, rate limit) says nothing
            # about the kernel. Parsing its text for "error" used to mark live
            # runs as ERROR, which made the scheduler re-push a running kernel.
            if proc.returncode != 0:
                job.last_log_snippet = f"Status check failed: {output[:300]}"
                self.save_job(job)
                return job

            previous = job.status
            state = kernel_state(output, job.kernel_id)
            if state == JobStatus.COMPLETE:
                job.status = JobStatus.COMPLETE
                if not job.completed_at:
                    job.completed_at = utc_now_iso()
            elif state in (JobStatus.RUNNING, JobStatus.QUEUED):
                job.status = state
                if state == JobStatus.RUNNING and not job.started_at:
                    job.started_at = utc_now_iso()
            elif state == JobStatus.ERROR:
                job.status = JobStatus.ERROR
                job.error_message = output
                if not job.completed_at:
                    job.completed_at = utc_now_iso()
            elif state == JobStatus.CANCELLED:
                job.status = JobStatus.CANCELLED
                if not job.completed_at:
                    job.completed_at = utc_now_iso()

            transitions: list[tuple[str, str]] = []
            if job.status != previous and previous != JobStatus.DOWNLOADED:
                if job.status == JobStatus.QUEUED:
                    transitions.append((
                        "KAGGLE_QUEUED",
                        f"Kaggle placed {job.kernel_id} in its execution queue.",
                    ))
                elif job.status == JobStatus.RUNNING:
                    transitions.append((
                        "RUNNING",
                        f"Kernel {job.kernel_id} is now running on Kaggle.",
                    ))
                elif job.status == JobStatus.COMPLETE:
                    transitions.append(("COMPLETE", f"Kernel {job.kernel_id} finished successfully."))
                elif job.status == JobStatus.ERROR:
                    transitions.append(("ERROR", f"Kernel {job.kernel_id} failed: {output[:500]}"))
                elif job.status == JobStatus.CANCELLED:
                    transitions.append(("CANCELLED", f"Kernel {job.kernel_id} was cancelled."))

            job.last_log_snippet = output
            if job.status in _FINISHED and job.runtime_seconds is None:
                self._record_runtime(job)
            self.save_job(job)

            # Recover a missed push acknowledgement event after a process restart.
            if job.submission_phase == "acknowledged":
                version = (f" Kaggle version {job.remote_version_after}."
                           if job.remote_version_after else "")
                self._notify_once(
                    "PUSHED",
                    job,
                    f"Kaggle accepted the notebook push for {job.kernel_id}.{version} "
                    "Waiting for Kaggle to schedule execution.",
                )
            for event_type, message in transitions:
                self._notify_once(event_type, job, message)

        except Exception as e:
            job.last_log_snippet = f"Status check error: {e}"
            self.save_job(job)

        return job

    def get_logs(self, job_id: str, follow: bool = False) -> str:
        """Fetch kernel logs via `kaggle kernels logs`."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")

        if job.remote_version_source == "operator_attestation":
            return (
                f"Logs are unavailable for manually reconciled version "
                f"{job.remote_version_after}: the current Kaggle CLI logs command "
                "addresses the latest kernel version, not a pinned version."
            )

        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise ValueError(f"Account '{job.account_id}' not found")

        cmd = ["kernels", "logs", job.kernel_id]
        if follow:
            cmd.append("-f")

        try:
            proc = self.account_manager.run_kaggle(account, cmd, timeout=60)
            logs = proc.stdout or proc.stderr or ""
            # Update last snippet
            lines = logs.strip().splitlines()
            if lines:
                job.last_log_snippet = "\n".join(lines[-10:])
                if job.status in _FINISHED and job.runtime_seconds is None:
                    self._record_runtime(job, logs)
                self.save_job(job)
            return logs
        except Exception as e:
            return f"Error fetching logs: {e}"

    def download_outputs(
        self,
        job_id: str,
        output_dir: str | Path | None = None,
    ) -> str:
        """Download output files from Kaggle to local disk."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")

        if job.remote_version_source == "operator_attestation":
            raise ValueError(
                f"Cannot download outputs for manually reconciled version "
                f"{job.remote_version_after}: the current Kaggle CLI output command "
                "addresses the latest kernel version, not a pinned version."
            )

        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise ValueError(f"Account '{job.account_id}' not found")

        target_dir = Path(output_dir or self.outputs_dir / job.kernel_slug).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        proc = self.account_manager.run_kaggle(
            account, ["kernels", "output", job.kernel_id, "-p", str(target_dir), "-o"],
            timeout=1800,
        )

        if proc.returncode == 0:
            job.output_dir = str(target_dir)
            job.status = JobStatus.DOWNLOADED
            self.save_job(job)
            self._notify("DOWNLOADED", job, f"Outputs of {job.kernel_id} downloaded to {target_dir}.")
            return str(target_dir)
        else:
            err = proc.stderr or proc.stdout
            raise RuntimeError(f"Failed to download outputs: {err}")

    def stop_job(self, job_id: str, save_outputs: bool = True,
                 save_dir: str | Path | None = None) -> dict[str, Any]:
        """
        Stop a QUEUED/RUNNING run by deleting its kernel on Kaggle.

        Kaggle has no public "cancel run" call (`kaggle kernels` has no cancel
        command, and the SDK's cancel-session call needs a session id that no
        endpoint returns), so deleting the kernel is the only way to end the
        session from here. That also deletes the kernel's earlier versions and
        their outputs on Kaggle. With `save_outputs`, whatever output Kaggle still
        serves for the kernel is downloaded first, best effort (a running session's
        own files only exist once it ends, so this is usually an earlier version's).

        Returns {"stopped", "job", "kernel_deleted", "saved_outputs", "warnings"}.
        `stopped` is False, and nothing is deleted, when Kaggle reports that the run
        already ended. Raises ValueError for jobs that can't be stopped and
        RuntimeError when Kaggle refuses the delete (the job is then unchanged).
        """
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")
        if job.remote_version_source == "operator_attestation":
            raise ValueError(
                f"Cannot stop manually reconciled version {job.remote_version_after}: "
                "kernel deletion is not scoped to an exact Kaggle version."
            )
        if job.status not in STOPPABLE:
            raise ValueError(f"Job {job.id} is {job.status}; only SUBMITTED, QUEUED or RUNNING runs can be "
                             "stopped.")
        if self._superseded(job):
            raise ValueError(f"{job.kernel_id} was pushed again after job {job.id}, so the session "
                             "on Kaggle belongs to the newer job. Stop that one instead.")
        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise ValueError(f"Account '{job.account_id}' for job not found")

        # The run may have ended since the last poll; deleting it then would only
        # destroy finished outputs.
        job = self.check_status(job.id)
        if job.status not in STOPPABLE:
            return {"stopped": False, "job": job.to_dict(), "kernel_deleted": None,
                    "saved_outputs": None,
                    "warnings": [f"The run already ended on Kaggle ({job.status}); "
                                 "nothing was deleted."]}

        warnings: list[str] = []
        saved = self._save_before_stop(job, account, save_dir) if save_outputs else None
        lost = [j.id for j in self.list_jobs(limit=100_000)
                if j.kernel_id == job.kernel_id and j.id != job.id and j.status == JobStatus.COMPLETE]
        if lost:
            warnings.append("Outputs of earlier runs of this kernel that were never downloaded are "
                            "gone from Kaggle: " + ", ".join(lost))

        try:
            proc = self.account_manager.run_kaggle(
                account, ["kernels", "delete", job.kernel_id, "-y"], timeout=120)
        except Exception as e:
            raise RuntimeError(f"Could not run `kaggle kernels delete`: {e}") from e
        out = ((proc.stdout or "") + (proc.stderr or "")).strip()
        if proc.returncode != 0 or ("error" in out.lower() and "deleted" not in out.lower()):
            raise RuntimeError(f"Kaggle did not delete {job.kernel_id}, so the run is still going: "
                               f"{out[:500] or 'no output'}")

        now = utc_now_iso()
        with self._lock, self.storage.transaction():
            job = self.get_job(job.id) or job
            job.status = JobStatus.CANCELLED
            job.stopped_at = now
            job.completed_at = job.completed_at or now
            job.error_message = (f"Stopped with `kfleet run stop`: kernel {job.kernel_id} was "
                                 "deleted on Kaggle.")
            self.save_job(job)
        self._notify_once("CANCELLED", job, f"Kernel {job.kernel_id} was stopped (kernel deleted).")
        return {"stopped": True, "job": job.to_dict(), "kernel_deleted": job.kernel_id,
                "saved_outputs": saved, "warnings": warnings}

    def _save_before_stop(self, job: JobRecord, account: Account,
                          save_dir: str | Path | None) -> dict[str, Any]:
        """Best-effort `kernels output` into a fresh folder before the kernel is deleted."""
        target = Path(save_dir or self.outputs_dir / job.kernel_slug / f"before-stop-{job.id}")
        target = target.resolve()
        result: dict[str, Any] = {"output_dir": None, "files": [], "message": ""}
        try:
            target.mkdir(parents=True, exist_ok=True)
            proc = self.account_manager.run_kaggle(
                account, ["kernels", "output", job.kernel_id, "-p", str(target), "-o"], timeout=600)
            files = sorted(str(p.relative_to(target)) for p in target.rglob("*") if p.is_file())
        except Exception as e:
            proc, files = None, []
            result["message"] = f"Could not download outputs: {e}"
        if files:
            result.update(output_dir=str(target), files=files,
                          message=f"Saved {len(files)} file(s) Kaggle still had for this kernel.")
        else:
            try:
                target.rmdir()
            except OSError:
                pass
            if not result["message"]:
                detail = ((proc.stderr or proc.stdout or "").strip()[:200] if proc else "")
                result["message"] = ("Kaggle had no output files for this kernel yet."
                                     + (f" ({detail})" if detail and proc.returncode != 0 else ""))
        return result

    def run_job_sync(
        self,
        job_id: str,
        watch: bool = False,
        auto_download: bool = True,
        poll_interval: int = 10,
        timeout: int = 12 * 3600,
        push: bool = True,
    ) -> JobRecord:
        """
        Optionally push, then optionally monitor the job until completion.

        Pass push=False for a job that was already pushed: every push starts
        a NEW run on Kaggle and spends GPU quota again. `timeout` only bounds
        how long this process watches; the kernel keeps running regardless.
        """
        if push:
            job = self.push_job(job_id)
        else:
            job = self.get_job(job_id)
            if job is None:
                raise ValueError(f"Job '{job_id}' not found")
        if job.status in (JobStatus.ERROR, JobStatus.UNKNOWN) or not watch:
            return job

        start_time = time.time()
        while time.time() - start_time < timeout:
            time.sleep(poll_interval)
            job = self.check_status(job_id)
            if job.status in [
                JobStatus.COMPLETE, JobStatus.ERROR,
                JobStatus.CANCELLED, JobStatus.UNKNOWN,
            ]:
                break

        if auto_download and job.status == JobStatus.COMPLETE:
            try:
                self.download_outputs(job_id)
                job = self.get_job(job_id) or job
            except Exception:
                pass

        return job

    def run_job_async(
        self,
        job_id: str,
        auto_download: bool = True,
        poll_interval: int = 10,
        timeout: int = 12 * 3600,
        push: bool = False,
    ) -> threading.Thread:
        """
        Monitor (and, with push=True, first push) a job in a daemon thread.

        Defaults to push=False: callers push synchronously first so they can
        report push errors, and a second push would start a duplicate run.
        """
        thread = threading.Thread(
            target=self.run_job_sync,
            args=(job_id, True, auto_download, poll_interval, timeout, push),
            daemon=True,
        )
        thread.start()
        return thread
