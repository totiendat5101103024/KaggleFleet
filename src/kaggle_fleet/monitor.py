"""
Live monitor helpers.

Polling is deliberately thin: `KaggleRunner.check_status` already keeps the
last known status when a query fails. This module classifies responses and
exposes a stable snapshot for the CLI/API, including an `uncertain` flag.
A network error is never interpreted as COMPLETE.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from .kaggle_runner import KaggleRunner
from .models import JobRecord, JobStatus, utc_now_iso

KNOWN_STATUSES = {
    JobStatus.SUBMITTED,
    JobStatus.STAGING,
    JobStatus.QUEUED,
    JobStatus.RUNNING,
    JobStatus.COMPLETE,
    JobStatus.ERROR,
    JobStatus.CANCELLED,
    JobStatus.DOWNLOADED,
    JobStatus.UNKNOWN,
}


def classify_status_text(text: str) -> str | None:
    """Map a `kaggle kernels status` line to a JobStatus, or None if unknown."""
    lower = (text or "").lower()
    if "complete" in lower or "has completed" in lower:
        return JobStatus.COMPLETE
    if "running" in lower or "is running" in lower:
        return JobStatus.RUNNING
    if "queue" in lower or "is queued" in lower:
        return JobStatus.QUEUED
    if "fail" in lower or "error" in lower:
        return JobStatus.ERROR
    if "cancel" in lower:
        return JobStatus.CANCELLED
    return None


@dataclass
class MonitorSnapshot:
    job_id: str
    status: str
    uncertain: bool
    last_checked_at: str | None
    last_log_snippet: str | None
    error_message: str | None
    is_terminal: bool
    remote_version: str | None = None
    remote_version_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "uncertain": self.uncertain,
            "last_checked_at": self.last_checked_at,
            "last_log_snippet": self.last_log_snippet,
            "error_message": self.error_message,
            "is_terminal": self.is_terminal,
            "remote_version": self.remote_version,
            "remote_version_source": self.remote_version_source,
            "version_pinned": bool(
                self.remote_version and self.remote_version_source == "push_ack"
            ),
            "note": (
                "Status is uncertain: the last Kaggle query failed or returned "
                "an unrecognized answer. Inspect Kaggle before retrying."
                if self.uncertain else None
            ),
        }


def snapshot_job(job: JobRecord) -> MonitorSnapshot:
    return MonitorSnapshot(
        job_id=job.id,
        status=job.status,
        uncertain=bool(job.status_uncertain or job.status == JobStatus.UNKNOWN),
        last_checked_at=job.last_checked_at,
        last_log_snippet=job.last_log_snippet,
        error_message=job.error_message,
        is_terminal=job.status in (
            JobStatus.COMPLETE, JobStatus.DOWNLOADED, JobStatus.ERROR, JobStatus.CANCELLED
        ),
        remote_version=job.remote_version_after,
        remote_version_source=job.remote_version_source,
    )


class MonitorStatusProvider(Protocol):
    """Injectable monitor backend; implementations must not guess unknown status."""

    def check_status(self, job_id: str) -> JobRecord:
        ...


class RunnerStatusProvider:
    """Explicit provider wrapper for the existing Kaggle CLI status path."""

    def __init__(self, runner: KaggleRunner) -> None:
        self.runner = runner

    def check_status(self, job_id: str) -> JobRecord:
        return self.runner.check_status(job_id)


class AccountRoutedStatusProvider:
    """Route monitor calls by the run's stored account id, without fallback."""

    def __init__(
        self,
        runner: KaggleRunner,
        providers_by_account: Mapping[str, MonitorStatusProvider],
    ) -> None:
        self.runner = runner
        self.providers_by_account = dict(providers_by_account)
        if not self.providers_by_account or any(
            not str(account_id).strip() for account_id in self.providers_by_account
        ):
            raise ValueError("At least one non-empty account id and status provider are required.")

    def check_status(self, job_id: str) -> JobRecord:
        job = self.runner.get_job(job_id)
        if job is None:
            raise ValueError(f"Job '{job_id}' not found.")
        provider = self.providers_by_account.get(job.account_id)
        if provider is not None and job.run_origin == "external":
            # External jobs have no push acknowledgement to bind an MCP
            # version. Use the same account-isolated Kaggle CLI status path
            # used for other non-MCP accounts; internal MCP jobs stay pinned.
            return RunnerStatusProvider(self.runner).check_status(job_id)
        if provider is None:
            job.status = JobStatus.UNKNOWN
            job.status_uncertain = True
            job.error_message = (
                "No monitor backend is configured for this run's KaggleFleet account. "
                "Select the matching account connection before polling."
            )
            job.last_checked_at = utc_now_iso()
            self.runner.save_job(job)
            return job
        return provider.check_status(job_id)


class MCPStatusProvider:
    """Persist a read-only MCP status result behind the exact recorded version.

    A missing version, version drift, malformed response, or transport failure
    becomes UNKNOWN. This provider never falls back to the Kaggle CLI, because
    mixing sources in one poll would make the result's provenance ambiguous.
    """

    def __init__(self, runner: KaggleRunner, client: Any, *, account_id: str) -> None:
        if not str(account_id).strip():
            raise ValueError("MCP status provider requires an explicit Kaggle account_id.")
        self.runner = runner
        self.client = client
        self.account_id = str(account_id)

    def check_status(self, job_id: str) -> JobRecord:
        job = self.runner.get_job(job_id)
        if job is None:
            raise ValueError(f"Job '{job_id}' not found.")
        previous_status = job.status

        if job.account_id != self.account_id:
            job.status = JobStatus.UNKNOWN
            job.status_uncertain = True
            job.error_message = (
                "The configured Kaggle MCP connection does not belong to this run's account. "
                "Select the matching account connection before monitoring."
            )
        elif not job.remote_version_after:
            job.status = JobStatus.UNKNOWN
            job.status_uncertain = True
            job.error_message = (
                "MCP monitoring requires the exact Kaggle version recorded for this run. "
                "Reconcile the run before polling again."
            )
        elif job.remote_version_source != "push_ack":
            # Older records could store an operator-selected version in the
            # run-version field. Preserve it only as output-selection metadata;
            # it must never be used to identify the status of this run.
            if not job.output_version_selected:
                job.output_version_selected = str(job.remote_version_after)
            job.remote_version_after = None
            job.remote_version_source = None
            job.status = JobStatus.UNKNOWN
            job.status_uncertain = True
            job.error_message = (
                "MCP monitoring requires a version confirmed by Kaggle push acknowledgement. "
                "The prior manually selected version is retained for output access only."
            )
        else:
            try:
                result = self.client.get_status_for_version(
                    job.username, job.kernel_slug, job.remote_version_after
                )
            except Exception:
                # Do not expose transport exceptions or fall back to the CLI.
                job.status = JobStatus.UNKNOWN
                job.status_uncertain = True
                job.error_message = (
                    "Kaggle MCP could not provide a version-safe status. "
                    "Inspect the Kaggle run and reconcile before taking further action."
                )
            else:
                job.status = result.status
                job.status_uncertain = bool(result.uncertain or result.status == JobStatus.UNKNOWN)
                if result.failure_message:
                    job.error_message = str(result.failure_message)[:1000]
                elif result.status != JobStatus.ERROR and not job.status_uncertain:
                    job.error_message = None
                if result.status == JobStatus.RUNNING and not job.started_at:
                    job.started_at = utc_now_iso()
                if result.status in (
                    JobStatus.COMPLETE, JobStatus.ERROR, JobStatus.CANCELLED
                ) and not job.completed_at:
                    job.completed_at = utc_now_iso()

        job.last_checked_at = utc_now_iso()
        self.runner.save_job(job)
        self.runner.notify_status_transition(
            previous_status, job, output=job.error_message or ""
        )
        return job


class LiveMonitor:
    """Polls one job and returns a stable, uncertainty-aware snapshot."""

    def __init__(
        self,
        runner: KaggleRunner,
        status_provider: MonitorStatusProvider | None = None,
    ) -> None:
        self.runner = runner
        self.status_provider = status_provider

    def poll(self, job_id: str) -> MonitorSnapshot:
        if self.status_provider is None:
            job = self.runner.check_status(job_id)
        else:
            job = self.status_provider.check_status(job_id)
        return snapshot_job(job)

    def poll_many(self, job_ids: list[str]) -> list[MonitorSnapshot]:
        return [self.poll(job_id) for job_id in job_ids]
