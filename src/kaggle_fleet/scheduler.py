"""
Persistent run queue for KaggleFleet (`kfleet queue ...`, `/api/queue`).

Queued runs live in `<state dir>/queue.json`, guarded by
`StorageEngine.transaction()`. Nothing is pushed when a run is queued: a
worker (`kfleet worker`, or the one inside `kfleet serve`) calls
`JobQueue.dispatch_ready()` on every tick and pushes the items whose turn has
come.

Kaggle safety rules enforced by the dispatcher:

* An account never gets more than `config.MAX_ACCELERATOR_SESSIONS` active
  accelerator runs. Items wait for a free session instead of being pushed.
* A push that Kaggle explicitly rejects for a temporary reason (session
  limit, rate limit, quota) goes back to PENDING with exponential backoff.
  Anything else, including a push whose outcome is unknown (timeout, crash),
  is FAILED and never retried automatically, so a live run is never pushed
  twice.
* An item is claimed (DISPATCHING) inside a storage transaction before it is
  pushed, so two processes can never push the same item.
"""

from __future__ import annotations

import os
import socket
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from . import config
from .kaggle_runner import (
    AUTO_ACCOUNT_VALUES,
    KaggleRunner,
    PreflightError,
    empty_usage,
    quota_info,
    run_kind,
)
from .models import JobRecord, JobStatus, QueueItem, QueueState, RunOptions, utc_now_iso

ON_FAILURE_CHOICES = ("stop", "continue")

# Push rejections worth retrying later. Matched case-insensitively against the
# Kaggle CLI's message for a push it refused (it reports these on stdout).
TRANSIENT_PUSH_ERRORS = (
    "maximum batch gpu session",
    "maximum batch tpu session",
    "session count",
    "too many requests",
    "rate limit",
    "429",
    "quota",
)
RETRY_BASE_SECONDS = 120
RETRY_MAX_SECONDS = 3600
MAX_PUSH_ATTEMPTS = 8

_DONE = (JobStatus.COMPLETE, JobStatus.DOWNLOADED)
_FAILED = (JobStatus.ERROR, JobStatus.CANCELLED)
_ACTIVE = (JobStatus.QUEUED, JobStatus.RUNNING)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def retry_delay(attempts: int) -> int:
    """Seconds to wait before push attempt number `attempts + 1`."""
    return min(RETRY_MAX_SECONDS, RETRY_BASE_SECONDS * 2 ** max(0, attempts - 1))


def is_transient_rejection(message: str | None) -> bool:
    text = (message or "").lower()
    return any(marker in text for marker in TRANSIENT_PUSH_ERRORS)


class JobQueue:
    """The persistent queue plus the dispatcher a worker runs every tick."""

    def __init__(self, runner: KaggleRunner) -> None:
        self.runner = runner
        self.storage = runner.storage
        self.owner = f"{socket.gethostname()}:{os.getpid()}"

    # -- persistence -----------------------------------------------------------

    def _load(self) -> list[QueueItem]:
        return [QueueItem.from_dict(d) for d in self.storage.load_queue().get("items", [])]

    def _save_all(self, items: list[QueueItem]) -> None:
        self.storage.save_queue({"items": [i.to_dict() for i in items]})

    def _update(self, item: QueueItem) -> None:
        item.updated_at = utc_now_iso()
        with self.storage.transaction():
            items = self._load()
            for idx, existing in enumerate(items):
                if existing.id == item.id:
                    items[idx] = item
                    break
            else:
                items.append(item)
            self._save_all(items)

    def _update_if_pending(self, item: QueueItem) -> bool:
        """
        Save `item` only if the stored copy is still PENDING, so a dispatcher
        working from a slightly old snapshot can't undo a concurrent
        `queue cancel` / `queue clear --pending`.
        """
        item.updated_at = utc_now_iso()
        with self.storage.transaction():
            items = self._load()
            for idx, existing in enumerate(items):
                if existing.id == item.id:
                    if existing.state != QueueState.PENDING:
                        return False
                    items[idx] = item
                    self._save_all(items)
                    return True
        return False

    @staticmethod
    def _order(item: QueueItem) -> tuple[int, str]:
        return (-item.priority, item.created_at)

    def list(self, include_finished: bool = True) -> list[QueueItem]:
        """Items in dispatch order (priority, then age)."""
        items = self._load()
        if not include_finished:
            items = [i for i in items if i.state in QueueState.OPEN]
        return sorted(items, key=self._order)

    def get(self, item_id: str) -> QueueItem | None:
        for item in self._load():
            if item.id == item_id:
                return item
        return None

    def public(self, item: QueueItem) -> dict[str, Any]:
        """Item as JSON, with the status of its Kaggle job when it has one."""
        d = item.to_dict()
        job = self.runner.get_job(item.job_id) if item.job_id else None
        d["notebook"] = item.options.get("notebook")
        d["account"] = item.options.get("account_id") or None
        d["job_status"] = job.status if job else None
        d["job_username"] = job.username if job else None
        return d

    # -- adding and removing ---------------------------------------------------

    def add(
        self,
        options: RunOptions,
        depends_on: list[str] | None = None,
        on_failure: str = "stop",
        priority: int = 0,
        attach_outputs: bool = False,
        max_runtime: int | None = None,
    ) -> QueueItem:
        """
        Validate and queue a run. The notebook and every dependency must
        exist, an explicit account must be known, and the notebook-level
        preflight checks must pass (account checks happen at dispatch time).
        Raises ValueError / PreflightError / FileNotFoundError.
        """
        if on_failure not in ON_FAILURE_CHOICES:
            raise ValueError(f"on_failure must be one of {', '.join(ON_FAILURE_CHOICES)}.")
        nb_info, nb_data = self.runner.notebook_manager.inspect_notebook(options.notebook)
        checks = self.runner.preflight_check(options, account=None, nb_data=nb_data)
        if any(c["level"] == "error" for c in checks):
            raise PreflightError(checks)

        opts = RunOptions.from_dict(options.to_dict())
        opts.notebook = nb_info.path          # absolute, so a worker in another directory finds it
        opts.watch = False
        account_ref = (opts.account_id or "").strip()
        if account_ref and account_ref.lower() in AUTO_ACCOUNT_VALUES:
            opts.account_id = "auto"
        elif account_ref:
            account = self.runner.account_manager.get_account(account_ref)
            if not account:
                raise ValueError(f"Account '{account_ref}' not found.")
            opts.account_id = account.id
        else:
            opts.account_id = None            # the active account at dispatch time

        deps: list[str] = []
        for ref in depends_on or []:
            ref = ref.strip()
            if not ref:
                continue
            target = self.get(ref)
            if target is not None:
                deps.append(target.id)
                continue
            job = self.runner.get_job(ref)
            if job is None:
                raise ValueError(f"--after '{ref}' is neither a queued item nor a known job.")
            deps.append(job.id)
        if attach_outputs and not deps:
            raise ValueError("--attach-outputs needs at least one --after dependency.")

        slug = (opts.slug or nb_info.slug)[:12]
        item = QueueItem(
            id=f"q_{time.strftime('%Y%m%d_%H%M%S')}_{slug}_{uuid.uuid4().hex[:4]}",
            options=opts.to_dict(),
            depends_on=list(dict.fromkeys(deps)),
            on_failure=on_failure,
            priority=int(priority or 0),
            attach_outputs=attach_outputs,
            max_runtime=int(max_runtime) if max_runtime else None,
        )
        self._update(item)
        return item

    def cancel(self, item_id: str) -> QueueItem:
        """Cancel a PENDING item. Runs already on Kaggle can only be stopped on kaggle.com."""
        with self.storage.transaction():
            items = self._load()
            for item in items:
                if item.id != item_id:
                    continue
                if item.state != QueueState.PENDING:
                    hint = (" It is already on Kaggle; stop it on kaggle.com."
                            if item.state in (QueueState.DISPATCHED, QueueState.DISPATCHING) else "")
                    raise ValueError(f"Queue item '{item_id}' is {item.state}, not PENDING.{hint}")
                item.state = QueueState.CANCELLED
                item.updated_at = utc_now_iso()
                self._save_all(items)
                return item
        raise LookupError(f"Queue item '{item_id}' not found.")

    def clear(self, pending: bool = False) -> dict[str, int]:
        """
        Drop finished items (DISPATCHED, FAILED, SKIPPED, CANCELLED) from the
        queue. With `pending=True`, also cancel and drop every PENDING item.
        Job history in jobs.json is not touched.
        """
        with self.storage.transaction():
            items = self._load()
            keep, removed, cancelled = [], 0, 0
            for item in items:
                if item.state == QueueState.DISPATCHING:
                    keep.append(item)
                elif item.state == QueueState.PENDING:
                    if pending:
                        cancelled += 1
                    else:
                        keep.append(item)
                else:
                    removed += 1
            self._save_all(keep)
        return {"removed": removed, "cancelled": cancelled, "remaining": len(keep)}

    # -- dependency resolution ---------------------------------------------------

    def _dep_state(self, ref: str, items: dict[str, QueueItem]) -> tuple[str, JobRecord | None, str]:
        """('done' | 'waiting' | 'failed', job, reason) for one dependency."""
        if ref in items:
            dep = items[ref]
            if dep.state in QueueState.OPEN:
                return "waiting", None, f"waiting for queued {ref}"
            if dep.state != QueueState.DISPATCHED or not dep.job_id:
                return "failed", None, f"{ref} is {dep.state}"
            ref = dep.job_id
        job = self.runner.get_job(ref)
        if job is None:
            return "failed", None, f"job {ref} is missing from history"
        if job.status in _DONE:
            return "done", job, ""
        if job.status in _FAILED:
            return "failed", job, f"{job.id} ended {job.status}"
        return "waiting", job, f"waiting for {job.id} ({job.status})"

    def dependencies(self, item: QueueItem, items: dict[str, QueueItem] | None = None
                     ) -> tuple[str, list[JobRecord], str]:
        """('ready' | 'waiting' | 'blocked', finished dependency jobs, reason)."""
        items = items if items is not None else {i.id: i for i in self._load()}
        jobs: list[JobRecord] = []
        waiting: list[str] = []
        failed: list[str] = []
        for ref in item.depends_on:
            state, job, reason = self._dep_state(ref, items)
            if state == "waiting":
                waiting.append(reason)
            elif state == "failed":
                failed.append(reason)
            if job is not None and state != "waiting":
                jobs.append(job)
        if failed and item.on_failure == "stop":
            return "blocked", jobs, "dependency failed: " + "; ".join(failed)
        if waiting:
            return "waiting", jobs, "; ".join(waiting)
        return "ready", jobs, ""

    # -- dispatching -----------------------------------------------------------

    def recover(self) -> list[str]:
        """
        Settle items left DISPATCHING by a worker that died mid-push. Call it
        only while holding the worker lock, when no other dispatcher runs.
        """
        fixed: list[str] = []
        for item in self.list():
            if item.state != QueueState.DISPATCHING:
                continue
            jobs = [j for j in self.runner.list_jobs(limit=100_000)
                    if j.queue_item_id == item.id and j.id not in item.attempt_job_ids]
            job = jobs[0] if jobs else None
            if job is None:
                item.state = QueueState.PENDING          # nothing was staged or pushed
            elif job.started_at:
                item.state, item.job_id = QueueState.DISPATCHED, job.id
            else:
                msg = ("The worker stopped while this run was being pushed, so it is unknown "
                       "whether Kaggle started it. Check kaggle.com before queueing it again.")
                item.state, item.job_id, item.last_error = QueueState.FAILED, job.id, msg
                if job.status in _ACTIVE:
                    job.status, job.error_message = JobStatus.ERROR, msg
                    self.runner.save_job(job)
            item.claimed_by = None
            self._update(item)
            fixed.append(item.id)
        return fixed

    def _claim(self, item_id: str) -> QueueItem | None:
        with self.storage.transaction():
            items = self._load()
            for item in items:
                if item.id == item_id and item.state == QueueState.PENDING:
                    item.state = QueueState.DISPATCHING
                    item.claimed_by = self.owner
                    item.updated_at = utc_now_iso()
                    self._save_all(items)
                    return item
        return None

    def _wait(self, item: QueueItem, reason: str) -> None:
        """Leave the item PENDING, recording why (written only when the reason changes)."""
        if item.last_error != reason:
            item.last_error = reason
            self._update_if_pending(item)

    def _fail(self, item: QueueItem, reason: str, state: str = QueueState.FAILED,
              job: JobRecord | None = None) -> None:
        claimed = item.state == QueueState.DISPATCHING        # we own it; nobody else may change it
        item.state, item.last_error, item.claimed_by = state, reason, None
        if claimed:
            self._update(item)
        elif not self._update_if_pending(item):
            return                                              # cancelled meanwhile
        self._notify_item(item, reason, job)

    def _notify_item(self, item: QueueItem, message: str, job: JobRecord | None) -> None:
        notifier = self.runner.notifier
        if not notifier:
            return
        try:
            from .notifications import NotificationEvent
            notifier.send(NotificationEvent(
                event_type="ERROR",
                message=f"Queued run {item.id} ({os.path.basename(item.options.get('notebook', ''))}) "
                        f"was not started: {message}",
                job_id=job.id if job else None,
                kernel_slug=job.kernel_slug if job else None,
                username=job.username if job else None,
            ))
        except Exception:
            pass

    def _pick_account(self, item: QueueItem, options: RunOptions, dep_jobs: list[JobRecord]
                      ) -> tuple[Any, str | None, bool]:
        """(account or None, reason to wait or fail, is_permanent_failure)."""
        mgr = self.runner.account_manager
        requested = options.account_id
        if item.attach_outputs and dep_jobs:
            owners = {j.account_id for j in dep_jobs}
            if len(owners) > 1:
                return None, ("--attach-outputs needs every dependency on one account; they ran on "
                              + ", ".join(sorted({j.username for j in dep_jobs})) + "."), True
            owner = mgr.get_account(owners.pop())
            if owner is None:
                return None, "The dependency's account no longer exists.", True
            if requested and requested != "auto" and requested != owner.id:
                return None, (f"--attach-outputs: the dependency ran on '{owner.username}', but this run "
                              "asks for another account. Kaggle kernels are private, so outputs can "
                              "only be attached on the same account."), True
            account = owner
        elif requested == "auto":
            try:
                return self.runner.select_best_account(options), None, False
            except ValueError as e:
                return None, str(e), False
        else:
            account = mgr.get_account(requested) if requested else mgr.get_active_account()
            if account is None:
                return None, (f"Account '{requested}' no longer exists." if requested
                              else "No active account."), True
        usage = self.runner.gpu_usage_by_account().get(account.id, empty_usage())
        if run_kind(options) and usage["active_jobs"] >= config.MAX_ACCELERATOR_SESSIONS:
            return None, (f"Waiting for a free session on '{account.username}' "
                          f"({usage['active_jobs']} active)."), False
        return account, None, False

    def dispatch_ready(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """
        Push every PENDING item whose dependencies are met and whose account
        has a free session. Returns one event dict per item that changed.
        """
        now = now or _now()
        events: list[dict[str, Any]] = []
        for item in self.list(include_finished=False):
            if item.state != QueueState.PENDING:
                continue
            retry_at = _parse(item.next_attempt_at)
            if retry_at is not None and retry_at > now:
                continue
            index = {i.id: i for i in self._load()}
            state, dep_jobs, reason = self.dependencies(item, index)
            if state == "blocked":
                self._fail(item, reason, state=QueueState.SKIPPED)
                events.append({"item_id": item.id, "event": "skipped", "reason": reason})
                continue
            if state == "waiting":
                self._wait(item, reason)
                continue

            options = RunOptions.from_dict(item.options)
            account, reason, permanent = self._pick_account(item, options, dep_jobs)
            if account is None:
                if permanent:
                    self._fail(item, reason or "No account.")
                    events.append({"item_id": item.id, "event": "failed", "reason": reason})
                else:
                    self._wait(item, reason or "Waiting for an account.")
                continue
            events.append(self._push(item, options, account, dep_jobs, now))
        return events

    def _push(self, item: QueueItem, options: RunOptions, account: Any,
              dep_jobs: list[JobRecord], now: datetime) -> dict[str, Any]:
        claimed = self._claim(item.id)
        if claimed is None:
            return {"item_id": item.id, "event": "skipped_claimed"}
        item = claimed
        auto = options.account_id == "auto"
        options.account_id = account.id
        if item.attach_outputs:
            sources = list(options.kernel_sources) + [j.kernel_id for j in dep_jobs]
            options.kernel_sources = list(dict.fromkeys(sources))

        try:
            job = self.runner.submit_job(options, queue_item_id=item.id)
        except PreflightError as e:
            codes = {c["code"] for c in e.checks if c["level"] == "error"}
            if codes and codes <= {"quota_exhausted", "account_busy"}:
                # Not the notebook's fault: wait for a session, or for the weekly reset.
                item.state, item.claimed_by, item.last_error = QueueState.PENDING, None, str(e)
                if "quota_exhausted" in codes:
                    item.next_attempt_at = quota_info()["quota_reset_at"]
                self._update(item)
                return {"item_id": item.id, "event": "waiting", "reason": str(e)}
            self._fail(item, str(e))
            return {"item_id": item.id, "event": "failed", "reason": str(e)}
        except Exception as e:
            self._fail(item, f"Could not stage the run: {e}")
            return {"item_id": item.id, "event": "failed", "reason": str(e)}

        if auto:
            job.auto_routed = True
            self.runner.save_job(job)
        item.job_id = job.id
        self._update(item)

        job = self.runner.push_job(job.id, accelerator=job.accelerator, timeout=item.max_runtime,
                                   notify_rejection=False)
        if job.status != JobStatus.ERROR:
            item.state, item.claimed_by, item.last_error = QueueState.DISPATCHED, None, None
            item.next_attempt_at = None
            self._update(item)
            return {"item_id": item.id, "event": "dispatched", "job_id": job.id,
                    "username": job.username}

        item.attempts += 1
        message = job.error_message or "push failed"
        if job.exit_code is not None and is_transient_rejection(message) \
                and item.attempts < MAX_PUSH_ATTEMPTS:
            delay = retry_delay(item.attempts)
            item.attempt_job_ids.append(job.id)
            item.state, item.claimed_by, item.job_id = QueueState.PENDING, None, None
            item.last_error = f"Kaggle rejected the push (attempt {item.attempts}): {message}"
            item.next_attempt_at = (now + timedelta(seconds=delay)).isoformat()
            self._update(item)
            return {"item_id": item.id, "event": "retry", "job_id": job.id,
                    "retry_in_seconds": delay, "reason": message}
        if job.exit_code is None:
            message += (" The push outcome is unknown, so it is not retried automatically. "
                        "Check kaggle.com before queueing it again.")
        self._fail(item, message, job=job)
        return {"item_id": item.id, "event": "failed", "job_id": job.id, "reason": message}

    # -- summaries -------------------------------------------------------------

    def is_drained(self) -> bool:
        """True when nothing is waiting to be pushed and no queued run is still on Kaggle."""
        for item in self._load():
            if item.state in QueueState.OPEN:
                return False
            if item.state == QueueState.DISPATCHED and item.job_id:
                job = self.runner.get_job(item.job_id)
                if job is not None and job.status in _ACTIVE:
                    return False
        return True

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for item in self._load():
            out[item.state] = out.get(item.state, 0) + 1
        return out
