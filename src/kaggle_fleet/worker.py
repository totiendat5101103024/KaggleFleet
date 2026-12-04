"""
Background worker for KaggleFleet: `kfleet worker`, and the same loop inside
`kfleet serve`.

Every tick the worker:

1. polls every job that is QUEUED or RUNNING on Kaggle (so a restart picks up
   where the last process stopped), which also records run times and sends
   notifications on status changes;
2. downloads the outputs of finished jobs that asked for it (`auto_download`);
3. pushes queued runs whose turn has come (see `scheduler.JobQueue`);
4. runs the sign-in watchdog and quota digest when they are due
   (see `watchdog.OpsWatchdog`);
5. writes a heartbeat to `<state dir>/worker.json`.

Only one worker per state directory runs at a time: it holds an exclusive
`fcntl` lock on `<state dir>/worker.lock` for its whole life. The lock is
released by the kernel if the process dies, so `worker_status()` can tell a
live worker from a stale heartbeat file.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:  # POSIX only
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

from . import __version__
from .kaggle_runner import KaggleRunner
from .models import JobStatus, utc_now_iso
from .scheduler import JobQueue

HEARTBEAT_FILE = "worker.json"
LOCK_FILE = "worker.lock"
DEFAULT_INTERVAL = 60          # seconds between ticks; AGENTS.md asks for >= 60 s between polls
MIN_INTERVAL = 10
MAX_DOWNLOAD_ATTEMPTS = 3
# Unattended downloads only for jobs that finished this recently. Older outputs
# may be gone, and a re-pushed slug would return a different run's files.
DOWNLOAD_WINDOW = timedelta(days=7)

_ACTIVE = (JobStatus.SUBMITTED, JobStatus.QUEUED, JobStatus.RUNNING)


class WorkerBusyError(RuntimeError):
    """Another worker already holds the lock for this state directory."""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _lock_held(base_dir: Path) -> bool | None:
    """True if some process holds the worker lock, None if this can't be told."""
    if fcntl is None:
        return None
    path = base_dir / LOCK_FILE
    if not path.exists():
        return False
    try:
        with open(path, "a+") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return False
    except OSError:
        return None


def worker_status(base_dir: Path, now: datetime | None = None) -> dict[str, Any]:
    """
    Whether a worker is running for this state directory, from the lock and
    the heartbeat file. Safe for `--json` and `/api/status` (no secrets).
    """
    base_dir = Path(base_dir)
    now = now or datetime.now(timezone.utc)
    try:
        beat = json.loads((base_dir / HEARTBEAT_FILE).read_text(encoding="utf-8"))
        if not isinstance(beat, dict):
            beat = {}
    except (OSError, ValueError):
        beat = {}

    held = _lock_held(base_dir)
    if held is None:                      # no flock: fall back to the pid
        pid = beat.get("pid")
        same_host = beat.get("host") == socket.gethostname()
        held = bool(beat.get("state") == "running" and isinstance(pid, int)
                    and same_host and _pid_alive(pid))

    age = None
    try:
        age = int((now - datetime.fromisoformat(beat["heartbeat_at"])).total_seconds())
    except (KeyError, TypeError, ValueError):
        pass
    interval = beat.get("interval") or DEFAULT_INTERVAL
    out: dict[str, Any] = {
        "running": bool(held),
        "pid": beat.get("pid") if held else None,
        "owner": beat.get("owner") if held else None,
        "started_at": beat.get("started_at") if held else None,
        "heartbeat_at": beat.get("heartbeat_at"),
        "heartbeat_age_seconds": age,
        "interval": interval,
        "stale": bool(held and age is not None and age > 3 * interval + 60),
        "last_tick": beat.get("last_tick"),
    }
    return out


class FleetWorker:
    """The reconcile / download / dispatch loop shared by `kfleet worker` and `kfleet serve`."""

    def __init__(
        self,
        runner: KaggleRunner,
        interval: int = DEFAULT_INTERVAL,
        auto_download: bool = True,
        dispatch: bool = True,
        owner: str = "worker",
        log: Callable[[str], None] | None = None,
        reload_notifier: bool = True,
        watchdog: bool = True,
        status_provider: Any | None = None,
        skip_auto_download_account_ids: tuple[str, ...] = (),
        discover_external_runs: bool = False,
        external_discovery_interval_seconds: int = 120,
    ) -> None:
        self.runner = runner
        self.storage = runner.storage
        self.base_dir = self.storage.base_dir
        self.interval = max(MIN_INTERVAL, int(interval))
        self.auto_download = auto_download
        self.dispatch = dispatch
        self.owner = owner
        self.log = log or (lambda msg: None)
        self.reload_notifier = reload_notifier
        self.queue = JobQueue(runner)
        self.queue.downloads_enabled = auto_download
        self.queue.max_download_attempts = MAX_DOWNLOAD_ATTEMPTS
        self.status_provider = status_provider
        self.external_discovery = None
        if discover_external_runs:
            from .external_runs import ExternalRunDiscovery
            self.external_discovery = ExternalRunDiscovery(
                runner, interval_seconds=external_discovery_interval_seconds
            )
        self.skip_auto_download_account_ids = frozenset(
            str(account_id).strip() for account_id in skip_auto_download_account_ids
            if str(account_id).strip()
        )
        self.queue.skip_output_download_account_ids = self.skip_auto_download_account_ids
        self.watchdog = None
        if watchdog:
            from .watchdog import OpsWatchdog
            self.watchdog = OpsWatchdog(runner)
        self.started_at: str | None = None
        self.ticks = 0
        self._lock_fh: Any = None
        self._download_failures: dict[str, int] = self.queue._download_failures   # shared view
        self._queue_busy = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle ---------------------------------------------------------------

    def acquire(self) -> None:
        """Take the single-worker lock. Raises WorkerBusyError if another worker has it."""
        if self._lock_fh is not None:
            return
        self.base_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.base_dir / LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o600)
        fh = os.fdopen(fd, "a+")
        if fcntl is not None:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                fh.close()
                st = worker_status(self.base_dir)
                who = f" ({st['owner']}, pid {st['pid']})" if st.get("pid") else ""
                raise WorkerBusyError(f"Another KaggleFleet worker is already running{who} "
                                      f"for {self.base_dir}.")
        self._lock_fh = fh

    def start(self) -> list[str]:
        """Acquire the lock, settle half-dispatched queue items and write the first heartbeat."""
        self.acquire()
        self.started_at = utc_now_iso()
        recovered = self.queue.recover() if self.dispatch else []
        for item_id in recovered:
            self.log(f"recovered interrupted queue item {item_id}")
        self._queue_busy = not self.queue.is_drained()
        self._heartbeat("running")
        return recovered

    def release(self) -> None:
        if self._lock_fh is None:
            return
        try:
            self._heartbeat("stopped")
        finally:
            try:
                if fcntl is not None:
                    fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock_fh.close()
                self._lock_fh = None

    def stop(self) -> None:
        """Ask a running loop to exit after its current tick."""
        self._stop.set()

    def run(self, max_ticks: int | None = None,
            on_tick: Callable[[dict[str, Any]], None] | None = None) -> None:
        """Tick until `stop()` (or `max_ticks`). Call `start()` first."""
        try:
            while not self._stop.is_set():
                summary = self.tick()
                if on_tick:
                    on_tick(summary)
                if max_ticks is not None and self.ticks >= max_ticks:
                    break
                self._stop.wait(self.interval)
        finally:
            self.release()

    def start_background(self) -> threading.Thread:
        """Start the loop in a daemon thread (used by `kfleet serve`). Raises WorkerBusyError."""
        self.start()
        self._thread = threading.Thread(target=self.run, name="kfleet-worker", daemon=True)
        self._thread.start()
        return self._thread

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # -- one tick --------------------------------------------------------------

    def tick(self) -> dict[str, Any]:
        self.ticks += 1
        summary: dict[str, Any] = {"at": utc_now_iso(), "polled": 0, "finished": [],
                                   "downloaded": [], "dispatch": [], "errors": []}
        if self.reload_notifier:
            # Pick up `kfleet notify ...` changes without a restart.
            from .notifications import get_notifier
            self.runner.notifier = get_notifier(self.base_dir / "notifications.json")

        retry_notifications = getattr(self.runner, "retry_pending_notifications", None)
        if callable(retry_notifications):
            try:
                # Retry durable notifications before discovering or polling more
                # runs. A previous send may have failed while the laptop was
                # offline or while Telegram/webhook was temporarily unavailable.
                summary["notifications_retried"] = retry_notifications()
            except Exception as exc:
                summary["errors"].append(f"notification retry: {type(exc).__name__}")

        if self.external_discovery is not None:
            try:
                discovery = self.external_discovery.scan()
                summary["external_discovery"] = discovery
                summary["errors"].extend(discovery.get("errors", []))
            except Exception as exc:
                summary["errors"].append(
                    f"external discovery: {type(exc).__name__}"
                )
        self._reconcile(summary)
        if self.auto_download:
            self._download_finished(summary)
        if self.dispatch:
            try:
                summary["dispatch"] = self.queue.dispatch_ready()
            except Exception as e:  # keep the loop alive
                summary["errors"].append(f"dispatch: {e}")
            for ev in summary["dispatch"]:
                self.log(_describe_dispatch(ev))
            self._check_pipelines(summary)
            self._check_queue_empty()
        if self.watchdog is not None:
            self._run_watchdog(summary)

        summary["queue"] = self.queue.counts()
        self._heartbeat("running", summary)
        return summary

    def _reconcile(self, summary: dict[str, Any]) -> None:
        for job in self.runner.list_jobs(limit=100_000):
            # An acknowledged submission is pollable before Kaggle confirms execution.
            if job.status not in _ACTIVE:
                continue
            if (
                not job.started_at
                and job.submission_phase != "acknowledged"
                and job.run_origin != "external"
            ):
                continue
            try:
                updated = (
                    self.status_provider.check_status(job.id)
                    if self.status_provider is not None
                    else self.runner.check_status(job.id)
                )
            except Exception as e:
                summary["errors"].append(f"{job.id}: {e}")
                continue
            summary["polled"] += 1
            if updated.status != job.status and updated.status not in _ACTIVE:
                summary["finished"].append({"job_id": job.id, "status": updated.status})
                self.log(f"{job.kernel_id} ({job.id}) -> {updated.status}")

    def _download_finished(self, summary: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc)
        jobs = self.runner.list_jobs(limit=100_000)          # newest first
        latest: dict[str, str] = {}
        for job in jobs:
            latest.setdefault(job.kernel_id, job.id)
        for job in jobs:
            if (job.status != JobStatus.COMPLETE or not job.auto_download or job.output_dir
                    or job.account_id in self.skip_auto_download_account_ids
                    or latest.get(job.kernel_id) != job.id
                    or self._download_failures.get(job.id, 0) >= MAX_DOWNLOAD_ATTEMPTS):
                continue
            try:
                done = datetime.fromisoformat(job.completed_at or "")
            except ValueError:
                continue
            if now - done > DOWNLOAD_WINDOW:
                continue
            try:
                out = self.runner.download_outputs(job.id, output_dir=job.download_dir)
            except Exception as e:
                n = self._download_failures[job.id] = self._download_failures.get(job.id, 0) + 1
                summary["errors"].append(f"download {job.id} (attempt {n}): {e}")
                self.log(f"download of {job.id} failed (attempt {n}/{MAX_DOWNLOAD_ATTEMPTS}): {e}")
                continue
            summary["downloaded"].append({"job_id": job.id, "output_dir": out})
            self.log(f"downloaded outputs of {job.kernel_id} to {out}")
            self._send_run_report(job.id)

    def _send_run_report(self, job_id: str) -> None:
        """A RUN_REPORT summary after an unattended download, when that event is enabled."""
        notifier = self.runner.notifier
        if not notifier or "RUN_REPORT" not in (getattr(notifier, "enabled_events", None) or []):
            return
        try:
            from .notifications import NotificationEvent, job_version_context
            from .run_reports import build_run_report, summary_text
            job = self.runner.get_job(job_id)
            if job is None:
                return
            notifier.send(NotificationEvent(
                event_type="RUN_REPORT", message=summary_text(build_run_report(self.runner, job)),
                job_id=job.id, kernel_slug=job.kernel_slug, username=job.username,
                kernel_url=f"https://www.kaggle.com/code/{job.kernel_id}",
                **job_version_context(job)))
        except Exception as e:  # a report must never break the loop
            self.log(f"run report for {job_id} failed: {e}")

    def _run_watchdog(self, summary: dict[str, Any]) -> None:
        try:
            result = self.watchdog.tick()
        except Exception as e:  # keep the loop alive
            summary["errors"].append(f"watchdog: {e}")
            return
        if result.get("auth_checks") or result.get("digest"):
            summary["watchdog"] = result
        for r in result.get("auth_checks", []):
            if r["status"] != r["previous_status"]:
                self.log(f"sign-in check: @{r['username']} is now {r['status']} ({r['message']})")
        if (result.get("digest") or {}).get("sent"):
            self.log("sent the weekly quota digest")

    def _check_pipelines(self, summary: dict[str, Any]) -> None:
        from .pipelines import PipelineManager

        try:
            finished = PipelineManager(self.runner).check_finished()
        except Exception as e:  # keep the loop alive
            summary["errors"].append(f"pipelines: {e}")
            return
        summary["pipelines_finished"] = [{"pipeline_id": r["id"], "state": r["state"]}
                                         for r in finished]
        for r in finished:
            self.log(f"pipeline {r['name']} ({r['id']}) finished {r['state']}")

    def _check_queue_empty(self) -> None:
        drained = self.queue.is_drained()
        if drained and self._queue_busy and self.runner.notifier:
            try:
                from .notifications import NotificationEvent
                self.runner.notifier.send(NotificationEvent(
                    event_type="QUEUE_EMPTY",
                    message="Every queued run has been started and has finished.",
                ))
            except Exception:
                pass
        if drained and self._queue_busy:
            self.log("queue is empty")
        self._queue_busy = not drained

    # -- heartbeat ---------------------------------------------------------------

    def _heartbeat(self, state: str, summary: dict[str, Any] | None = None) -> None:
        data = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "owner": self.owner,
            "version": __version__,
            "state": state,
            "started_at": self.started_at,
            "heartbeat_at": utc_now_iso(),
            "interval": self.interval,
            "ticks": self.ticks,
        }
        if summary is not None:
            data["last_tick"] = {
                "at": summary["at"], "polled": summary["polled"],
                "finished": len(summary["finished"]), "downloaded": len(summary["downloaded"]),
                "dispatched": sum(1 for e in summary["dispatch"] if e.get("event") == "dispatched"),
                "errors": len(summary["errors"]),
            }
        else:
            try:
                prev = json.loads((self.base_dir / HEARTBEAT_FILE).read_text(encoding="utf-8"))
                data["last_tick"] = prev.get("last_tick")
            except (OSError, ValueError, AttributeError):
                pass
        try:
            self.storage._atomic_write(self.base_dir / HEARTBEAT_FILE, data, mode=0o600)
        except OSError:
            pass


def _describe_dispatch(ev: dict[str, Any]) -> str:
    kind = ev.get("event")
    if kind == "dispatched":
        nxt = f"; next chunk queued as {ev['next_chunk']}" if ev.get("next_chunk") else ""
        return f"pushed queue item {ev['item_id']} as {ev['job_id']} on @{ev.get('username')}{nxt}"
    if kind == "retry":
        return (f"queue item {ev['item_id']} not pushed; retrying in {ev['retry_in_seconds']}s: "
                f"{ev.get('reason', '')}")
    return f"queue item {ev.get('item_id')} {kind}: {ev.get('reason', '')}"


def now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
