"""
Roadmap phase 2: the background worker (`kfleet worker`, restart recovery) and
the persistent run queue (`kfleet queue`, `/api/queue`). `subprocess.run` is
replaced by an in-memory fake Kaggle CLI, so nothing touches the network.
"""

from __future__ import annotations

import io
import json
import os
import stat
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from kaggle_fleet.models import JobStatus, QueueState, RunOptions
from kaggle_fleet.scheduler import JobQueue, retry_delay
from kaggle_fleet.server.api_handlers import ApiDispatcher
from kaggle_fleet.server.http_server import KaggleFleetServer
from kaggle_fleet.worker import FleetWorker, WorkerBusyError, worker_status

from tests.test_phase1 import Phase1Base


class FakeKaggle:
    """Stands in for `subprocess.run` of the kaggle CLI. Kernels are keyed by 'user/slug'."""

    def __init__(self) -> None:
        self.status: dict[str, str] = {}
        self.push_reply = "Kernel version 1 successfully pushed."
        self.push_exc: Exception | None = None
        self.calls: list[list[str]] = []

    def pushes(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["kernels", "push"]]

    def __call__(self, cmd, *a, **kw):
        args = list(cmd[1:])
        self.calls.append(args)
        sub = args[:2]
        if sub == ["kernels", "push"]:
            if self.push_exc:
                raise self.push_exc
            meta = json.loads(open(os.path.join(args[3], "kernel-metadata.json")).read())
            self.status.setdefault(meta["id"], "running")
            return MagicMock(returncode=0, stdout=self.push_reply, stderr="")
        if sub == ["kernels", "status"]:
            st = self.status.get(args[2], "running")
            return MagicMock(returncode=0, stdout=f'{args[2]} has status "KernelWorkerStatus.{st.upper()}"',
                             stderr="")
        if sub == ["kernels", "output"]:
            os.makedirs(args[4], exist_ok=True)
            with open(os.path.join(args[4], "out.txt"), "w") as f:
                f.write("ok")
            return MagicMock(returncode=0, stdout="downloaded", stderr="")
        if sub == ["kernels", "logs"]:
            return MagicMock(returncode=0, stdout='[{"time": 30.0, "data": "x"}]', stderr="")
        return MagicMock(returncode=0, stdout="", stderr="")


class Phase2Base(Phase1Base):
    def setUp(self):
        super().setUp()
        self.write_nb("prepare.ipynb", json.loads((self.nb_dir / "train.ipynb").read_text()))
        self.kaggle = FakeKaggle()
        patcher = patch("subprocess.run", side_effect=self.kaggle)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.queue = JobQueue(self.runner)
        self.runner.notifier = MagicMock()

    def enqueue(self, notebook="train.ipynb", account="auto", **kw):
        return self.queue.add(RunOptions(notebook=notebook, account_id=account), **kw)

    def item(self, item_id):
        return self.queue.get(item_id)

    def events(self, kind):
        return [c.args[0] for c in self.runner.notifier.send.call_args_list
                if c.args[0].event_type == kind]


class TestQueueAdd(Phase2Base):
    def test_add_validates_and_normalizes(self):
        item = self.enqueue(account="bob", priority=3)
        self.assertEqual(item.state, QueueState.PENDING)
        self.assertEqual(item.options["account_id"], self.bob.id)
        self.assertTrue(os.path.isabs(item.options["notebook"]))
        self.assertEqual(self.kaggle.pushes(), [])            # queueing never pushes
        mode = stat.S_IMODE(os.stat(self.storage.queue_file).st_mode)
        self.assertEqual(mode, 0o600)

    def test_add_rejects_bad_input(self):
        from kaggle_fleet.kaggle_runner import PreflightError
        with self.assertRaises(PreflightError):
            self.enqueue("empty.ipynb")
        with self.assertRaises(FileNotFoundError):
            self.enqueue("missing.ipynb")
        with self.assertRaises(ValueError):
            self.enqueue(account="mallory")
        with self.assertRaises(ValueError):
            self.enqueue(depends_on=["nope"])
        with self.assertRaises(ValueError):
            self.enqueue(attach_outputs=True)
        with self.assertRaises(ValueError):
            self.enqueue(on_failure="retry")
        self.assertEqual(self.queue.list(), [])

    def test_after_accepts_job_slug(self):
        job = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="prep")
        item = self.enqueue(depends_on=["prep"])
        self.assertEqual(item.depends_on, [job.id])

    def test_cancel_and_clear(self):
        a, b = self.enqueue(), self.enqueue("prepare.ipynb")
        self.assertEqual(self.queue.cancel(a.id).state, QueueState.CANCELLED)
        with self.assertRaises(ValueError):
            self.queue.cancel(a.id)
        with self.assertRaises(LookupError):
            self.queue.cancel("q_missing")
        self.assertEqual(self.queue.clear(), {"removed": 1, "cancelled": 0, "remaining": 1})
        self.assertEqual(self.queue.clear(pending=True)["cancelled"], 1)
        self.assertEqual(self.queue.list(), [])
        self.assertIsNotNone(b)


class TestLifecycleNotifications(Phase2Base):
    def test_queue_add_notification_contains_new_item_and_position(self):
        item = self.enqueue(notebook="prepare.ipynb", account="alice")

        events = self.events("QUEUE_ADDED")
        self.assertEqual(len(events), 1)
        self.assertIn(item.id, events[0].message)
        self.assertIn("prepare.ipynb", events[0].message)
        self.assertIn("alice", events[0].message)
        self.assertIn("Position: 1", events[0].message)
        self.assertIn("NEW", events[0].message)

    def test_bulk_queue_add_sends_one_summary(self):
        items = [
            self.queue.prepare(
                RunOptions(notebook="train.ipynb", account_id=self.alice.id)
            ),
            self.queue.prepare(
                RunOptions(notebook="prepare.ipynb", account_id=self.bob.id)
            ),
        ]

        self.queue.add_many(items)

        events = self.events("QUEUE_ADDED")
        self.assertEqual(len(events), 1)
        self.assertIn("2 notebook run(s)", events[0].message)
        self.assertIn("PENDING: 2", events[0].message)
        for item in items:
            self.assertIn(item.id, events[0].message)

    def test_push_queue_running_notifications_are_ordered_and_persisted(self):
        job = self.runner.submit_job(
            RunOptions(notebook="train.ipynb", account_id=self.alice.id)
        )

        pushed = self.runner.push_job(job.id)
        self.assertEqual(pushed.status, JobStatus.SUBMITTED)
        self.assertEqual([event.event_type for event in self.events("PUSHED")],
                         ["PUSHED"])
        self.assertEqual(self.events("RUNNING"), [])

        self.kaggle.status[job.kernel_id] = "queued"
        queued = self.runner.check_status(job.id)
        self.assertEqual(queued.status, JobStatus.QUEUED)

        self.kaggle.status[job.kernel_id] = "running"
        running = self.runner.check_status(job.id)
        self.assertEqual(running.status, JobStatus.RUNNING)
        self.assertIsNotNone(running.started_at)

        # Repeated polls must not duplicate already claimed events.
        self.runner.check_status(job.id)
        self.runner.check_status(job.id)

        event_types = [
            call.args[0].event_type
            for call in self.runner.notifier.send.call_args_list
        ]
        self.assertEqual(
            event_types,
            ["PUSHED", "KAGGLE_QUEUED", "RUNNING"],
        )

        stored = self.runner.get_job(job.id)
        self.assertEqual(
            stored.notification_events,
            ["PUSHED", "KAGGLE_QUEUED", "RUNNING"],
        )

        # A stale copy must not erase the persisted notification history.
        stale = self.runner.get_job(job.id)
        stale.notification_events = []
        self.runner.save_job(stale)

        reloaded = self.runner.get_job(job.id)
        self.assertEqual(
            reloaded.notification_events,
            ["PUSHED", "KAGGLE_QUEUED", "RUNNING"],
        )


class TestDispatch(Phase2Base):
    def test_dispatches_by_priority_and_respects_session_limit(self):
        low = self.enqueue("prepare.ipynb", account="alice", priority=0)
        high = self.enqueue("train.ipynb", account="alice", priority=5)
        self.add_job(self.alice)                                    # one session in use
        events = self.queue.dispatch_ready()
        self.assertEqual([e["event"] for e in events], ["dispatched"])
        self.assertEqual(events[0]["item_id"], high.id)             # higher priority first
        waiting = self.item(low.id)
        self.assertEqual(waiting.state, QueueState.PENDING)
        self.assertIn("free session", waiting.last_error)
        self.assertEqual(len(self.kaggle.pushes()), 1)

        job = self.runner.get_job(self.item(high.id).job_id)
        self.assertEqual(job.status, JobStatus.SUBMITTED)
        self.assertIsNotNone(job.submitted_at)
        self.assertIsNone(job.started_at)
        self.assertEqual(job.queue_item_id, high.id)
        self.assertTrue(job.auto_download)

    def test_auto_routes_around_busy_account(self):
        self.add_job(self.alice)
        self.add_job(self.alice)
        item = self.enqueue(account="auto")
        self.queue.dispatch_ready()
        job = self.runner.get_job(self.item(item.id).job_id)
        self.assertEqual(job.username, "bob")
        self.assertTrue(job.auto_routed)

    def test_dependency_waits_then_runs(self):
        first = self.enqueue("prepare.ipynb", account="alice")
        second = self.enqueue("train.ipynb", account="alice", depends_on=[first.id])
        self.queue.dispatch_ready()
        self.assertEqual(self.item(first.id).state, QueueState.DISPATCHED)
        self.assertEqual(self.item(second.id).state, QueueState.PENDING)
        self.assertIn("waiting for", self.item(second.id).last_error)

        self.kaggle.status["alice/prepare"] = "complete"
        self.runner.check_status(self.item(first.id).job_id)
        self.queue.dispatch_ready()
        self.assertEqual(self.item(second.id).state, QueueState.DISPATCHED)

    def test_failed_dependency_stop_vs_continue(self):
        first = self.enqueue("prepare.ipynb", account="alice")
        stop = self.enqueue("train.ipynb", account="bob", depends_on=[first.id])
        cont = self.enqueue("train.ipynb", account="bob", depends_on=[first.id], on_failure="continue")
        self.queue.dispatch_ready()
        self.kaggle.status["alice/prepare"] = "error"
        self.runner.check_status(self.item(first.id).job_id)
        self.queue.dispatch_ready()
        self.assertEqual(self.item(stop.id).state, QueueState.SKIPPED)
        self.assertIn("dependency failed", self.item(stop.id).last_error)
        self.assertEqual(self.item(cont.id).state, QueueState.DISPATCHED)

        # Skipping cascades to items that depend on the skipped one.
        after_skip = self.enqueue("train.ipynb", account="bob", depends_on=[stop.id])
        self.queue.dispatch_ready()
        self.assertEqual(self.item(after_skip.id).state, QueueState.SKIPPED)

    def test_attach_outputs_pins_account_and_adds_kernel_source(self):
        prep = self.add_job(self.bob, status=JobStatus.COMPLETE, slug="prep")
        item = self.enqueue(account="auto", depends_on=[prep.id], attach_outputs=True)
        self.queue.dispatch_ready()
        job = self.runner.get_job(self.item(item.id).job_id)
        self.assertEqual(job.username, "bob")
        self.assertIn("bob/prep", job.kernel_sources)
        meta = json.loads(open(os.path.join(job.staging_path, "kernel-metadata.json")).read())
        self.assertIn("bob/prep", meta["kernel_sources"])

        other = self.enqueue(account="alice", depends_on=[prep.id], attach_outputs=True)
        self.queue.dispatch_ready()
        self.assertEqual(self.item(other.id).state, QueueState.FAILED)
        self.assertIn("same account", self.item(other.id).last_error)

    def test_transient_rejection_backs_off_without_error_notification(self):
        self.kaggle.push_reply = "Kernel push error: Maximum batch GPU session count of 2 reached."
        item = self.enqueue(account="alice")
        now = datetime.now(timezone.utc)
        events = self.queue.dispatch_ready(now=now)
        self.assertEqual(events[0]["event"], "retry")
        it = self.item(item.id)
        self.assertEqual((it.state, it.attempts, it.job_id), (QueueState.PENDING, 1, None))
        self.assertEqual(len(it.attempt_job_ids), 1)
        self.assertEqual(self.events("ERROR"), [])

        # Not retried before the backoff expires: no tight loop.
        self.assertEqual(self.queue.dispatch_ready(now=now + timedelta(seconds=10)), [])
        self.assertEqual(len(self.kaggle.pushes()), 1)

        self.kaggle.push_reply = "Kernel version 2 successfully pushed."
        later = now + timedelta(seconds=retry_delay(1) + 1)
        self.assertEqual(self.queue.dispatch_ready(now=later)[0]["event"], "dispatched")
        self.assertEqual(self.item(item.id).state, QueueState.DISPATCHED)

    def test_permanent_rejection_fails_and_notifies(self):
        self.kaggle.push_reply = "Kernel push error: Notebook is invalid."
        item = self.enqueue(account="alice")
        self.queue.dispatch_ready()
        self.assertEqual(self.item(item.id).state, QueueState.FAILED)
        self.assertEqual(len(self.events("ERROR")), 1)

    def test_unknown_push_outcome_is_never_retried(self):
        self.kaggle.push_exc = TimeoutError("timed out")
        item = self.enqueue(account="alice")
        self.queue.dispatch_ready()
        it = self.item(item.id)
        self.assertEqual(it.state, QueueState.FAILED)
        self.assertIn("unknown", it.last_error)
        self.assertEqual(len(self.events("SUBMISSION_UNKNOWN")), 1)
        self.assertEqual(self.events("ERROR"), [])
        self.kaggle.push_exc = None
        self.queue.dispatch_ready()
        self.assertEqual(len(self.kaggle.pushes()), 1)             # only the original attempt

    def test_direct_unknown_push_notifies_once_without_false_error(self):
        self.kaggle.push_exc = TimeoutError("timed out")
        job = self.runner.submit_job(
            RunOptions(notebook="train.ipynb", account_id=self.alice.id)
        )

        pushed = self.runner.push_job(job.id)

        self.assertEqual(pushed.status, JobStatus.UNKNOWN)
        self.assertTrue(pushed.status_uncertain)
        self.assertEqual(len(self.events("SUBMISSION_UNKNOWN")), 1)
        self.assertEqual(self.events("ERROR"), [])

        # Re-processing the same uncertain result must not duplicate the alert.
        self.runner.notify_status_transition(None, pushed)
        self.assertEqual(len(self.events("SUBMISSION_UNKNOWN")), 1)

    def test_quota_exhausted_waits_for_reset(self):
        self.mgr.update_account(self.alice.id, quota_notes="0.05h weekly GPU")
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=2)
        item = self.enqueue(account="alice")
        self.assertEqual(self.queue.dispatch_ready()[0]["event"], "waiting")
        it = self.item(item.id)
        self.assertEqual(it.state, QueueState.PENDING)
        self.assertIsNotNone(it.next_attempt_at)
        self.assertEqual(self.kaggle.pushes(), [])

    def test_wait_does_not_undo_concurrent_cancel(self):
        item = self.enqueue(account="alice")
        stale = self.queue.get(item.id)
        self.queue.cancel(item.id)
        self.queue._wait(stale, "Waiting for a free session")
        self.assertEqual(self.item(item.id).state, QueueState.CANCELLED)

    def test_recover_settles_interrupted_dispatch(self):
        a, b, c = self.enqueue(account="alice"), self.enqueue("prepare.ipynb", account="alice"), \
            self.enqueue(account="bob")
        items = self.queue.list()
        for it in items:
            it.state = QueueState.DISPATCHING
            self.queue._update(it)

        # b: push was acknowledged; c: staged, but push was never invoked.
        pushed = self.runner.submit_job(
            RunOptions(notebook="prepare.ipynb", account_id="alice"),
            queue_item_id=b.id,
        )
        self.runner.push_job(pushed.id)
        staged = self.runner.submit_job(
            RunOptions(notebook="train.ipynb", account_id="bob"),
            queue_item_id=c.id,
        )

        self.queue.recover()

        self.assertEqual(self.item(a.id).state, QueueState.PENDING)
        self.assertEqual(self.item(b.id).state, QueueState.DISPATCHED)
        self.assertEqual(self.item(b.id).job_id, pushed.id)

        recovered = self.item(c.id)
        self.assertEqual(recovered.state, QueueState.PENDING)
        self.assertIsNone(recovered.job_id)
        self.assertIn(staged.id, recovered.attempt_job_ids)

        old_job = self.runner.get_job(staged.id)
        self.assertEqual(old_job.status, JobStatus.ERROR)
        self.assertEqual(old_job.submission_phase, "not_invoked")

    def test_recover_unknown_push_is_not_retried_or_bypassed_by_dependency(self):
        parent = self.enqueue(account="alice")
        child = self.enqueue(
            account="alice",
            depends_on=[parent.id],
            on_failure="continue",
        )

        parent_item = self.item(parent.id)
        parent_item.state = QueueState.DISPATCHING
        self.queue._update(parent_item)

        job = self.runner.submit_job(
            RunOptions(notebook="train.ipynb", account_id="alice"),
            queue_item_id=parent.id,
        )
        # Simulate a process crash after the durable write-ahead marker.
        job.push_invoked_at = datetime.now(timezone.utc).isoformat()
        job.submission_phase = "push_invoked"
        self.runner.save_job(job)

        self.queue.recover()

        recovered_item = self.item(parent.id)
        recovered_job = self.runner.get_job(job.id)
        self.assertEqual(recovered_item.state, QueueState.FAILED)
        self.assertEqual(recovered_item.job_id, job.id)
        self.assertEqual(recovered_job.status, JobStatus.UNKNOWN)
        self.assertTrue(recovered_job.status_uncertain)
        self.assertEqual(recovered_job.submission_phase, "outcome_unknown")

        state, _, reason = self.queue.dependencies(self.item(child.id))
        self.assertEqual(state, "waiting")
        self.assertIn("manual reconciliation", reason)

        self.queue.dispatch_ready()
        self.assertEqual(self.kaggle.pushes(), [])

    def test_recover_retries_only_definite_transient_rejection(self):
        item = self.enqueue(account="alice")
        claimed = self.item(item.id)
        claimed.state = QueueState.DISPATCHING
        self.queue._update(claimed)

        job = self.runner.submit_job(
            RunOptions(notebook="train.ipynb", account_id="alice"),
            queue_item_id=item.id,
        )
        job.status = JobStatus.ERROR
        job.exit_code = 1
        job.error_message = (
            "Kernel push error: Maximum batch GPU session count of 2 reached."
        )
        job.push_invoked_at = datetime.now(timezone.utc).isoformat()
        job.submission_phase = "rejected"
        self.runner.save_job(job)

        self.queue.recover()

        recovered = self.item(item.id)
        self.assertEqual(recovered.state, QueueState.PENDING)
        self.assertEqual(recovered.attempts, 1)
        self.assertIsNone(recovered.job_id)
        self.assertIn(job.id, recovered.attempt_job_ids)
        self.assertIsNotNone(recovered.next_attempt_at)
        self.assertEqual(self.runner.get_job(job.id).status, JobStatus.ERROR)


class TestWorker(Phase2Base):
    def worker(self, **kw):
        w = FleetWorker(self.runner, reload_notifier=False, **kw)
        self.addCleanup(w.release)
        return w

    def test_single_worker_per_state_dir(self):
        w = self.worker()
        w.start()
        st = worker_status(self.storage.base_dir)
        self.assertTrue(st["running"])
        self.assertEqual(st["pid"], os.getpid())
        with self.assertRaises(WorkerBusyError):
            self.worker().start()
        w.release()
        self.assertFalse(worker_status(self.storage.base_dir)["running"])
        self.worker().start()                                     # free again
        for name in ("worker.json", "worker.lock"):
            mode = stat.S_IMODE(os.stat(self.storage.base_dir / name).st_mode)
            self.assertEqual(mode, 0o600, name)

    def test_tick_resumes_jobs_from_previous_process_and_downloads(self):
        job = self.runner.submit_job(RunOptions(notebook="train.ipynb", account_id="alice"))
        self.runner.push_job(job.id)
        no_dl = self.runner.submit_job(RunOptions(notebook="prepare.ipynb", account_id="bob",
                                                  auto_download=False))
        self.runner.push_job(no_dl.id)

        w = self.worker()
        w.start()
        self.assertEqual(w.tick()["polled"], 2)
        self.kaggle.status["alice/train"] = "complete"
        self.kaggle.status["bob/prepare"] = "complete"
        summary = w.tick()
        self.assertEqual({f["job_id"] for f in summary["finished"]}, {job.id, no_dl.id})
        self.assertEqual([d["job_id"] for d in summary["downloaded"]], [job.id])
        done = self.runner.get_job(job.id)
        self.assertEqual(done.status, JobStatus.DOWNLOADED)
        self.assertEqual(done.output_dir, str((self.tmp / "out" / "train").resolve()))
        self.assertEqual(done.runtime_seconds, 30.0)
        self.assertEqual(self.runner.get_job(no_dl.id).status, JobStatus.COMPLETE)
        self.assertEqual(w.tick()["polled"], 0)                    # nothing active any more

    def test_does_not_download_superseded_slug(self):
        old = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="train")
        old.auto_download = True
        self.runner.save_job(old)
        self.add_job(self.alice, status=JobStatus.RUNNING, slug="train")   # re-pushed since
        w = self.worker()
        w.start()
        self.assertEqual(w.tick()["downloaded"], [])

    def test_queue_flow_and_queue_empty_notification(self):
        first = self.enqueue("prepare.ipynb", account="alice")
        second = self.enqueue("train.ipynb", account="alice", depends_on=[first.id])
        w = self.worker()
        w.start()
        w.tick()
        self.kaggle.status["alice/prepare"] = "complete"
        summary = w.tick()
        self.assertIn("dispatched", [e["event"] for e in summary["dispatch"]])
        self.assertEqual(self.item(second.id).state, QueueState.DISPATCHED)
        self.assertEqual(self.events("QUEUE_EMPTY"), [])
        self.kaggle.status["alice/train"] = "complete"
        w.tick()
        w.tick()
        self.assertEqual(len(self.events("QUEUE_EMPTY")), 1)       # sent once, not every tick

    def test_run_loop_stops_and_releases(self):
        w = self.worker(interval=10)
        w.start()
        w.run(max_ticks=1)
        st = worker_status(self.storage.base_dir)
        self.assertFalse(st["running"])
        self.assertEqual(st["last_tick"]["polled"], 0)


class TestApiAndCli(Phase2Base):
    def setUp(self):
        super().setUp()
        self.api = ApiDispatcher(account_manager=self.mgr, notebook_manager=self.runner.notebook_manager,
                                 runner=self.runner, storage=self.storage)

    def test_queue_endpoints(self):
        status, body = self.api.dispatch("POST", "/api/queue", body_data={
            "notebook": "train.ipynb", "account_id": "auto", "priority": 2, "max_runtime_hours": 1})
        self.assertEqual(status, 201, body)
        item_id = body["item"]["id"]
        self.assertEqual(body["item"]["max_runtime"], 3600)
        status, body = self.api.dispatch("POST", "/api/queue", body_data={"notebook": "empty.ipynb"})
        self.assertEqual(status, 409)
        self.assertIn("preflight", body)
        status, body = self.api.dispatch("GET", "/api/queue")
        self.assertEqual([i["id"] for i in body["items"]], [item_id])
        self.assertFalse(body["worker"]["running"])
        self.assertEqual(self.api.dispatch("GET", f"/api/queue/{item_id}")[0], 200)
        self.assertEqual(self.api.dispatch("DELETE", f"/api/queue/{item_id}")[0], 200)
        self.assertEqual(self.api.dispatch("DELETE", f"/api/queue/{item_id}")[0], 409)
        self.assertEqual(self.api.dispatch("DELETE", "/api/queue/q_missing")[0], 404)
        self.assertEqual(self.api.dispatch("DELETE", "/api/queue")[1]["removed"], 1)
        self.assertEqual(self.kaggle.pushes(), [])

    def test_launch_skips_thread_when_worker_runs(self):
        self.runner.run_job_async = MagicMock()
        worker = FleetWorker(self.runner, reload_notifier=False)
        worker.start()
        self.addCleanup(worker.release)

        status, prepared = self.api.dispatch("POST", "/api/preflight", body_data={
            "notebook": "train.ipynb",
            "account_id": "alice",
            "auto_download": False,
        })
        self.assertEqual(status, 200, prepared)
        self.assertTrue(prepared["ok"], prepared)

        status, body = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/confirm",
            body_data={"token": prepared["token"]},
        )
        self.assertEqual(status, 201, body)
        self.runner.run_job_async.assert_not_called()
        self.assertFalse(body["job"]["auto_download"])

        status, status_body = self.api.dispatch("GET", "/api/status")
        self.assertEqual(status, 200, status_body)
        self.assertTrue(status_body["worker"]["running"])

    def test_api_unknown_push_is_not_success_or_auto_monitored(self):
        self.kaggle.push_exc = TimeoutError("timed out")
        self.runner.run_job_async = MagicMock()

        status, prepared = self.api.dispatch("POST", "/api/preflight", body_data={
            "notebook": "train.ipynb",
            "account_id": "alice",
            "max_chains": 1,
            "auto_download": False,
        })
        self.assertEqual(status, 200, prepared)
        self.assertTrue(prepared["ok"], prepared)

        status, body = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/confirm",
            body_data={"token": prepared["token"]},
        )
        self.assertEqual(status, 202, body)
        self.assertFalse(body["success"])
        self.assertTrue(body["uncertain"])
        self.assertFalse(body["retry_safe"])
        self.assertEqual(body["job"]["status"], JobStatus.UNKNOWN)
        self.assertNotIn("next_chunk", body)
        self.runner.run_job_async.assert_not_called()
        self.assertEqual(self.queue.list(), [])

        # A consumed confirmation must not be replayable.
        replay_status, replay = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/confirm",
            body_data={"token": prepared["token"]},
        )
        self.assertEqual(replay_status, 409, replay)

    def test_cli_unknown_push_is_not_success_or_chained(self):
        self.kaggle.push_exc = TimeoutError("timed out")

        code, body = self.run_cli(
            "run", "push", "train.ipynb",
            "--account", "alice",
            "--max-chains", "2",
            "--json",
        )

        self.assertEqual(code, 1)
        self.assertFalse(body["success"])
        self.assertTrue(body["outcome_uncertain"])
        self.assertEqual(body["job"]["status"], JobStatus.UNKNOWN)
        self.assertNotIn("next_chunk", body)
        self.assertEqual(self.queue.list(), [])

    def test_server_runs_embedded_worker_once(self):
        srv = KaggleFleetServer(port=0, account_manager=self.mgr, runner=self.runner,
                                notebook_manager=self.runner.notebook_manager, storage=self.storage,
                                background_worker=True)
        srv.start_background()
        try:
            self.assertIsNotNone(srv.worker)
            self.assertTrue(worker_status(self.storage.base_dir)["running"])
            other = KaggleFleetServer(port=0, account_manager=self.mgr, runner=self.runner,
                                      notebook_manager=self.runner.notebook_manager,
                                      storage=self.storage, background_worker=True)
            self.assertIsNone(other.worker)
            self.assertIn("separate", other.worker_note)
            other.httpd.server_close()
        finally:
            srv.shutdown()
        self.assertFalse(worker_status(self.storage.base_dir)["running"])

    def run_cli(self, *argv):
        from kaggle_fleet import cli
        env = {"KAGGLE_FLEET_DIR": str(self.storage.base_dir)}
        buf = io.StringIO()
        with patch.dict(os.environ, env), \
                patch.object(cli, "StorageEngine", lambda: self.storage), \
                redirect_stdout(buf):
            code = cli.main(list(argv) + ["--notebooks-dir", str(self.nb_dir),
                                          "--outputs-dir", str(self.tmp / "out")])
        return code, json.loads(buf.getvalue()) if "--json" in argv else buf.getvalue()

    def test_cli_queue_and_worker(self):
        code, data = self.run_cli("queue", "add", "train.ipynb", "--account", "auto", "--json")
        self.assertEqual(code, 0, data)
        self.assertTrue(data["notes"])                              # "no worker is running"
        item_id = data["item"]["id"]

        code, data = self.run_cli("queue", "add", "empty.ipynb", "--json")
        self.assertEqual(code, 1)
        self.assertFalse(data["success"])
        self.assertIn("preflight", data)

        code, data = self.run_cli("queue", "list", "--json")
        self.assertEqual([i["id"] for i in data["items"]], [item_id])

        code, data = self.run_cli("worker", "--once", "--json")
        self.assertEqual(code, 0, data)
        self.assertEqual(data["dispatch"][0]["event"], "dispatched")

        code, data = self.run_cli("worker", "status", "--json")
        self.assertFalse(data["running"])
        self.assertIsNotNone(data["last_tick"])

        code, data = self.run_cli("queue", "cancel", item_id, "--json")
        self.assertEqual(code, 1)
        self.assertIn("already on Kaggle", data["error"])
        code, data = self.run_cli("queue", "clear", "--json")
        self.assertEqual(data["removed"], 1)

    def test_cli_worker_refuses_second_instance(self):
        w = FleetWorker(self.runner, reload_notifier=False)
        w.start()
        self.addCleanup(w.release)
        code, data = self.run_cli("worker", "--once", "--json")
        self.assertEqual(code, 1)
        self.assertIn("already running", data["error"])
