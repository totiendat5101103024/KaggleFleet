"""Discovery and safe monitoring for runs started directly on Kaggle.com."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from kaggle_fleet.external_runs import (
    ExternalRunDiscovery,
    list_owned_kernels,
    normalize_last_run_time,
    parse_kernel_list_csv,
)
from kaggle_fleet.models import JobRecord, JobStatus
from kaggle_fleet.kaggle_runner import ExternalRunSupersededError
from kaggle_fleet.monitor import AccountRoutedStatusProvider
from kaggle_fleet.output_manager import AccountRoutedOutputAdapter

from tests.test_phase1 import Phase1Base


def _csv(ref: str, run_time: str, title: str = "External run") -> str:
    return (
        "ref,title,author,lastRunTime,language,kernelType\n"
        f'"{ref}","{title}","alice","{run_time}","python","notebook"\n'
    )


def _run_time(minutes_ago: int = 0) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat(
        timespec="seconds"
    )


class TestExternalRunParsing:
    def test_parse_csv_with_cli_banner_and_normalize_timezone(self):
        raw = (
            "Kaggle kernels list\n"
            "ref,title,author,lastRunTime,language,kernelType\n"
            '"alice/demo","My, Notebook","alice","2026-12-03T10:00:00Z",'
            '"python","notebook"\n'
        )
        rows = parse_kernel_list_csv(raw)
        assert len(rows) == 1
        assert rows[0]["ref"] == "alice/demo"
        assert rows[0]["title"] == "My, Notebook"
        assert rows[0]["last_run_time"] == "2026-12-03T10:00:00+00:00"

    def test_parse_rejects_missing_identity_columns_and_unsafe_refs(self):
        try:
            parse_kernel_list_csv("ref,title\nalice/demo,Demo\n")
        except ValueError as exc:
            assert "lastRunTime" in str(exc)
        else:  # pragma: no cover - assertion guard
            raise AssertionError("missing lastRunTime must be rejected")

        rows = parse_kernel_list_csv(
            "ref,title,lastRunTime\n"
            "../alice/demo,Unsafe,2026-12-03T10:00:00Z\n"
        )
        assert rows == []

    def test_normalize_last_run_time_rejects_unusable_values(self):
        assert normalize_last_run_time(None) is None
        assert normalize_last_run_time("not a timestamp") is None

    def test_empty_kernel_listing_is_a_valid_empty_result(self):
        assert parse_kernel_list_csv("") == []
        assert parse_kernel_list_csv("\n  \n") == []

    def test_list_owned_kernels_paginates_past_first_page(self):
        account = SimpleNamespace(username="alice")
        calls = []
        first = (
            "ref,title,author,lastRunTime\n"
            f'"alice/one","One","alice","{_run_time()}"\n'
            f'"alice/two","Two","alice","{_run_time(minutes_ago=1)}"\n'
        )
        second = _csv("alice/three", _run_time(minutes_ago=2))

        class Manager:
            @staticmethod
            def run_kaggle(_account, args, timeout=90):
                calls.append((list(args), timeout))
                page = args[args.index("--page") + 1]
                raw = {"1": first, "2": second}.get(page, "ref,title,lastRunTime\n")
                return SimpleNamespace(returncode=0, stdout=raw, stderr="")

        rows = list_owned_kernels(Manager(), account, page_size=2)

        assert {row["ref"] for row in rows} == {
            "alice/one", "alice/two", "alice/three"
        }
        assert [args[0][args[0].index("--page") + 1] for args in calls] == ["1", "2"]


class TestExternalRunDiscovery(Phase1Base):
    def _mock_cli(self, csv_by_username, statuses=None):
        statuses = statuses or {}
        calls = []

        def run_kaggle(account, args, timeout=60):
            calls.append((account.username, list(args)))
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout=csv_by_username.get(account.username, "ref,title,lastRunTime\n"),
                    stderr="",
                )
            if args[:2] == ["kernels", "status"]:
                state = statuses.get(args[2], "RUNNING")
                return SimpleNamespace(
                    returncode=0,
                    stdout=f'{args[2]} has status "KernelWorkerStatus.{state}"',
                    stderr="",
                )
            raise AssertionError(f"unexpected Kaggle CLI call: {args!r}")

        return patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle), calls

    def test_internal_fleet_run_is_not_duplicated_but_later_external_run_is_detected(self):
        internal_run_time = _run_time(minutes_ago=15)
        internal = JobRecord(
            id="internal_demo_run",
            account_id=self.alice.id,
            username=self.alice.username,
            kernel_slug="demo",
            kernel_id="alice/demo",
            title="Demo",
            notebook_path="demo.ipynb",
            staging_path="/tmp/demo",
            status=JobStatus.COMPLETE,
            submitted_at=internal_run_time,
            started_at=internal_run_time,
            completed_at=_run_time(minutes_ago=14),
            submission_phase="acknowledged",
            remote_version_after="7",
            remote_version_source="push_ack",
        )
        self.runner.save_job(internal)

        direct_run_time = _run_time()
        listing = {"alice": _csv("alice/demo", internal_run_time)}
        patcher, _ = self._mock_cli(listing, statuses={"alice/demo": "COMPLETE"})
        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            first = discovery.scan(force=True)
            listing["alice"] = _csv("alice/demo", direct_run_time)
            second = discovery.scan(force=True)

        self.assertEqual(first["imported"], 0)
        self.assertEqual(second["imported"], 1)
        jobs = self.runner.list_jobs(account_id=self.alice.id, limit=100)
        self.assertEqual(
            len([job for job in jobs if job.kernel_id == "alice/demo" and job.run_origin == "kagglefleet"]),
            1,
        )
        external = [job for job in jobs if job.kernel_id == "alice/demo" and job.run_origin == "external"]
        self.assertEqual(len(external), 1)
        self.assertEqual(external[0].external_run_key, normalize_last_run_time(direct_run_time))

    def test_first_scan_imports_recent_active_run_and_sends_detection_and_status(self):
        run_time = _run_time()
        patcher, calls = self._mock_cli({"alice": _csv("alice/demo", run_time)})
        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            summary = discovery.scan(force=True)
            repeated = discovery.scan(force=True)

        self.assertEqual(summary["imported"], 1)
        self.assertEqual(summary["bootstrap_imported"], 1)
        self.assertEqual(repeated["imported"], 0)
        jobs = [job for job in self.runner.list_jobs(limit=100) if job.run_origin == "external"]
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].kernel_id, "alice/demo")
        self.assertEqual(jobs[0].status, JobStatus.RUNNING)
        self.assertEqual(jobs[0].external_run_key, normalize_last_run_time(run_time))
        self.assertFalse(jobs[0].auto_download)
        event_types = [
            call.args[0].event_type for call in self.runner.notifier.send.call_args_list
        ]
        self.assertEqual(event_types.count("EXTERNAL_RUN_DETECTED"), 1)
        self.assertEqual(event_types.count("RUNNING"), 1)
        self.assertTrue(any(args[0:2] == ["kernels", "list"] for _, args in calls))

    def test_later_timestamp_creates_one_new_external_run(self):
        old_time = _run_time(minutes_ago=13 * 60)
        new_time = _run_time()
        replies = iter([
            _csv("alice/demo", old_time),
            _csv("alice/demo", new_time),
            _csv("alice/demo", new_time),
        ])

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(returncode=0, stdout=next(replies), stderr="")
            raise AssertionError("an established kernel must not be status-queried on bootstrap")

        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)
        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            first = discovery.scan(force=True)
            second = discovery.scan(force=True)
            third = discovery.scan(force=True)

        self.assertEqual(first["imported"], 0)  # old history is only checkpointed
        self.assertEqual(second["imported"], 1)
        self.assertEqual(third["imported"], 0)
        external_jobs = [job for job in self.runner.list_jobs(limit=100) if job.run_origin == "external"]
        self.assertEqual(len(external_jobs), 1)
        self.assertEqual(external_jobs[0].status, JobStatus.SUBMITTED)
        self.assertEqual(external_jobs[0].external_run_key, normalize_last_run_time(new_time))

    def test_new_kernel_run_older_than_bootstrap_window_is_recovered_since_checkpoint(self):
        prior_scan = _run_time(minutes_ago=36 * 60)
        previous_run = _run_time(minutes_ago=48 * 60)
        offline_run = _run_time(minutes_ago=24 * 60)
        self.storage.save_document("external_discovery.json", {
            "schema_version": 1,
            "accounts": {
                self.alice.id: {
                    "_last_successful_scan_at": prior_scan,
                    "alice/previous": previous_run,
                },
            },
        })
        listing = (
            "ref,title,author,lastRunTime,language,kernelType\n"
            f'"alice/previous","Previous","alice","{previous_run}","python","notebook"\n'
            f'"alice/new-offline-run","New","alice","{offline_run}","python","notebook"\n'
        )
        patcher, _ = self._mock_cli({"alice": listing})
        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            summary = discovery.scan(force=True)

        recovered = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external" and job.kernel_id == "alice/new-offline-run"
        ]
        self.assertEqual(summary["recovered_since_last_scan"], 1)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0].status, JobStatus.SUBMITTED)
        self.assertEqual(recovered[0].external_run_key, normalize_last_run_time(offline_run))

    def test_legacy_checkpoint_recovers_kernel_older_than_bootstrap_window(self):
        previous_run = _run_time(minutes_ago=40 * 60)
        offline_run = _run_time(minutes_ago=13 * 60)
        self.storage.save_document("external_discovery.json", {
            "schema_version": 1,
            "accounts": {
                self.alice.id: {
                    "alice/previous": previous_run,
                },
            },
        })
        listing = (
            "ref,title,author,lastRunTime,language,kernelType\n"
            f'"alice/previous","Previous","alice","{previous_run}","python","notebook"\n'
            f'"alice/new-offline-run","New","alice","{offline_run}","python","notebook"\n'
        )
        patcher, _ = self._mock_cli({"alice": listing})
        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            summary = discovery.scan(force=True)

        recovered = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external" and job.kernel_id == "alice/new-offline-run"
        ]
        self.assertEqual(summary["recovered_since_last_scan"], 1)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0].external_run_key, normalize_last_run_time(offline_run))

    def test_pending_bootstrap_candidate_does_not_expire_during_offline_gap(self):
        old_candidate = _run_time(minutes_ago=13 * 60)
        self.storage.save_document("external_discovery.json", {
            "schema_version": 1,
            "accounts": {
                self.alice.id: {
                    "_last_successful_scan_at": _run_time(minutes_ago=14 * 60),
                    "alice/demo": old_candidate,
                },
            },
            "pending_bootstrap": {
                self.alice.id: [{
                    "ref": "alice/demo",
                    "last_run_time": old_candidate,
                    "title": "Demo",
                }],
            },
        })
        patcher, calls = self._mock_cli(
            {"alice": _csv("alice/demo", old_candidate)},
            statuses={"alice/demo": "COMPLETE"},
        )
        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            summary = discovery.scan(force=True)

        imported = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external" and job.kernel_id == "alice/demo"
        ]
        self.assertEqual(summary["bootstrap_imported"], 1)
        self.assertEqual(len(imported), 1)
        self.assertEqual(imported[0].status, JobStatus.COMPLETE)
        self.assertTrue(any(args[:2] == ["kernels", "status"] for _, args in calls))

    def test_unresolved_bootstrap_candidate_does_not_starve_later_candidates(self):
        first_time = _run_time(minutes_ago=14 * 60)
        second_time = _run_time(minutes_ago=13 * 60)
        listing = (
            "ref,title,author,lastRunTime,language,kernelType\n"
            f'"alice/first","First","alice","{first_time}","python","notebook"\n'
            f'"alice/second","Second","alice","{second_time}","python","notebook"\n'
        )
        self.storage.save_document("external_discovery.json", {
            "schema_version": 1,
            "accounts": {
                self.alice.id: {
                    "_last_successful_scan_at": _run_time(minutes_ago=15 * 60),
                    "alice/first": first_time,
                    "alice/second": second_time,
                },
            },
            "pending_bootstrap": {
                self.alice.id: [
                    {"ref": "alice/first", "last_run_time": first_time, "title": "First"},
                    {"ref": "alice/second", "last_run_time": second_time, "title": "Second"},
                ],
            },
        })
        status_calls = []

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(returncode=0, stdout=listing, stderr="")
            if args[:2] == ["kernels", "status"]:
                status_calls.append(args[2])
                state = "INITIALIZING" if args[2] == "alice/first" else "RUNNING"
                return SimpleNamespace(
                    returncode=0,
                    stdout=f'{args[2]} has status "KernelWorkerStatus.{state}"',
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {args!r}")

        discovery = ExternalRunDiscovery(self.runner, bootstrap_status_limit=1)
        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            discovery.scan(force=True)
            second = discovery.scan(force=True)

        imported = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external"
        ]
        self.assertEqual(status_calls, ["alice/first", "alice/second"])
        self.assertEqual(second["bootstrap_imported"], 1)
        self.assertEqual([job.kernel_id for job in imported], ["alice/second"])

    def test_bootstrap_candidates_beyond_per_scan_limit_are_retried(self):
        first_time = _run_time(minutes_ago=2)
        second_time = _run_time(minutes_ago=1)
        listing = (
            "ref,title,author,lastRunTime,language,kernelType\n"
            f'alice/first,"First","alice","{first_time}","python","notebook"\n'
            f'alice/second,"Second","alice","{second_time}","python","notebook"\n'
        )
        status_calls = []

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout=listing if account.username == "alice" else "ref,title,lastRunTime\n",
                    stderr="",
                )
            if args[:2] == ["kernels", "status"]:
                status_calls.append(args[2])
                return SimpleNamespace(
                    returncode=0,
                    stdout=f'{args[2]} has status "KernelWorkerStatus.RUNNING"',
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {args!r}")

        discovery = ExternalRunDiscovery(self.runner, bootstrap_status_limit=1)
        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            first = discovery.scan(force=True)
            second = discovery.scan(force=True)

        self.assertEqual(first["bootstrap_imported"], 1)
        self.assertEqual(second["bootstrap_imported"], 1)
        self.assertEqual(set(status_calls), {"alice/first", "alice/second"})
        self.assertEqual(
            len([job for job in self.runner.list_jobs(limit=100) if job.run_origin == "external"]),
            2,
        )

    def test_discovery_skips_disabled_and_invalid_accounts(self):
        self.mgr.update_account(self.bob.id, status="invalid")
        patcher, calls = self._mock_cli({"alice": "ref,title,lastRunTime\n"})
        discovery = ExternalRunDiscovery(self.runner)
        with patcher:
            summary = discovery.scan(force=True)
        self.assertEqual(summary["accounts_scanned"], 1)
        self.assertEqual([username for username, args in calls if args[:2] == ["kernels", "list"]], ["alice"])


class TestExternalRunSafety(Phase1Base):
    def _external_job(self, run_time=None, status=JobStatus.SUBMITTED):
        key = normalize_last_run_time(run_time or _run_time())
        job = JobRecord(
            id="ext_test_job",
            account_id=self.alice.id,
            username=self.alice.username,
            kernel_slug="demo",
            kernel_id="alice/demo",
            title="Demo",
            notebook_path="alice/demo",
            staging_path="",
            status=status,
            created_at=key,
            submitted_at=key,
            run_origin="external",
            external_run_key=key,
            auto_download=False,
        )
        self.runner.save_job(job)
        return job

    def test_status_result_is_discarded_if_new_run_starts_during_status_query(self):
        old_time = _run_time(minutes_ago=1)
        new_time = _run_time()
        job = self._external_job(old_time)
        list_replies = iter([_csv("alice/demo", old_time), _csv("alice/demo", new_time)])

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(returncode=0, stdout=next(list_replies), stderr="")
            if args[:2] == ["kernels", "status"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout='alice/demo has status "KernelWorkerStatus.RUNNING"',
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {args!r}")

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            updated = self.runner.check_status(job.id)

        self.assertEqual(updated.status, JobStatus.UNKNOWN)
        self.assertTrue(updated.status_uncertain)
        self.assertIn("newer Kaggle run replaced", updated.error_message)

    def test_complete_status_becomes_uncertain_if_runtime_log_guard_detects_newer_run(self):
        old_time = _run_time(minutes_ago=1)
        job = self._external_job(old_time)
        list_replies = iter([
            _csv("alice/demo", old_time),
            _csv("alice/demo", old_time),
        ])

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(returncode=0, stdout=next(list_replies), stderr="")
            if args[:2] == ["kernels", "status"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout='alice/demo has status "KernelWorkerStatus.COMPLETE"',
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {args!r}")

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            with patch.object(
                self.runner,
                "_record_runtime",
                side_effect=ExternalRunSupersededError("new run detected during logs"),
            ):
                updated = self.runner.check_status(job.id)

        self.assertEqual(updated.status, JobStatus.UNKNOWN)
        self.assertTrue(updated.status_uncertain)
        self.assertIn("runtime logs were being read", updated.error_message)

    def _get_external_logs_with_cli_result(self, job, result):
        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout=_csv(job.kernel_id, job.external_run_key),
                    stderr="",
                )
            if args[:2] == ["kernels", "logs"]:
                return result
            raise AssertionError(f"unexpected command: {args!r}")

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            return self.runner.get_logs(job.id)

    def test_logs_do_not_hide_cli_stderr_when_stdout_is_only_whitespace(self):
        job = self._external_job(status=JobStatus.RUNNING)
        result = SimpleNamespace(
            returncode=1, stdout="\n", stderr="Kaggle API request failed: 503"
        )

        logs = self._get_external_logs_with_cli_result(job, result)

        self.assertIn("exited with status 1", logs)
        self.assertIn("Kaggle API request failed: 503", logs)
        self.assertNotEqual(logs, "\n")

    def test_logs_show_clear_message_when_kaggle_returns_no_output(self):
        job = self._external_job(status=JobStatus.RUNNING)
        result = SimpleNamespace(returncode=0, stdout="\n", stderr="")

        logs = self._get_external_logs_with_cli_result(job, result)

        self.assertIn("Kaggle has not returned any log lines", logs)
        self.assertEqual(job.last_log_snippet, None)

    def test_logs_use_stderr_when_successful_stdout_contains_only_whitespace(self):
        job = self._external_job(status=JobStatus.RUNNING)
        result = SimpleNamespace(
            returncode=0, stdout="\n", stderr="epoch 1/2 - loss=1.25"
        )

        logs = self._get_external_logs_with_cli_result(job, result)

        self.assertEqual(logs, "epoch 1/2 - loss=1.25")
        self.assertIn("epoch 1/2", self.runner.get_job(job.id).last_log_snippet or "")

    def test_logs_are_discarded_and_job_marked_uncertain_if_new_run_starts_mid_request(self):
        old_time = _run_time(minutes_ago=1)
        new_time = _run_time()
        job = self._external_job(old_time, status=JobStatus.RUNNING)
        list_replies = iter([
            _csv("alice/demo", old_time),
            _csv("alice/demo", new_time),
        ])

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(returncode=0, stdout=next(list_replies), stderr="")
            if args[:2] == ["kernels", "logs"]:
                return SimpleNamespace(returncode=0, stdout='{"time": 12.0}', stderr="")
            raise AssertionError(f"unexpected command: {args!r}")

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            logs = self.runner.get_logs(job.id)

        self.assertIn("newer Kaggle run may have replaced", logs)
        updated = self.runner.get_job(job.id)
        self.assertEqual(updated.status, JobStatus.UNKNOWN)
        self.assertTrue(updated.status_uncertain)

    def test_external_run_stop_is_refused_without_deleting_kernel(self):
        job = self._external_job()
        with patch.object(self.mgr, "run_kaggle") as run_kaggle:
            try:
                self.runner.stop_job(job.id)
            except RuntimeError as exc:
                self.assertIn("external run", str(exc).lower())
            else:  # pragma: no cover - assertion guard
                self.fail("external run stop must be refused")
        run_kaggle.assert_not_called()

    def test_external_run_stop_api_returns_conflict_without_deleting_kernel(self):
        from kaggle_fleet.server.api_handlers import ApiDispatcher

        job = self._external_job()
        api = ApiDispatcher(
            account_manager=self.mgr,
            notebook_manager=self.runner.notebook_manager,
            runner=self.runner,
            storage=self.storage,
        )
        with patch.object(self.mgr, "run_kaggle") as run_kaggle:
            status, payload = api.dispatch(
                "POST", f"/api/runs/{job.id}/stop", body_data={"confirm": True}
            )
        self.assertEqual(status, 409)
        self.assertIn("Kaggle.com", payload["error"])
        run_kaggle.assert_not_called()

    def test_external_output_selector_is_timestamp_bound(self):
        from kaggle_fleet.output_manager import ZipOutputManager

        job = self._external_job(status=JobStatus.COMPLETE)
        manager = ZipOutputManager(self.runner)
        selector = manager._select_version(job, None)
        self.assertEqual(selector, f"external-latest:{job.external_run_key}")
        with self.assertRaises(ValueError):
            self.runner.download_outputs(job.id)

    def test_external_job_is_included_in_runs_api(self):
        from kaggle_fleet.server.api_handlers import ApiDispatcher

        job = self._external_job(status=JobStatus.RUNNING)
        api = ApiDispatcher(
            account_manager=self.mgr,
            notebook_manager=self.runner.notebook_manager,
            runner=self.runner,
            storage=self.storage,
        )

        status, payload = api.dispatch("GET", "/api/runs")

        self.assertEqual(status, 200)
        imported = [entry for entry in payload["jobs"] if entry["id"] == job.id]
        self.assertEqual(len(imported), 1)
        self.assertEqual(imported[0]["run_origin"], "external")
        self.assertEqual(imported[0]["external_run_key"], job.external_run_key)

    def test_worker_reconciles_external_run_before_started_at_is_known(self):
        from kaggle_fleet.worker import FleetWorker

        run_time = _run_time()
        job = self._external_job(run_time, status=JobStatus.SUBMITTED)

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout=_csv("alice/demo", run_time),
                    stderr="",
                )
            if args[:2] == ["kernels", "status"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout='alice/demo has status "KernelWorkerStatus.RUNNING"',
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {args!r}")

        worker = FleetWorker(
            self.runner, reload_notifier=False, dispatch=False, watchdog=False
        )
        summary = {"polled": 0, "finished": [], "errors": []}
        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            worker._reconcile(summary)

        updated = self.runner.get_job(job.id)
        self.assertEqual(summary["polled"], 1)
        self.assertEqual(updated.status, JobStatus.RUNNING)
        worker.release()

    def test_external_status_routing_uses_cli_not_mcp_push_ack_provider(self):
        job = SimpleNamespace(
            id="external-job", account_id="account-alice", run_origin="external"
        )
        runner = MagicMock()
        runner.get_job.return_value = job
        expected = SimpleNamespace(status=JobStatus.RUNNING)
        runner.check_status.return_value = expected
        mcp_provider = MagicMock()
        router = AccountRoutedStatusProvider(
            runner, {"account-alice": mcp_provider}
        )

        result = router.check_status(job.id)

        self.assertIs(result, expected)
        runner.check_status.assert_called_once_with(job.id)
        mcp_provider.check_status.assert_not_called()

    def test_external_outputs_use_separate_account_routed_cli_adapter(self):
        class Adapter:
            def __init__(self, value):
                self.value = value

            def list_outputs(self, job, version):
                return self.value

            def download_output_zip(self, job, version, remote_name, destination):
                return self.value

        internal_adapter = Adapter("mcp-internal")
        external_adapter = Adapter("cli-external")
        router = AccountRoutedOutputAdapter(
            {self.alice.id: internal_adapter},
            external_adapters_by_account={self.alice.id: external_adapter},
        )
        internal_job = SimpleNamespace(account_id=self.alice.id, run_origin="kagglefleet")
        external_job = SimpleNamespace(account_id=self.alice.id, run_origin="external")

        self.assertEqual(router.list_outputs(internal_job, "1"), "mcp-internal")
        self.assertEqual(
            router.list_outputs(external_job, "external-latest:2026-12-03T10:00:00+00:00"),
            "cli-external",
        )
