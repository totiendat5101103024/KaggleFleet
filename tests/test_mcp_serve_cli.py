"""Personal-use MCP Dashboard wiring tests; no live Kaggle requests."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from kaggle_fleet import cli
from kaggle_fleet.models import JobStatus
from kaggle_fleet.worker import FleetWorker
from kaggle_fleet.scheduler import JobQueue, QueueOutputUnavailableError


class TestMCPServeCLI(unittest.TestCase):
    def test_mcp_account_is_opt_in(self):
        default_args = cli.build_parser().parse_args(["serve"])
        self.assertIsNone(default_args.mcp_account)
        enabled_args = cli.build_parser().parse_args(["serve", "--mcp-account", "alice"])
        self.assertEqual(enabled_args.mcp_account, "alice")

    def test_mcp_token_is_read_from_keyring(self):
        secret = "test-only-keyring-token"
        result = type("Result", (), {"returncode": 0, "stdout": secret + "\n"})()

        with patch("kaggle_fleet.cli.subprocess.run", return_value=result) as run:
            token = cli._read_mcp_bearer_token("alice")

        self.assertEqual(token, secret)
        self.assertEqual(
            run.call_args.args[0],
            [
                "secret-tool", "lookup",
                "service", "kagglefleet",
                "account", "alice",
            ],
        )
        self.assertEqual(run.call_args.kwargs["timeout"], 8)

    def test_missing_keyring_token_returns_empty_string(self):
        result = type("Result", (), {"returncode": 1, "stdout": ""})()

        with patch("kaggle_fleet.cli.subprocess.run", return_value=result):
            self.assertEqual(cli._read_mcp_bearer_token("alice"), "")

    def test_hidden_token_is_injected_without_being_printed_or_persisted(self):
        account = SimpleNamespace(id="account-alice", username="alice")
        other = SimpleNamespace(id="account-bob", username="bob")
        account_manager = Mock()
        account_manager.get_account.return_value = account
        account_manager.list_accounts.return_value = [account, other]
        runner = SimpleNamespace(notebook_manager=object(), storage=object())
        integration = object()
        backends = SimpleNamespace(output_adapter=object(), status_provider=object())
        args = SimpleNamespace(
            mcp_account="alice", host="127.0.0.1", port=8080, open=False,
            notebooks_dir=None, outputs_dir=None, allow_host=None, no_worker=True,
        )
        secret = "test-only-mcp-bearer-secret"
        output = io.StringIO()
        with (
            patch("kaggle_fleet.cli._read_mcp_bearer_token", return_value=secret) as token_lookup,
            patch("kaggle_fleet.mcp_integration.build_mcp_readonly_integration", return_value=integration) as build,
            patch("kaggle_fleet.mcp_integration.build_account_routed_backends", return_value=backends) as route,
            patch("kaggle_fleet.server.http_server.run_server", return_value=0) as run_server,
            contextlib.redirect_stdout(output),
        ):
            result = cli.cmd_serve(args, account_manager=account_manager, runner=runner)

        self.assertEqual(result, 0)
        token_lookup.assert_called_once_with("alice")
        build.assert_called_once_with(runner, account_id="account-alice", bearer_token=secret)
        route.assert_called_once_with(
            runner,
            mcp_integrations={"account-alice": integration},
            cli_account_ids=["account-bob"],
        )
        kwargs = run_server.call_args.kwargs
        self.assertIs(kwargs["output_adapter"], backends.output_adapter)
        self.assertIs(kwargs["status_provider"], backends.status_provider)
        self.assertEqual(kwargs["skip_auto_download_account_ids"], ("account-alice",))
        self.assertEqual(kwargs["background_worker"], False)
        self.assertIs(kwargs["discover_external_runs"], True)
        self.assertNotIn(secret, output.getvalue())


class TestMCPWorkerRouting(unittest.TestCase):
    def _worker(self, runner, *, status_provider=None, skip_ids=()):
        queue = Mock()
        queue._download_failures = {}
        with patch("kaggle_fleet.worker.JobQueue", return_value=queue):
            return FleetWorker(
                runner,
                watchdog=False,
                status_provider=status_provider,
                skip_auto_download_account_ids=skip_ids,
            )

    def test_reconcile_uses_injected_status_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Mock()
            runner.storage = SimpleNamespace(base_dir=Path(directory))
            active_job = SimpleNamespace(
                id="job-mcp", status=JobStatus.RUNNING, started_at="2026-12-01T00:00:00+00:00",
                kernel_id="alice/demo",
            )
            completed_job = SimpleNamespace(status=JobStatus.COMPLETE, kernel_id="alice/demo")
            runner.list_jobs.return_value = [active_job]
            provider = Mock()
            provider.check_status.return_value = completed_job
            worker = self._worker(runner, status_provider=provider)

            summary = {"polled": 0, "finished": [], "errors": []}
            worker._reconcile(summary)

            provider.check_status.assert_called_once_with("job-mcp")
            runner.check_status.assert_not_called()
            self.assertEqual(summary["polled"], 1)

    def test_worker_propagates_mcp_account_exclusions_to_queue(self):
        runner = Mock()
        runner.storage = SimpleNamespace(base_dir=Path("/tmp/kfleet-mcp-worker-test"))
        worker = self._worker(runner, skip_ids=("account-mcp",))
        self.assertEqual(
            worker.queue.skip_output_download_account_ids,
            frozenset({"account-mcp"}),
        )

    def test_mcp_account_skips_worker_bulk_download_but_cli_account_does_not(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Mock()
            runner.storage = SimpleNamespace(base_dir=Path(directory))
            runner.notifier = None
            now = datetime.now(timezone.utc).isoformat()
            mcp_job = SimpleNamespace(
                id="job-mcp", account_id="account-mcp", kernel_id="alice/demo",
                status=JobStatus.COMPLETE, auto_download=True, output_dir=None,
                completed_at=now, download_dir=None,
            )
            cli_job = SimpleNamespace(
                id="job-cli", account_id="account-cli", kernel_id="bob/demo",
                status=JobStatus.COMPLETE, auto_download=True, output_dir=None,
                completed_at=now, download_dir=None,
            )
            runner.list_jobs.return_value = [mcp_job, cli_job]
            runner.download_outputs.return_value = Path(directory) / "out"
            worker = self._worker(runner, skip_ids=("account-mcp",))

            summary = {"downloaded": []}
            worker._download_finished(summary)

            runner.download_outputs.assert_called_once_with("job-cli", output_dir=None)
            self.assertEqual(len(summary["downloaded"]), 1)
            self.assertEqual(summary["downloaded"][0]["job_id"], "job-cli")


class TestMCPQueueOutputGuards(unittest.TestCase):
    def _queue(self):
        runner = Mock()
        runner.storage = SimpleNamespace()
        queue = JobQueue(runner)
        queue.skip_output_download_account_ids = frozenset({"account-mcp"})
        return runner, queue

    def test_mcp_chain_stop_file_fails_clearly_instead_of_waiting_forever(self):
        _, queue = self._queue()
        queue._fail = Mock()
        previous = SimpleNamespace(
            id="job-mcp", queue_item_id=None,
            account_id="account-mcp", output_dir=None,
            auto_download=True,
        )
        item = SimpleNamespace(
            id="queue-next", chain_parent="job-mcp", chain_stop_file="DONE",
            chain_index=2,
        )

        result = queue._check_stop_file(item, [previous])

        self.assertEqual(result, "failed")
        queue._fail.assert_called_once()
        self.assertIn("MCP", queue._fail.call_args.args[1])

    def test_mcp_bridge_never_falls_back_to_cli_directory_download(self):
        runner, queue = self._queue()
        source = SimpleNamespace(
            id="job-mcp", account_id="account-mcp", output_dir=None,
            kernel_slug="demo", kernel_id="alice/demo",
        )

        with self.assertRaises(QueueOutputUnavailableError):
            queue._bridge([source], SimpleNamespace(username="bob"))

        runner.download_outputs.assert_not_called()


if __name__ == "__main__":
    unittest.main()
