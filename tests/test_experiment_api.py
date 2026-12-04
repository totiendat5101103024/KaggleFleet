"""API contract tests for the two-step Experiment Controller flow."""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner
from kaggle_fleet.models import JobRecord, JobStatus, OwnerType, SourceMode, utc_now_iso
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.server.api_handlers import ApiDispatcher
from kaggle_fleet.source_manager import SourceManager
from kaggle_fleet.storage import StorageEngine


class FakeAdapter:
    name = "api-test-fake"

    def __init__(self, runner):
        self.runner = runner
        self.calls = []

    def submit(self, job_id, accelerator, max_runtime):
        self.calls.append({
            "job_id": job_id,
            "accelerator": accelerator,
            "max_runtime": max_runtime,
        })
        job = self.runner.get_job(job_id)
        job.status = JobStatus.RUNNING
        job.started_at = utc_now_iso()
        self.runner.save_job(job)
        return job


class TestExperimentApi(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.notebooks_dir = self.tmp / "notebooks" / "current"
        self.notebooks_dir.mkdir(parents=True)

        self.notebook_path = self.notebooks_dir / "api-test.ipynb"
        self.notebook_path.write_text(json.dumps({
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": 1,
                    "metadata": {},
                    "outputs": [{
                        "output_type": "stream",
                        "name": "stdout",
                        "text": ["old output"],
                    }],
                    "source": ["epochs = 1\\n", "print(epochs)"],
                }
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }), encoding="utf-8")

        self.storage = StorageEngine(base_dir=self.tmp / "hub")
        self.accounts = AccountManager(storage=self.storage)
        self.account = self.accounts.add_account(
            "API Test",
            "api-test-user",
            credentials={"key": "test-key"},
            make_active=True,
        )
        self.accounts.update_account(self.account.id, status="valid")

        self.notebook_manager = NotebookManager(
            notebooks_dir=self.notebooks_dir,
            staging_dir=self.tmp / "staging",
        )
        self.runner = KaggleRunner(
            account_manager=self.accounts,
            notebook_manager=self.notebook_manager,
            storage=self.storage,
            outputs_dir=self.tmp / "outputs",
        )
        self.api = ApiDispatcher(
            account_manager=self.accounts,
            notebook_manager=self.notebook_manager,
            runner=self.runner,
            storage=self.storage,
        )

        # Keep all snapshots and test artifacts inside this fixture.
        self.sources = SourceManager(snapshot_root=self.tmp / "snapshots")
        self.api.source_manager = self.sources
        self.api.preflight.source_manager = self.sources
        self.api.controller.source_manager = self.sources

        self.entry = self.api.registry.register(
            owner_type=OwnerType.PERSONAL,
            source_mode=SourceMode.LOCAL_WORKSPACE,
            local_path=self.notebook_path,
            experiment_code="API-TEST",
            seed=7,
        )
        self.adapter = FakeAdapter(self.runner)
        self.api.controller.adapter = self.adapter

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def preflight(self, **overrides):
        body = {
            "notebook": self.entry.notebook_id,
            "account_id": self.account.id,
            "accelerator": "NvidiaTeslaT4",
            "enable_internet": True,
            "auto_download": False,
            "max_chains": 1,
        }
        body.update(overrides)
        return self.api.dispatch("POST", "/api/preflight", body_data=body)

    def test_preflight_confirm_preserves_options_and_transformed_hash(self):
        status, payload = self.preflight(
            version_label="CIFAR100_seed44_baseline",
            competition_sources=["owner/competition"],
            kernel_sources=["owner/source-kernel"],
            model_sources=["owner/model"],
            params=["epochs=3", "learning_rate=0.001"],
            strip_outputs=True,
            max_runtime_hours="2.5",
        )
        self.assertEqual(status, 200, payload)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["requires_confirmation"])

        record = self.api.controller.get(payload["confirmation_id"])
        options = record["options"]
        self.assertEqual(options["version_label"], "CIFAR100_seed44_baseline")
        self.assertEqual(options["competition_sources"], ["owner/competition"])
        self.assertEqual(options["kernel_sources"], ["owner/source-kernel"])
        self.assertEqual(options["model_sources"], ["owner/model"])
        self.assertEqual(options["params"], {
            "epochs": 3,
            "learning_rate": 0.001,
        })
        self.assertTrue(options["strip_outputs"])
        self.assertFalse(options["auto_download"])
        self.assertEqual(record["max_runtime"], 9000)

        status, result = self.api.dispatch(
            "POST",
            f"/api/confirmations/{payload['confirmation_id']}/confirm",
            body_data={"token": payload["token"]},
        )
        self.assertEqual(status, 201, result)
        self.assertTrue(result["success"])
        self.assertEqual(len(self.adapter.calls), 1)
        self.assertEqual(self.adapter.calls[0]["max_runtime"], 9000)

        job = self.runner.get_job(result["job"]["id"])
        self.assertEqual(job.params, options["params"])
        self.assertEqual(job.version_label, "CIFAR100_seed44_baseline")
        self.assertTrue(job.strip_outputs)
        self.assertEqual(job.source_mode, SourceMode.LOCAL_WORKSPACE)
        self.assertIsNotNone(job.source_hash)
        self.assertIsNotNone(job.staged_notebook_hash)
        self.assertNotEqual(job.source_hash, job.staged_notebook_hash)

        staged = Path(job.staging_path) / self.notebook_path.name
        self.assertEqual(
            hashlib.sha256(staged.read_bytes()).hexdigest(),
            job.staged_notebook_hash,
        )

    def test_auto_download_is_rejected_until_zip_selection_is_available(self):
        status, payload = self.preflight(auto_download=True)
        self.assertEqual(status, 422, payload)
        self.assertIn("auto_download", payload["error"])
        self.assertEqual(self.api.controller.list(), [])
        self.assertEqual(self.runner.list_jobs(), [])

    def test_local_data_and_chaining_are_rejected_without_side_effects(self):
        for overrides in (
            {"local_data": ["private-data"]},
            {"max_chains": 2},
            {"stop_file": "STOP"},
            {"force": True},
        ):
            with self.subTest(overrides=overrides):
                status, payload = self.preflight(**overrides)
                self.assertEqual(status, 422, payload)
                self.assertEqual(self.api.controller.list(), [])
                self.assertEqual(self.runner.list_jobs(), [])

    def test_invalid_runtime_is_rejected(self):
        for overrides in (
            {"max_runtime_hours": "nan"},
            {"max_runtime_hours": "13"},
            {"max_runtime": 10, "max_runtime_hours": 1},
        ):
            with self.subTest(overrides=overrides):
                status, _ = self.preflight(**overrides)
                self.assertEqual(status, 400)

    def test_invalid_parameter_is_rejected_before_confirmation(self):
        status, payload = self.preflight(params=["not valid=3"])
        self.assertEqual(status, 400, payload)
        self.assertEqual(self.api.controller.list(), [])

    def test_submitted_reconciliation_attaches_operator_verified_version(self):
        class UnknownAdapter:
            name = "api-unknown-test"

            def submit(inner_self, job_id, accelerator, max_runtime):
                job = self.runner.get_job(job_id)
                job.status = JobStatus.UNKNOWN
                job.status_uncertain = True
                job.submission_phase = "outcome_unknown"
                self.runner.save_job(job)
                return job

        self.api.controller.adapter = UnknownAdapter()
        status, prepared = self.preflight()
        self.assertEqual(status, 200, prepared)

        status, uncertain = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/confirm",
            body_data={"token": prepared["token"]},
        )
        self.assertEqual(status, 202, uncertain)
        self.assertTrue(uncertain["uncertain"])

        status, unresolved = self.api.dispatch(
            "GET", "/api/confirmations/recovery-required"
        )
        self.assertEqual(status, 200, unresolved)
        self.assertEqual(
            unresolved["confirmations"][0]["confirmation_id"],
            prepared["confirmation_id"],
        )
        self.assertNotIn("token", unresolved["confirmations"][0])

        status, bad = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/reconcile",
            body_data={
                "resolution": "submitted",
                "acknowledgement": "yes",
                "remote_version_id": "123456",
                "observed_status": JobStatus.RUNNING,
                "note": "Checked the exact kernel version in Kaggle.",
            },
        )
        self.assertEqual(status, 409, bad)

        status, bad_status = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/reconcile",
            body_data={
                "resolution": "submitted",
                "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
                "remote_version_id": "123456",
                "observed_status": ["RUNNING"],
                "note": "Checked the exact kernel version in Kaggle UI.",
            },
        )
        self.assertEqual(status, 409, bad_status)

        status, resolved = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/reconcile",
            body_data={
                "resolution": "submitted",
                "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
                "remote_version_id": "123456",
                "observed_status": JobStatus.RUNNING,
                "note": "Checked the exact kernel version in Kaggle UI; it is running.",
            },
        )
        self.assertEqual(status, 200, resolved)
        self.assertTrue(resolved["success"])
        self.assertEqual(resolved["job"]["status"], JobStatus.RUNNING)
        self.assertEqual(resolved["job"]["remote_version_after"], "123456")
        self.assertEqual(resolved["job"]["remote_version_source"], "operator_attestation")
        self.assertNotIn("token", resolved["confirmation"])

        status, remaining = self.api.dispatch(
            "GET", "/api/confirmations/recovery-required"
        )
        self.assertEqual(status, 200)
        self.assertEqual(remaining["confirmations"], [])

    def test_submitted_reconciliation_happy_path_api(self):
        class UnknownAdapter:
            name = "api-unknown-test"

            def submit(inner_self, job_id, accelerator, max_runtime):
                job = self.runner.get_job(job_id)
                job.status = JobStatus.UNKNOWN
                job.status_uncertain = True
                job.submission_phase = "outcome_unknown"
                self.runner.save_job(job)
                return job

        self.api.controller.adapter = UnknownAdapter()
        status, prepared = self.preflight()
        self.assertEqual(status, 200, prepared)

        status, uncertain = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/confirm",
            body_data={"token": prepared["token"]},
        )
        self.assertEqual(status, 202, uncertain)
        self.assertTrue(uncertain["uncertain"])

        status, unresolved = self.api.dispatch(
            "GET", "/api/confirmations/recovery-required"
        )
        self.assertEqual(status, 200, unresolved)
        self.assertEqual(
            unresolved["confirmations"][0]["confirmation_id"],
            prepared["confirmation_id"],
        )
        self.assertNotIn("token", unresolved["confirmations"][0])

        status, bad = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/reconcile",
            body_data={
                "resolution": "submitted",
                "acknowledgement": "yes",
                "remote_version_id": "123456",
                "observed_status": JobStatus.RUNNING,
                "note": "Checked the exact kernel version in Kaggle.",
            },
        )
        self.assertEqual(status, 409, bad)

        status, resolved = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/reconcile",
            body_data={
                "resolution": "submitted",
                "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
                "remote_version_id": "123456",
                "observed_status": JobStatus.RUNNING,
                "note": "Checked the exact kernel version in Kaggle UI; it is running.",
            },
        )
        self.assertEqual(status, 200, resolved)
        self.assertTrue(resolved["success"])
        self.assertEqual(resolved["job"]["status"], JobStatus.RUNNING)
        self.assertEqual(resolved["job"]["remote_version_after"], "123456")
        self.assertEqual(resolved["job"]["remote_version_source"], "operator_attestation")
        self.assertNotIn("token", resolved["confirmation"])

        status, remaining = self.api.dispatch(
            "GET", "/api/confirmations/recovery-required"
        )
        self.assertEqual(status, 200)
        self.assertEqual(remaining["confirmations"], [])

    def test_api_dispatcher_injects_mcp_output_and_status_providers(self):
        output_adapter = object()
        status_provider = object()
        api = ApiDispatcher(
            account_manager=self.accounts,
            notebook_manager=self.notebook_manager,
            runner=self.runner,
            storage=self.storage,
            output_adapter=output_adapter,
            status_provider=status_provider,
        )
        self.assertIs(api.output_manager.adapter, output_adapter)
        self.assertIs(api.monitor.status_provider, status_provider)

    def test_bulk_download_route_is_disabled(self):
        status, payload = self.api.dispatch("POST", "/api/runs/job_1/download")
        self.assertEqual(status, 410, payload)
        self.assertTrue(payload["zip_only"])

    def test_outputs_route_requires_exact_version_and_uses_injected_adapter(self):
        job = JobRecord(
            id="job_m22", account_id=self.account.id, username="api-test-user",
            kernel_slug="api-test", kernel_id="api-test-user/api-test",
            title="M22 test", notebook_path="", staging_path="",
            status=JobStatus.COMPLETE, remote_version_after="7",
            remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class FakeOutputAdapter:
            def __init__(inner_self):
                inner_self.calls = []

            def list_outputs(inner_self, selected_job, version):
                inner_self.calls.append((selected_job.id, version))
                from kaggle_fleet.output_manager import RemoteOutput
                return [RemoteOutput("metrics.zip", 128)]

            def download_output_zip(inner_self, selected_job, version, remote_name, destination):
                import zipfile
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(destination, "w") as archive:
                    archive.writestr("metrics.json", "{}")
                return destination

        adapter = FakeOutputAdapter()
        self.api.output_manager.adapter = adapter
        status, listing = self.api.dispatch("GET", f"/api/runs/{job.id}/outputs")
        self.assertEqual(status, 200, listing)
        self.assertEqual(listing["remote_version"], "7")
        self.assertEqual(listing["zip_files"], ["metrics.zip"])
        self.assertEqual(adapter.calls, [(job.id, "7")])

    def test_monitor_route_uses_injected_status_provider(self):
        job = JobRecord(
            id="job_monitor", account_id=self.account.id, username="api-test-user",
            kernel_slug="api-test", kernel_id="api-test-user/api-test",
            title="Monitor test", notebook_path="", staging_path="",
            status=JobStatus.RUNNING, remote_version_after="7",
            remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class FakeStatusProvider:
            def check_status(inner_self, job_id):
                selected = self.runner.get_job(job_id)
                selected.status = JobStatus.COMPLETE
                selected.status_uncertain = False
                return selected

        self.api.monitor.status_provider = FakeStatusProvider()
        status, payload = self.api.dispatch("GET", f"/api/runs/{job.id}/monitor")
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["snapshot"]["status"], JobStatus.COMPLETE)
        self.assertTrue(payload["snapshot"]["version_pinned"])

    def test_download_zip_route_uses_selected_adapter(self):
        import zipfile
        from kaggle_fleet.output_manager import RemoteOutput

        job = JobRecord(
            id="job_zip", account_id=self.account.id, username="api-test-user",
            kernel_slug="api-test", kernel_id="api-test-user/api-test",
            title="ZIP test", notebook_path="", staging_path="",
            status=JobStatus.COMPLETE, remote_version_after="7",
            remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class FakeOutputAdapter:
            def list_outputs(inner_self, selected_job, version):
                return [RemoteOutput("metrics.zip", 128)]

            def download_output_zip(inner_self, selected_job, version, remote_name, destination):
                with zipfile.ZipFile(destination, "w") as archive:
                    archive.writestr("metrics.json", "{}")
                return destination

        self.api.output_manager.adapter = FakeOutputAdapter()
        destination = self.tmp / "zip-destination"
        destination.mkdir()
        status, payload = self.api.dispatch(
            "POST",
            f"/api/runs/{job.id}/download-zip",
            body_data={"zip": "metrics.zip", "destination": str(destination), "version": "7"},
        )
        self.assertEqual(status, 200, payload)
        self.assertTrue((destination / "metrics.zip").is_file())
        self.assertEqual(payload["record"]["remote_version"], "7")

    def test_download_zip_route_uses_safe_per_job_directory_when_destination_omitted(self):
        import zipfile
        from kaggle_fleet.output_manager import RemoteOutput

        job = JobRecord(
            id="job_zip_default", account_id=self.account.id, username="api-test-user",
            kernel_slug="api-test-default-dir", kernel_id="api-test-user/api-test-default-dir",
            title="ZIP default destination test", notebook_path="", staging_path="",
            status=JobStatus.COMPLETE, remote_version_after="11",
            remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class FakeOutputAdapter:
            def list_outputs(inner_self, selected_job, version):
                return [RemoteOutput("metrics.zip", 128)]

            def download_output_zip(inner_self, selected_job, version, remote_name, destination):
                with zipfile.ZipFile(destination, "w") as archive:
                    archive.writestr("metrics.json", "{}")
                return destination

        self.api.output_manager.adapter = FakeOutputAdapter()
        status, listing = self.api.dispatch("GET", f"/api/runs/{job.id}/outputs")
        self.assertEqual(status, 200, listing)
        expected_dir = self.runner.outputs_dir / job.kernel_slug
        self.assertEqual(Path(listing["destination_directory"]), expected_dir)

        status, payload = self.api.dispatch(
            "POST",
            f"/api/runs/{job.id}/download-zip",
            body_data={"zip": "metrics.zip", "version": "11"},
        )
        self.assertEqual(status, 200, payload)
        self.assertTrue((expected_dir / "metrics.zip").is_file())
        self.assertEqual(payload["record"]["remote_version"], "11")
        self.assertEqual(
            Path(payload["record"]["local_file_path"]),
            expected_dir / "metrics.zip",
        )

    def test_legacy_direct_run_endpoint_remains_disabled(self):
        status, payload = self.api.dispatch(
            "POST",
            "/api/runs",
            body_data={"notebook": self.entry.notebook_id},
        )
        self.assertEqual(status, 410, payload)
        self.assertTrue(payload["requires_confirmation"])
        self.assertEqual(self.runner.list_jobs(), [])


if __name__ == "__main__":
    unittest.main()
