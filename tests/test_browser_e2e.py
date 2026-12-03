"""Real-browser E2E tests through the actual KaggleFleet HTTP server.

All Kaggle submission is replaced by FakeAdapter. No Kaggle write operation
or external Kaggle API call is performed by these tests.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api", reason="Install the optional browser test dependency")
from playwright.sync_api import sync_playwright

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner
from kaggle_fleet.models import JobStatus, utc_now_iso
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.server.http_server import KaggleFleetServer
from kaggle_fleet.source_manager import SourceManager
from kaggle_fleet.storage import StorageEngine


CHROME = (
    os.environ.get("KAGGLEFLEET_CHROME")
    or shutil.which("google-chrome")
    or shutil.which("google-chrome-stable")
    or shutil.which("chromium")
    or shutil.which("chromium-browser")
)


class FakeBrowserAdapter:
    name = "browser-e2e-fake"

    def __init__(self, runner):
        self.runner = runner
        self.calls = []
        self.raise_uncertain = False

    def submit(self, job_id, accelerator, max_runtime):
        self.calls.append({
            "job_id": job_id,
            "accelerator": accelerator,
            "max_runtime": max_runtime,
        })

        if self.raise_uncertain:
            raise TimeoutError("simulated submission timeout")

        job = self.runner.get_job(job_id)
        job.status = JobStatus.RUNNING
        job.started_at = utc_now_iso()
        self.runner.save_job(job)
        return job


@unittest.skipUnless(CHROME, "Google Chrome/Chromium executable is unavailable")
class TestBrowserExperimentFlow(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="kfleet-browser-e2e-"))
        self.server = None
        self.playwright = None
        self.browser = None

        self.notebooks_dir = self.tmp / "notebooks" / "current"
        self.notebooks_dir.mkdir(parents=True)

        self.notebook_path = self.notebooks_dir / "browser-test.ipynb"
        self.notebook_path.write_text(json.dumps({
            "cells": [
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": ["# Browser E2E notebook"],
                },
                {
                    "cell_type": "code",
                    "execution_count": 1,
                    "metadata": {},
                    "outputs": [{
                        "output_type": "stream",
                        "name": "stdout",
                        "text": ["old output"],
                    }],
                    "source": ["epochs = 1\n", "print(epochs)"],
                },
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }), encoding="utf-8")

        self.storage = StorageEngine(base_dir=self.tmp / "hub")
        self.accounts = AccountManager(storage=self.storage)
        self.account = self.accounts.add_account(
            "Browser E2E",
            "browser-e2e-user",
            credentials={"key": "fake-browser-test-key"},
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

        self.server = KaggleFleetServer(
            host="127.0.0.1",
            port=0,
            account_manager=self.accounts,
            notebook_manager=self.notebook_manager,
            runner=self.runner,
            storage=self.storage,
            background_worker=False,
        )

        # Keep all generated snapshots isolated from the user's real hub.
        source_manager = SourceManager(snapshot_root=self.tmp / "snapshots")
        self.server.dispatcher.source_manager = source_manager
        self.server.dispatcher.preflight.source_manager = source_manager
        self.server.dispatcher.controller.source_manager = source_manager

        self.adapter = FakeBrowserAdapter(self.runner)
        self.server.dispatcher.controller.adapter = self.adapter

        self.server.start_background()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

        self.playwright = sync_playwright().start()
        self.browser = self.playwright.chromium.launch(
            headless=True,
            executable_path=CHROME,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        self.page = self.browser.new_page()
        self.page_errors = []
        self.page.on("pageerror", lambda error: self.page_errors.append(str(error)))

    def tearDown(self):
        if self.browser is not None:
            self.browser.close()
        if self.playwright is not None:
            self.playwright.stop()
        if self.server is not None:
            self.server.shutdown()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def open_launch_page(self):
        response = self.page.goto(self.base_url, wait_until="networkidle")
        self.assertIsNotNone(response)
        self.assertEqual(response.status, 200)

        self.page.locator('[data-tab="launch"]').click()
        self.page.locator("#f-notebook").wait_for(state="visible")

        expected_notebook = str(self.notebook_path.resolve())
        self.page.wait_for_function(
            """(expected) => Array.from(document.querySelector("#f-notebook").options)
                .some(option => option.value === expected)""",
            arg=expected_notebook,
        )
        self.page.wait_for_function(
            """() => Array.from(document.querySelector("#f-account").options)
                .some(option => option.value.length > 0)"""
        )

        self.page.locator("#f-notebook").select_option(expected_notebook)
        self.page.locator("#f-account").select_option(self.account.id)

    def start_preflight(self):
        invalid_fields = self.page.locator("#launch-form").evaluate(
            """form => Array.from(form.elements)
                .filter(element => !element.checkValidity())
                .map(element => `${element.id}: ${element.validationMessage}`)"""
        )
        self.assertEqual(invalid_fields, [], f"Invalid launch form fields: {invalid_fields}")

        with self.page.expect_response(
            lambda response: (
                response.url.endswith("/api/preflight")
                and response.request.method == "POST"
            )
        ) as response_info:
            self.page.locator("#btn-launch").click()

        response = response_info.value
        self.assertEqual(response.status, 200, response.text())

        prepared = response.json()
        self.page.wait_for_selector("#review-modal:not(.hidden)")
        return prepared

    def test_browser_review_confirm_submits_exactly_once(self):
        self.open_launch_page()

        self.page.locator("#f-maxrun").fill("2.5")
        self.page.locator("#f-params").fill("epochs=2\nlearning_rate=0.001")
        self.page.locator("#f-strip").check()

        # Auto-download must be off for the single-run confirmation flow.
        self.assertFalse(self.page.locator("#f-download").is_checked())

        prepared = self.start_preflight()
        self.assertTrue(prepared["ok"], prepared)

        # Merely opening Review must not submit a job.
        self.assertEqual(self.adapter.calls, [])
        self.assertTrue(self.page.locator("#review-summary").inner_text())
        self.assertGreater(
            self.page.locator("#review-checks .review-check").count(),
            0,
        )
        self.assertIn("epochs", self.page.locator("#review-summary").inner_text())

        with self.page.expect_response(
            lambda response: (
                "/api/confirmations/" in response.url
                and response.url.endswith("/confirm")
                and response.request.method == "POST"
            )
        ) as response_info:
            self.page.locator("#btn-review-confirm").click()

        response = response_info.value
        self.assertEqual(response.status, 201, response.text())
        result = response.json()
        self.assertTrue(result["success"], result)

        self.page.wait_for_function(
            "() => document.querySelector('#review-modal').classList.contains('hidden')"
        )

        self.assertEqual(len(self.adapter.calls), 1)
        self.assertEqual(self.adapter.calls[0]["max_runtime"], 9000)

        jobs = self.runner.list_jobs()
        self.assertEqual(len(jobs), 1)

        job = jobs[0]
        self.assertEqual(job.status, JobStatus.RUNNING)
        self.assertEqual(job.params, {
            "epochs": 2,
            "learning_rate": 0.001,
        })
        self.assertTrue(job.strip_outputs)
        self.assertFalse(job.auto_download)
        self.assertIsNotNone(job.source_hash)
        self.assertIsNotNone(job.staged_notebook_hash)
        self.assertNotEqual(job.source_hash, job.staged_notebook_hash)

        staged = Path(job.staging_path) / self.notebook_path.name
        staged_data = json.loads(staged.read_text(encoding="utf-8"))
        code_cells = [
            cell for cell in staged_data["cells"]
            if cell.get("cell_type") == "code"
        ]
        self.assertEqual(code_cells[0]["outputs"], [])
        staged_code = "\\n".join(
            "".join(cell.get("source", []))
            for cell in code_cells
        )
        self.assertIn("epochs = 2", staged_code)
        self.assertIn("learning_rate = 0.001", staged_code)
        self.assertEqual(self.page_errors, [])

    def test_unknown_outcome_is_not_retried_after_reload(self):
        self.adapter.raise_uncertain = True
        self.open_launch_page()

        prepared = self.start_preflight()
        self.assertTrue(prepared["ok"], prepared)
        self.assertEqual(self.adapter.calls, [])

        with self.page.expect_response(
            lambda response: (
                "/api/confirmations/" in response.url
                and response.url.endswith("/confirm")
                and response.request.method == "POST"
            )
        ) as response_info:
            self.page.locator("#btn-review-confirm").click()

        response = response_info.value
        self.assertEqual(response.status, 202, response.text())
        result = response.json()
        self.assertTrue(result["uncertain"])
        self.assertFalse(result["retry_safe"])

        self.page.wait_for_function(
            """() => document.querySelector("#review-result").textContent
                .toLowerCase().includes("do not submit another run yet")"""
        )
        self.assertTrue(self.page.locator("#btn-review-confirm").is_hidden())
        self.assertTrue(self.page.locator("#btn-review-inspect").is_visible())
        self.assertEqual(len(self.adapter.calls), 1)

        # Inspecting server state is read-only and must not invoke the adapter.
        with self.page.expect_response(
            lambda response: (
                "/api/confirmations/" in response.url
                and response.request.method == "GET"
            )
        ):
            self.page.locator("#btn-review-inspect").click()

        self.page.wait_for_function(
            "() => document.querySelector('#review-result').textContent.includes('consumed')"
        )
        self.assertEqual(len(self.adapter.calls), 1)

        # Reload must not replay a confirmation or retry an ambiguous push.
        self.page.reload(wait_until="networkidle")
        self.assertEqual(len(self.adapter.calls), 1)

        jobs = self.runner.list_jobs()
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].status, JobStatus.UNKNOWN)
        self.assertTrue(jobs[0].status_uncertain)
        self.assertEqual(self.page_errors, [])

    def test_unknown_submission_can_be_reconciled_from_jobs(self):
        self.adapter.raise_uncertain = True
        self.open_launch_page()
        prepared = self.start_preflight()
        self.assertTrue(prepared["ok"], prepared)

        with self.page.expect_response(
            lambda response: response.url.endswith("/confirm")
            and response.request.method == "POST"
        ) as response_info:
            self.page.locator("#btn-review-confirm").click()
        self.assertEqual(response_info.value.status, 202)
        self.page.wait_for_function(
            "() => document.querySelector('#review-modal').classList.contains('hidden') === false"
        )
        self.page.locator("#review-modal [aria-label='Close review']").click()

        self.page.locator('[data-tab="jobs"]').click()
        reconcile_button = self.page.locator('[data-job="reconcile"]')
        reconcile_button.wait_for(state="visible")
        reconcile_button.click()

        target_text = self.page.locator("#reconcile-target").inner_text()
        self.assertIn(self.account.username + "/browser-test", target_text)
        self.page.locator("#reconcile-version").fill("7654321")
        self.page.locator("#reconcile-status").select_option("RUNNING")
        self.page.locator("#reconcile-note").fill(
            "Verified the exact kernel version page in Kaggle UI; it is running."
        )
        self.page.locator("#reconcile-ack").check()

        with self.page.expect_response(
            lambda response: response.url.endswith("/reconcile")
            and response.request.method == "POST"
        ) as reconciliation_response:
            self.page.locator("#btn-reconcile-submit").click()

        response = reconciliation_response.value
        self.assertEqual(response.status, 200, response.text())
        result = response.json()
        self.assertTrue(result["success"], result)
        self.assertEqual(result["job"]["status"], JobStatus.RUNNING)
        self.assertEqual(result["job"]["remote_version_after"], "7654321")
        self.assertEqual(len(self.adapter.calls), 1)

        job = self.runner.get_job(result["job"]["id"])
        self.assertEqual(job.remote_version_source, "operator_attestation")
        self.page.wait_for_function(
            "() => document.querySelector('[data-job=\"reconcile\"]')?.textContent.includes('Update verified status')"
        )
        self.assertTrue(self.page.locator('[data-job="logs"]').is_disabled())
        self.assertTrue(self.page.locator('[data-job="status"]').is_disabled())
        self.assertTrue(self.page.locator('[data-job="download"]').is_disabled())
        self.assertFalse(self.page.locator('[data-job="stop"]').count())
        self.assertEqual(self.page_errors, [])

    def test_closing_review_cancels_confirmation_without_submission(self):
        self.open_launch_page()
        prepared = self.start_preflight()
        self.assertTrue(prepared["ok"], prepared)
        self.assertEqual(self.adapter.calls, [])

        self.page.locator("#review-modal [aria-label='Close review']").click()
        self.page.wait_for_function(
            "() => document.querySelector('#review-modal').classList.contains('hidden')"
        )

        confirmation_url = (
            f"{self.base_url}/api/confirmations/{prepared['confirmation_id']}"
        )
        deadline = time.monotonic() + 5
        confirmation = None

        while time.monotonic() < deadline:
            response = self.page.request.get(confirmation_url)
            if response.ok:
                confirmation = response.json().get("confirmation")
                if confirmation and confirmation.get("status") == "cancelled":
                    break
            time.sleep(0.05)

        self.assertIsNotNone(confirmation)
        self.assertEqual(confirmation["status"], "cancelled")
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(self.runner.list_jobs(), [])
        self.assertEqual(self.page_errors, [])

    def test_auto_download_default_is_scoped_to_queue_and_sweep(self):
        self.open_launch_page()
        download = self.page.locator("#f-download")
        run_hint = self.page.locator("#launch-form .mode-run-only.hint")

        self.assertFalse(download.is_checked())
        self.assertTrue(run_hint.is_visible())

        self.page.locator('[data-mode="queue"]').click()
        self.assertTrue(download.is_checked())
        self.assertFalse(run_hint.is_visible())

        # Preserve an intentional choice while moving between the two
        # background execution modes.
        download.uncheck()
        self.page.locator('[data-mode="sweep"]').click()
        self.assertFalse(download.is_checked())
        download.check()

        self.page.locator('[data-mode="run"]').click()
        self.assertFalse(download.is_checked())
        self.assertTrue(run_hint.is_visible())

        self.page.locator('[data-mode="queue"]').click()
        self.assertTrue(download.is_checked())


if __name__ == "__main__":
    unittest.main()
