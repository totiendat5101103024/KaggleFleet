"""Regression tests for bugs found in review (status parsing, slug lookups,
chains, bridge slugs, watchdog, queue snapshots, corrupt state files)."""

from __future__ import annotations

import os
import stat
import time
from unittest.mock import MagicMock, patch

from kaggle_fleet.kaggle_runner import kernel_state, validate_slug
from kaggle_fleet.models import JobStatus, RunOptions
from kaggle_fleet.scheduler import bridge_dataset_slug
from kaggle_fleet.watchdog import OpsWatchdog

from tests.test_phase2 import Phase2Base


class TestStatusParsing(Phase2Base):
    def test_kernel_id_never_decides_the_state(self):
        self.assertEqual(kernel_state('alice/autocomplete-bert has status "KernelWorkerStatus.RUNNING"',
                                      "alice/autocomplete-bert"), JobStatus.RUNNING)
        self.assertEqual(kernel_state('alice/running-mean has status "KernelWorkerStatus.ERROR"',
                                      "alice/running-mean"), JobStatus.ERROR)
        self.assertEqual(kernel_state('queue-bob/x has status "KernelWorkerStatus.COMPLETE"'),
                         JobStatus.COMPLETE)
        self.assertEqual(kernel_state('a/b has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"'),
                         JobStatus.CANCELLED)
        self.assertIsNone(kernel_state('a/b has status "KernelWorkerStatus.WHATEVER"'))
        self.assertEqual(kernel_state("a/complete-x is running", "a/complete-x"), JobStatus.RUNNING)

    def test_check_status_end_to_end(self):
        job = self.add_job(self.alice, status=JobStatus.RUNNING, slug="autocomplete-bert")
        self.assertEqual(self.runner.check_status(job.id).status, JobStatus.RUNNING)
        self.kaggle.status["alice/autocomplete-bert"] = "error"
        self.assertEqual(self.runner.check_status(job.id).status, JobStatus.ERROR)

    def test_finished_or_superseded_jobs_are_not_overwritten(self):
        old = self.add_job(self.alice, status=JobStatus.DOWNLOADED, slug="train")
        self.runner.check_status(old.id)                          # Kaggle says the slug runs again
        self.assertEqual(self.runner.get_job(old.id).status, JobStatus.DOWNLOADED)
        running_old = self.add_job(self.bob, status=JobStatus.RUNNING, slug="tr2", hours=2)
        newer = self.add_job(self.bob, status=JobStatus.RUNNING, slug="tr2")
        self.kaggle.status["bob/tr2"] = "complete"
        self.assertEqual(self.runner.check_status(running_old.id).status, JobStatus.RUNNING)
        self.assertEqual(self.runner.check_status(newer.id).status, JobStatus.COMPLETE)


class TestSlugLookup(Phase2Base):
    def test_slug_means_newest_job(self):
        old = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="train", hours=5)
        new = self.add_job(self.alice, status=JobStatus.RUNNING, slug="train")
        self.assertEqual(self.runner.get_job("train").id, new.id)
        self.assertEqual(self.runner.get_job("alice/train").id, new.id)
        self.assertEqual(self.runner.get_job(old.id).id, old.id)
        item = self.enqueue(depends_on=["train"])
        self.assertEqual(self.queue.dependencies(item)[0], "waiting")

    def test_slug_validation(self):
        self.assertEqual(validate_slug("nb-02-train"), "nb-02-train")
        for bad in ("../../x", "/abs", "Has Upper", "a", "x" * 51):
            with self.assertRaises(ValueError, msg=bad):
                validate_slug(bad)
        with self.assertRaises(ValueError):
            self.queue.add(RunOptions(notebook="train.ipynb", slug="../../etc"))
        with self.assertRaises(ValueError):
            self.runner.submit_job(RunOptions(notebook="train.ipynb", account_id="alice", slug="../x"))


class TestChains(Phase2Base):
    def test_after_chunk_job_id_waits_for_last_chunk(self):
        first = self.enqueue(account="alice", max_chains=2)
        self.queue.dispatch_ready()
        chunk1 = self.item(first.id)
        self.kaggle.status[self.runner.get_job(chunk1.job_id).kernel_id] = "complete"
        self.runner.check_status(chunk1.job_id)
        nxt = [i for i in self.queue.list() if i.chain_parent == first.id]
        self.assertEqual(len(nxt), 1)
        dependent = self.enqueue(depends_on=[chunk1.job_id])
        self.assertEqual(self.queue.dependencies(dependent)[0], "waiting")

    def test_stale_stop_file_from_an_earlier_run_is_ignored(self):
        out = self.tmp / "out" / "train"
        out.mkdir(parents=True)
        (out / "DONE").write_text("old")
        past = time.time() - 3 * 3600
        os.utime(out / "DONE", (past, past))
        prev = self.add_job(self.alice, status=JobStatus.DOWNLOADED, slug="train", output_dir=str(out))
        item = self.enqueue(account="alice")
        item.chain_parent, item.chain_stop_file, item.chain_index = prev.id, "DONE", 2
        self.assertEqual(self.queue._check_stop_file(item, [prev]), "go")
        (out / "DONE").write_text("new")                       # written by this chunk's download
        self.assertEqual(self.queue._check_stop_file(item, [prev]), "stop")

    def test_chain_does_not_hang_when_downloads_fail_or_are_off(self):
        prev = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="train")
        prev.auto_download = True
        self.runner.save_job(prev)
        item = self.enqueue(account="alice")
        item.chain_parent, item.chain_stop_file, item.chain_index = prev.id, "DONE", 2
        self.assertEqual(self.queue._check_stop_file(item, [prev]), "wait")
        self.queue._download_failures[prev.id] = 3
        self.assertEqual(self.queue._check_stop_file(item, [prev]), "go")
        self.queue._download_failures.clear()
        self.queue.downloads_enabled = False
        self.assertEqual(self.queue._check_stop_file(item, [prev]), "go")


class TestBridgeSlug(Phase2Base):
    def test_truncated_slugs_stay_distinct(self):
        a = self.add_job(self.alice, slug="fleet-02-train-resnet-lr-0-0003-seed-1")
        b = self.add_job(self.alice, slug="fleet-02-train-resnet-lr-0-0003-seed-2")
        sa, sb = bridge_dataset_slug(a), bridge_dataset_slug(b)
        self.assertNotEqual(sa, sb)
        self.assertLessEqual(max(len(sa), len(sb)), 50)
        short = self.add_job(self.alice, slug="prep")
        self.assertEqual(bridge_dataset_slug(short), "kfleet-alice-prep")


class TestWatchdogKeepsMismatchInvalid(Phase2Base):
    def test_only_undoes_its_own_invalid(self):
        wd = OpsWatchdog(self.runner)
        self.mgr.update_account(self.bob.id, status="invalid")       # e.g. identity mismatch from `account test`
        with patch.object(self.mgr, "run_kaggle", return_value=MagicMock(returncode=0, stdout="", stderr="")):
            wd.check_accounts(force=True, only="bob")
        self.assertEqual(self.mgr.get_account("bob").status, "invalid")
        self.assertIn("account test", wd._load()["accounts"][self.bob.id]["message"])


class TestQueueSnapshot(Phase2Base):
    def test_dispatcher_snapshot_keeps_new_priority(self):
        item = self.enqueue()
        snapshot = self.item(item.id)
        self.queue.set_priority(item.id, 9)
        self.queue._wait(snapshot, "a new wait reason")
        stored = self.item(item.id)
        self.assertEqual((stored.priority, stored.last_error), (9, "a new wait reason"))


class TestCorruptStateFile(Phase2Base):
    def test_corrupt_jobs_file_is_kept_before_being_replaced(self):
        self.add_job(self.alice, slug="keep-me")
        good = self.storage.jobs_file.read_text()
        self.storage.jobs_file.write_text(good[:-20])               # truncated JSON
        with patch("sys.stderr"):
            self.assertEqual(self.runner.list_jobs(), [])
        backups = list(self.storage.base_dir.glob("jobs.json.corrupt-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(stat.S_IMODE(os.stat(backups[0]).st_mode), 0o600)
        self.assertIn("keep-me", backups[0].read_text())
        with patch("sys.stderr"):
            self.runner.list_jobs()
        self.assertEqual(len(list(self.storage.base_dir.glob("jobs.json.corrupt-*"))), 1)

