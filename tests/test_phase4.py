"""
Roadmap phase 4: run / comparison reports, the sign-in watchdog and quota
digest, and the web panel's queue view, live logs, progress parsing and
artifact browser. No network: `subprocess.run` is the in-memory fake Kaggle CLI.
"""

from __future__ import annotations

import io
import json
import os
import stat
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from kaggle_fleet import cli, config
from kaggle_fleet.models import JobStatus, QueueState
from kaggle_fleet.run_reports import (
    UnsafePathError,
    build_compare_report,
    build_run_report,
    list_output_files,
    log_text,
    parse_progress,
    preview_file,
    render_run_report,
    resolve_inside,
    summary_text,
)
from kaggle_fleet.server.api_handlers import ApiDispatcher, RawResponse
from kaggle_fleet.server.http_server import KaggleFleetServer
from kaggle_fleet.watchdog import OpsWatchdog, classify_probe
from kaggle_fleet.worker import FleetWorker

from tests.test_phase2 import Phase2Base

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
EVIL_SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'


class Phase4Base(Phase2Base):
    def make_outputs(self, slug="exp", metrics=None, history=True, images=True) -> Path:
        out = self.tmp / "out" / slug
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(
            metrics if metrics is not None else {"val_loss": 0.25, "acc": 0.91,
                                                 "best": {"epoch": 7}, "loss_hist": [1.0, 0.5, 0.3]}))
        if history:
            (out / "history.csv").write_text("epoch,loss,val_acc\n1,0.9,0.5\n2,0.5,0.7\n3,0.4,0.8\n")
        if images:
            (out / "plots").mkdir(exist_ok=True)
            (out / "plots" / "loss.png").write_bytes(PNG)
            (out / "plots" / "evil.svg").write_bytes(EVIL_SVG)
        (out / "notes.txt").write_text("<b>not html</b>")
        return out

    def finished_job(self, slug="exp", params=None, **kw):
        out = self.make_outputs(slug, **kw)
        job = self.add_job(self.alice, status=JobStatus.DOWNLOADED, slug=slug,
                           runtime=754.0, output_dir=str(out))
        job.params = params or {"lr": 0.001, "FLEET_CHAIN_INDEX": 1}
        job.last_log_snippet = '[{"time": 754.0, "data": "Epoch 10/10 loss=0.21 val_acc=0.83\\n"}]'
        self.runner.save_job(job)
        return job

    def cli_json(self, *argv):
        buf = io.StringIO()
        with patch.object(cli, "StorageEngine", return_value=self.storage), \
                patch.object(cli, "AccountManager", return_value=self.mgr), \
                patch.object(cli, "NotebookManager", return_value=self.runner.notebook_manager), \
                patch.object(cli, "KaggleRunner", return_value=self.runner), \
                redirect_stdout(buf):
            code = cli.main([*argv, "--json"])
        return code, json.loads(buf.getvalue())


# -- progress parsing ------------------------------------------------------------

class TestProgress(Phase4Base):
    def test_keras_epoch_and_metrics(self):
        p = parse_progress("Epoch 1/10\n...\nEpoch 3/10\n120/120 - 4s - loss: 0.4100 - accuracy: 0.8800\n")
        self.assertEqual((p["kind"], p["current"], p["total"]), ("epoch", 3, 10))
        self.assertEqual(p["metrics"], {"loss": 0.41, "accuracy": 0.88})
        self.assertAlmostEqual(p["percent"], 30.0)

    def test_epoch_with_steps_and_key_values(self):
        p = parse_progress("epoch 2/4 step 50/100 loss=0.5 lr=3e-4 time=12.5")
        self.assertEqual(p["step"], 50)
        self.assertAlmostEqual(p["percent"], 37.5)          # (2 - 1 + 0.5) / 4
        self.assertEqual(p["metrics"], {"loss": 0.5, "lr": 3e-4})   # time is ignored

    def test_tqdm_and_percent(self):
        p = parse_progress("train:  45%|████▌     | 450/1000 [00:10<00:12, 44.1it/s]")
        self.assertEqual((p["kind"], p["step"], p["steps"], p["percent"]), ("step", 450, 1000, 45.0))
        self.assertEqual(parse_progress("Downloading 73% done")["percent"], 73.0)

    def test_kaggle_json_log_and_nothing(self):
        raw = json.dumps([{"stream_name": "stdout", "time": 3.0, "data": "Epoch 5/8\n"},
                          {"stream_name": "stdout", "time": 4.0, "data": "loss=0.3\n"}])
        self.assertEqual(log_text(raw), "Epoch 5/8\nloss=0.3\n")
        p = parse_progress(raw)
        self.assertEqual((p["current"], p["metrics"]), (5, {"loss": 0.3}))
        self.assertIsNone(parse_progress("hello world\nall good"))
        self.assertIsNone(parse_progress(""))
        self.assertEqual(log_text("not json"), "not json")


# -- safe output access ------------------------------------------------------------

class TestOutputAccess(Phase4Base):
    def test_resolve_inside_refuses_escapes(self):
        root = self.make_outputs()
        (self.tmp / "secret.txt").write_text("s")
        os.symlink(self.tmp / "secret.txt", root / "link.txt")
        os.symlink(self.tmp, root / "linkdir")
        self.assertEqual(resolve_inside(root, "plots/loss.png"), (root / "plots" / "loss.png").resolve())
        for bad in ("../secret.txt", "/etc/passwd", "plots/../../secret.txt", "link.txt",
                    "linkdir/secret.txt", "", "a\x00b"):
            with self.assertRaises(UnsafePathError, msg=bad):
                resolve_inside(root, bad)
        paths = [f["path"] for f in list_output_files(root)[0]]
        self.assertNotIn("link.txt", paths)
        self.assertFalse(any(p.startswith("linkdir") for p in paths))
        self.assertIn("plots/loss.png", paths)

    def test_preview_kinds(self):
        root = self.make_outputs()
        img = preview_file(root / "plots" / "loss.png")
        self.assertTrue(img["data_uri"].startswith("data:image/png;base64,"))
        table = preview_file(root / "history.csv")
        self.assertEqual(table["columns"], ["epoch", "loss", "val_acc"])
        self.assertEqual(len(table["rows"]), 3)
        self.assertEqual(preview_file(root / "notes.txt")["text"], "<b>not html</b>")
        (root / "blob.bin").write_bytes(b"\x00\x01\x02")
        self.assertEqual(preview_file(root / "blob.bin")["kind"], "binary")


# -- run reports ---------------------------------------------------------------------

class TestRunReport(Phase4Base):
    def test_collects_metrics_tables_images_and_params(self):
        job = self.finished_job()
        data = build_run_report(self.runner, job)
        self.assertEqual(data["params"], {"lr": 0.001})              # FLEET_* hidden
        self.assertEqual(data["metrics"]["val_loss"], 0.25)
        self.assertEqual(data["metrics"]["best.epoch"], 7)
        self.assertEqual(data["metrics"]["loss_hist[-1]"], 0.3)
        table = data["tables"][0]
        self.assertEqual((table["file"], table["rows"]), ("history.csv", 3))
        self.assertEqual(table["numeric"]["loss"], {"min": 0.4, "max": 0.9, "last": 0.4})
        self.assertEqual({i["file"] for i in data["images"]}, {"plots/loss.png", "plots/evil.svg"})
        self.assertEqual(data["progress"]["current"], 10)
        self.assertIn("Epoch 10/10", data["log_tail"])
        self.assertIn("val_loss: 0.25", summary_text(data))

    def test_html_is_self_contained_and_escaped(self):
        job = self.finished_job()
        page = render_run_report(build_run_report(self.runner, job), "html")
        self.assertIn('src="data:image/png;base64,', page)
        self.assertIn("data:image/svg+xml;base64,", page)          # SVG only ever inside <img>
        self.assertNotIn("<script", page)
        self.assertIn("Content-Security-Policy", page)
        self.assertNotIn('src="plots/', page)

    def test_markdown_links_relative_to_output_file(self):
        job = self.finished_job()
        md = render_run_report(build_run_report(self.runner, job), "md", link_base=self.tmp)
        self.assertIn("](out/exp/plots/loss.png)", md)
        self.assertIn("| val_loss | 0.25 |", md)
        self.assertIn("## history.csv", md)

    def test_job_without_outputs(self):
        job = self.add_job(self.alice, status=JobStatus.ERROR, slug="broken")
        job.error_message = "CUDA out of memory"
        self.runner.save_job(job)
        data = build_run_report(self.runner, job)
        self.assertIsNone(data["output_dir"])
        md = render_run_report(data, "md")
        self.assertIn("No outputs downloaded yet", md)
        self.assertIn("CUDA out of memory", md)

    def test_compare(self):
        a = self.finished_job("exp-a", params={"lr": 0.001, "seed": 1})
        b = self.finished_job("exp-b", params={"lr": 0.003, "seed": 1},
                              metrics={"val_loss": 0.31, "acc": 0.88})
        data = build_compare_report(self.runner, [a, b])
        params = {r["key"]: r for r in data["params"]}
        self.assertTrue(params["lr"]["differs"])
        self.assertFalse(params["seed"]["differs"])
        metrics = {r["key"]: r for r in data["metrics"]}
        self.assertEqual(metrics["val_loss"]["values"], [0.25, 0.31])
        self.assertEqual((metrics["val_loss"]["min"], metrics["val_loss"]["max"]), (0.25, 0.31))
        self.assertIn("history.csv:loss", [r["key"] for r in data["table_metrics"]])
        self.assertIn("| **lr** | 0.001 | 0.003 |", render_run_report(data, "md"))
        self.assertIn("<h1>Run comparison</h1>", render_run_report(data, "html"))


class TestReportCli(Phase4Base):
    def test_report_run_json_and_file(self):
        job = self.finished_job()
        code, data = self.cli_json("report", "run", job.id)
        self.assertEqual(code, 0)
        self.assertEqual(data["report"]["metrics"]["acc"], 0.91)
        target = self.tmp / "reports" / "r.html"
        code, data = self.cli_json("report", "run", "exp", "-f", "html", "-o", str(target))
        self.assertEqual(code, 0)
        self.assertEqual(data["output_file"], str(target.resolve()))
        self.assertIn("data:image/png;base64,", target.read_text())

    def test_report_run_errors_and_send(self):
        code, data = self.cli_json("report", "run", "nope")
        self.assertEqual(code, 1)
        self.assertIn("not found", data["error"])
        job = self.finished_job()
        self.runner.notifier = None
        code, data = self.cli_json("report", "run", job.id, "--send")
        self.assertEqual(code, 1)
        self.assertIn("notification", data["error"])
        notifier = self.runner.notifier = MagicMock()
        notifier.send.return_value = [{"channel": "telegram", "ok": True}]
        code, data = self.cli_json("report", "run", job.id, "--send")
        self.assertEqual(code, 0)
        event = notifier.send.call_args.args[0]
        self.assertEqual(event.event_type, "RUN_REPORT")
        self.assertTrue(notifier.send.call_args.kwargs["force"])
        self.assertIn("val_loss", event.message)

    def test_report_compare(self):
        self.finished_job("exp-a")
        self.finished_job("exp-b")
        code, data = self.cli_json("report", "compare", "exp-a", "exp-b")
        self.assertEqual(code, 0)
        self.assertEqual(len(data["report"]["runs"]), 2)
        code, data = self.cli_json("report", "compare", "exp-a", "exp-a")
        self.assertEqual(code, 1)


# -- watchdog ------------------------------------------------------------------------

def _proc(code, out="", err=""):
    return MagicMock(returncode=code, stdout=out, stderr=err)


class TestWatchdog(Phase4Base):
    def setUp(self):
        super().setUp()
        self.wd = OpsWatchdog(self.runner)

    def test_classify(self):
        self.assertEqual(classify_probe(0, ""), "valid")
        self.assertEqual(classify_probe(1, "401 Client Error: Unauthorized for url"), "invalid")
        self.assertEqual(classify_probe(1, "invalid_grant: refresh token expired"), "invalid")
        self.assertEqual(classify_probe(1, "Max retries exceeded (Connection refused)"), "unknown")
        self.assertEqual(classify_probe(1, "429 Too Many Requests"), "unknown")
        self.assertEqual(classify_probe(1, "something odd"), "unknown")

    def test_invalid_sign_in_marks_account_and_alerts_once(self):
        self.enqueue(account="bob")
        with patch.object(self.mgr, "run_kaggle", return_value=_proc(1, err="401 Unauthorized")):
            results = {r["username"]: r for r in self.wd.check_accounts(force=True)}
            self.assertEqual(results["bob"]["status"], "invalid")
            self.assertTrue(results["bob"]["alerted"])
            self.assertEqual(self.mgr.get_account("bob").status, "invalid")
            alerts = self.events("TOKEN_INVALID")
            self.assertEqual({e.username for e in alerts}, {"alice", "bob"})
            bob_alert = [e for e in alerts if e.username == "bob"][0]
            self.assertIn("1 queued run", bob_alert.message)
            self.assertNotIn("k2", bob_alert.message)
            self.wd.check_accounts(force=True)                   # still invalid: no second alert
            self.assertEqual(len(self.events("TOKEN_INVALID")), 2)
        with patch.object(self.mgr, "run_kaggle", return_value=_proc(0, out="ok")):
            self.wd.check_accounts(force=True)
        self.assertEqual(self.mgr.get_account("bob").status, "valid")

    def test_network_errors_never_change_status(self):
        with patch.object(self.mgr, "run_kaggle",
                          return_value=_proc(1, err="ConnectionError: Max retries exceeded")):
            results = self.wd.check_accounts(force=True)
        self.assertEqual({r["result"] for r in results}, {"unknown"})
        self.assertEqual(self.mgr.get_account("alice").status, "valid")
        self.assertEqual(self.events("TOKEN_INVALID"), [])
        with patch.object(self.mgr, "run_kaggle", side_effect=OSError("boom")):
            self.assertEqual(self.wd.probe(self.alice)[0], "unknown")

    def test_interval_and_settings(self):
        with patch.object(self.mgr, "run_kaggle", return_value=_proc(0)) as rk:
            self.assertEqual(len(self.wd.check_accounts()), 2)
            self.assertEqual(self.wd.check_accounts(), [])       # not due again for 6 h
            self.assertEqual(rk.call_count, 2)
            later = self.wd._load()["accounts"][self.alice.id]["last_checked_at"]
            from datetime import datetime
            future = datetime.fromisoformat(later) + timedelta(hours=7)
            self.assertEqual(len(self.wd.check_accounts(now=future)), 2)
            self.wd.configure(auth_check_hours=0)
            self.assertEqual(self.wd.check_accounts(now=future + timedelta(days=1)), [])
        with self.assertRaises(ValueError):
            self.wd.configure(auth_check_hours=0.01)
        with self.assertRaises(ValueError):
            self.wd.configure(digest_hours_before_reset=500)
        mode = stat.S_IMODE(os.stat(self.wd.path).st_mode)
        self.assertEqual(mode, 0o600)
        self.assertNotIn("k1", self.wd.path.read_text())

    def test_digest_once_per_quota_week(self):
        from datetime import datetime, timezone
        _, reset = config.quota_window(datetime.now(timezone.utc))
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=3, runtime=3 * 3600)
        used = self.runner.gpu_usage_by_account()[self.alice.id]["gpu_hours"]
        early, due = reset - timedelta(hours=30), reset - timedelta(hours=2)
        self.assertFalse(self.wd.digest_due(early))
        self.assertTrue(self.wd.digest_due(due))
        result = self.wd.send_digest(due)
        self.assertTrue(result["sent"])
        msg = self.events("QUOTA_DIGEST")[0].message
        self.assertIn(f"@alice: {30 - used:.1f} h left", msg)
        self.assertIn("@bob: 30.0 h left", msg)
        self.assertFalse(self.wd.digest_due(due + timedelta(minutes=30)))
        self.assertEqual(self.wd.send_digest(due + timedelta(minutes=30))["sent"], False)
        self.assertTrue(self.wd.status(due)["digest"]["sent_this_week"])
        self.assertTrue(self.wd.digest_due(due + timedelta(days=7)))     # next week again

    def test_digest_without_notifier(self):
        self.runner.notifier = None
        result = self.wd.send_digest(force=True)
        self.assertFalse(result["sent"])
        self.assertIn("notification", result["reason"])

    def test_worker_runs_watchdog_and_flag_turns_it_off(self):
        w = FleetWorker(self.runner, reload_notifier=False)
        w.start()
        try:
            summary = w.tick()
        finally:
            w.release()
        self.assertEqual(len(summary["watchdog"]["auth_checks"]), 2)
        self.assertIn(["kernels", "list", "--mine", "--page-size", "1"], self.kaggle.calls)
        w2 = FleetWorker(self.runner, reload_notifier=False, watchdog=False)
        self.assertIsNone(w2.watchdog)

    def test_watchdog_cli(self):
        code, data = self.cli_json("watchdog", "config", "--auth-every", "12", "--digest-before", "0")
        self.assertEqual(code, 0)
        code, data = self.cli_json("watchdog")
        self.assertEqual(data["settings"], {"auth_check_hours": 12.0, "digest_hours_before_reset": 0.0})
        self.assertIsNone(data["digest"]["next_digest_at"])
        code, data = self.cli_json("watchdog", "check", "--account", "bob")
        self.assertEqual([r["username"] for r in data["results"]], ["bob"])
        code, data = self.cli_json("watchdog", "digest")
        self.assertEqual(code, 0)
        self.assertFalse(data["sent"])
        self.assertIn("Unused this week", data["message"])
        code, data = self.cli_json("watchdog", "config")
        self.assertEqual(code, 1)


class TestRunReportNotification(Phase4Base):
    def test_worker_sends_run_report_after_download_when_enabled(self):
        job = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="done")
        job.auto_download = True
        self.runner.save_job(job)
        self.kaggle.status["alice/done"] = "complete"
        self.runner.notifier.enabled_events = ["RUN_REPORT"]
        w = FleetWorker(self.runner, reload_notifier=False, watchdog=False)
        w.start()
        try:
            w.tick()
        finally:
            w.release()
        reports = self.events("RUN_REPORT")
        self.assertEqual(len(reports), 1)
        self.assertIn("alice/done", reports[0].message)


# -- queue priority ------------------------------------------------------------------

class TestQueuePriority(Phase4Base):
    def test_set_priority_pending_only(self):
        a = self.enqueue()
        b = self.enqueue()
        self.queue.set_priority(b.id, 5)
        self.assertEqual([i.id for i in self.queue.list()], [b.id, a.id])
        self.queue.cancel(a.id)
        with self.assertRaises(ValueError):
            self.queue.set_priority(a.id, 9)
        with self.assertRaises(LookupError):
            self.queue.set_priority("q_nope", 1)
        code, data = self.cli_json("queue", "priority", b.id, "-2")
        self.assertEqual((code, data["item"]["priority"]), (0, -2))

    def test_api_priority(self):
        item = self.enqueue()
        api = ApiDispatcher(self.mgr, self.runner.notebook_manager, self.runner, self.storage)
        code, data = api.dispatch("POST", f"/api/queue/{item.id}/priority", body_data={"priority": 3})
        self.assertEqual((code, data["item"]["priority"]), (200, 3))
        self.queue.cancel(item.id)
        code, _ = api.dispatch("POST", f"/api/queue/{item.id}/priority", body_data={"priority": 4})
        self.assertEqual(code, 400)
        self.assertEqual(self.queue.get(item.id).state, QueueState.CANCELLED)


# -- web API ---------------------------------------------------------------------------

class TestPanelApi(Phase4Base):
    def setUp(self):
        super().setUp()
        self.api = ApiDispatcher(self.mgr, self.runner.notebook_manager, self.runner, self.storage)

    def test_files_listing_preview_and_traversal(self):
        job = self.finished_job()
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/files")
        self.assertEqual(code, 200)
        self.assertIn("plots/loss.png", [f["path"] for f in data["files"]])
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/files", "path=history.csv")
        self.assertEqual((code, data["kind"]), (200, "table"))
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/files", "path=plots/evil.svg")
        self.assertTrue(data["data_uri"].startswith("data:image/svg+xml;base64,"))
        for bad in ("../../hub/accounts.json", "/etc/passwd", "%2e%2e/x"):
            code, _ = self.api.dispatch("GET", f"/api/runs/{job.id}/files", f"path={bad}")
            self.assertIn(code, (403, 404), bad)
        code, _ = self.api.dispatch("GET", f"/api/runs/{job.id}/files", "path=missing.txt")
        self.assertEqual(code, 404)

    def test_outputs_outside_outputs_dir_are_not_served(self):
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "a.txt").write_text("x")
        job = self.add_job(self.alice, status=JobStatus.DOWNLOADED, slug="far", output_dir=str(elsewhere))
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/files")
        self.assertEqual(code, 403)
        code, _ = self.api.dispatch("GET", f"/api/runs/{job.id}/report", "format=html")
        self.assertEqual(code, 403)

    def test_report_endpoints(self):
        job = self.finished_job()
        code, raw = self.api.dispatch("GET", f"/api/runs/{job.id}/report", "format=html")
        self.assertEqual(code, 200)
        self.assertIsInstance(raw, RawResponse)
        self.assertIn("sandbox", raw.headers["Content-Security-Policy"])
        self.assertIn(b"data:image/png;base64,", raw.body)
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/report", "format=md")
        self.assertIn("# Run report", data["rendered"])
        code, _ = self.api.dispatch("GET", f"/api/runs/{job.id}/report", "format=pdf")
        self.assertEqual(code, 400)
        self.finished_job("exp-2")
        code, data = self.api.dispatch("GET", "/api/reports/compare", f"jobs={job.id},exp-2")
        self.assertEqual((code, len(data["report"]["runs"])), (200, 2))
        code, _ = self.api.dispatch("GET", "/api/reports/compare", f"jobs={job.id}")
        self.assertEqual(code, 400)
        code, data = self.api.dispatch("GET", "/api/reports/usage")
        self.assertEqual(code, 200)
        self.assertNotIn("credentials", json.dumps(data))

    def test_runs_list_progress_and_logs_text(self):
        job = self.add_job(self.alice, status=JobStatus.RUNNING, slug="live")
        job.last_log_snippet = "Epoch 4/8 loss=0.7"
        self.runner.save_job(job)
        code, data = self.api.dispatch("GET", "/api/runs")
        live = [j for j in data["jobs"] if j["id"] == job.id][0]
        self.assertEqual(live["progress"]["current"], 4)
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/logs")
        self.assertEqual(data["text"], "x")                         # FakeKaggle log entry data

    def test_watchdog_endpoints(self):
        code, data = self.api.dispatch("GET", "/api/watchdog")
        self.assertEqual(code, 200)
        self.assertEqual(len(data["accounts"]), 2)
        self.assertNotIn("credentials", json.dumps(data))
        code, data = self.api.dispatch("POST", "/api/watchdog/check", body_data={})
        self.assertEqual({r["result"] for r in data["results"]}, {"valid"})
        code, data = self.api.dispatch("POST", "/api/watchdog/config",
                                       body_data={"auth_check_hours": 2})
        self.assertEqual(data["settings"]["auth_check_hours"], 2.0)
        code, _ = self.api.dispatch("POST", "/api/watchdog/config", body_data={"auth_check_hours": -1})
        self.assertEqual(code, 400)


class TestHttpLayer(Phase4Base):
    def setUp(self):
        super().setUp()
        self.server = KaggleFleetServer(host="127.0.0.1", port=0, account_manager=self.mgr,
                                        notebook_manager=self.runner.notebook_manager,
                                        runner=self.runner, storage=self.storage)
        self.server.httpd.RequestHandlerClass.log_stream_interval = 0.01
        self.server.start_background()
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def get(self, path, headers=None):
        req = urllib.request.Request(self.base + path, headers=headers or {})
        return urllib.request.urlopen(req, timeout=10)

    @staticmethod
    def events(body: str) -> list[tuple[str, dict]]:
        out = []
        for block in body.split("\n\n"):
            lines = dict(ln.split(": ", 1) for ln in block.splitlines() if ": " in ln)
            if "event" in lines:
                out.append((lines["event"], json.loads(lines["data"])))
        return out

    def test_log_stream_sends_deltas_until_finished(self):
        job = self.add_job(self.alice, status=JobStatus.RUNNING, slug="stream")
        final = json.dumps([{"time": 1, "data": "Epoch 1/2\n"}, {"time": 2, "data": "Epoch 2/2 loss=0.1\n"}])
        # The status flips to complete during the 2nd fetch; the 3rd pass sees it and ends.
        logs = iter([json.dumps([{"time": 1, "data": "Epoch 1/2\n"}]), final, final])

        def fake_logs(job_id, follow=False):
            text = next(logs)
            if "Epoch 2/2" in text:
                self.kaggle.status["alice/stream"] = "complete"
            return text

        with patch.object(self.runner, "get_logs", side_effect=fake_logs):
            resp = self.get(f"/api/runs/{job.id}/logs/stream")
            self.assertEqual(resp.headers["Content-Type"], "text/event-stream; charset=utf-8")
            body = resp.read().decode()
        evs = self.events(body)
        logs_ev = [d for e, d in evs if e == "log"]
        self.assertEqual(logs_ev, [{"append": "Epoch 1/2\n"}, {"append": "Epoch 2/2 loss=0.1\n"}])
        self.assertEqual([d for e, d in evs if e == "progress"][-1]["metrics"], {"loss": 0.1})
        self.assertEqual(evs[-1], ("end", {"reason": "finished", "status": "COMPLETE"}))

    def test_log_stream_guards(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/api/runs/nope/logs/stream")
        self.assertEqual(ctx.exception.code, 404)
        job = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="x")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get(f"/api/runs/{job.id}/logs/stream", {"Origin": "https://evil.example"})
        self.assertEqual(ctx.exception.code, 403)
        handler = self.server.httpd.RequestHandlerClass
        for _ in range(4):
            handler.log_streams.acquire()
        try:
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self.get(f"/api/runs/{job.id}/logs/stream")
            self.assertEqual(ctx.exception.code, 429)
        finally:
            for _ in range(4):
                handler.log_streams.release()

    def test_html_report_headers(self):
        job = self.finished_job()
        resp = self.get(f"/api/runs/{job.id}/report?format=html")
        self.assertTrue(resp.headers["Content-Type"].startswith("text/html"))
        self.assertIn("sandbox", resp.headers["Content-Security-Policy"])
        self.assertEqual(resp.headers["X-Content-Type-Options"], "nosniff")
        self.assertIn(b"Run report", resp.read())
