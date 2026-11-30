"""`kfleet serve` must exit promptly on SIGTERM / SIGINT (it used to deadlock)."""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


@unittest.skipIf(os.name != "posix", "POSIX signals")
class TestServeShutdown(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="kf_serve_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _serve(self, *extra):
        env = dict(os.environ, KAGGLE_FLEET_DIR=str(self.tmp / "hub"),
                   KAGGLE_FLEET_KAGGLE_BIN="/bin/false", PYTHONUNBUFFERED="1")
        src = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        proc = subprocess.Popen(
            [sys.executable, "-m", "kaggle_fleet", "serve", "--port", str(port),
             "--notebooks-dir", str(self.tmp), "--outputs-dir", str(self.tmp / "out"), *extra],
            env=env, cwd=self.tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                seen, _ = proc.communicate()
                self.fail(f"server exited before it started:\n{seen}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    return proc
            except OSError:
                time.sleep(0.05)
        proc.terminate()
        seen, _ = proc.communicate(timeout=3)
        self.fail(f"server did not start:\n{seen}")

    def _assert_exits(self, sig, *extra):
        proc = self._serve(*extra)
        time.sleep(0.3)
        proc.send_signal(sig)
        try:
            code = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            self.fail(f"kfleet serve did not exit after {sig!r}")
        self.assertEqual(code, 0)
        self.assertIn("stopped", proc.stdout.read())

    def test_sigterm_with_worker(self):
        self._assert_exits(signal.SIGTERM)
        # The worker lock was released, so a new worker could start.
        self.assertIn('"state": "stopped"', (self.tmp / "hub" / "worker.json").read_text())

    def test_sigint_without_worker(self):
        self._assert_exits(signal.SIGINT, "--no-worker")
