"""
Thread- and process-safe JSON storage engine for KaggleFleet.

Strict security permissions: directories 0700, credential files 0600.
The CLI, the web server and its watcher threads may all write at once, so
read-modify-write sequences run inside `transaction()`, which holds both a
thread lock and an advisory file lock (fcntl) on `<base_dir>/.lock`.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from collections.abc import Iterator

try:  # POSIX only; on other platforms the file lock is a no-op
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

from . import config


class StorageEngine:
    """Thread-safe persistent JSON store for accounts and jobs history."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = Path(base_dir or config.KAGGLE_FLEET_DIR).resolve()
        self.accounts_file = self.base_dir / "accounts.json"
        self.jobs_file = self.base_dir / "jobs.json"
        self.queue_file = self.base_dir / "queue.json"
        self.pipelines_file = self.base_dir / "pipelines.json"
        self._lock = threading.RLock()
        self._depth = 0
        self._lock_fh: Any = None
        self._ensure_init()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Exclusive, re-entrant lock across threads AND processes sharing base_dir."""
        with self._lock:
            if self._depth == 0 and fcntl is not None:
                self._lock_fh = open(self.base_dir / ".lock", "a+")
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_EX)
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0 and self._lock_fh is not None:
                    try:
                        fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
                    finally:
                        self._lock_fh.close()
                        self._lock_fh = None

    def _ensure_init(self) -> None:
        """Create base directory with strict 0700 permissions."""
        with self._lock:
            self.base_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            # Ensure permissions are 0700 even if directory previously existed
            try:
                os.chmod(self.base_dir, 0o700)
            except OSError:
                pass

    def _atomic_write(self, file_path: Path, data: dict[str, Any], mode: int = 0o600) -> None:
        """Atomically write JSON data using a temporary file and atomic rename."""
        file_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp_name = f".{file_path.name}.{uuid.uuid4().hex[:8]}.tmp"
        tmp_path = file_path.parent / tmp_name

        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())

            try:
                os.chmod(tmp_path, mode)
            except OSError:
                pass

            os.replace(tmp_path, file_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def _safe_read(self, file_path: Path, default_factory: Any) -> dict[str, Any]:
        """
        Read a JSON state file, falling back to the default when it is missing
        or unreadable. The next save replaces an unreadable file, so a copy of
        a corrupt one is kept first (`<name>.corrupt-<hash>`, mode 0600)
        rather than losing every job, queue item or account in it.
        """
        if not file_path.exists():
            return default_factory()
        try:
            with open(file_path, encoding="utf-8") as f:
                content = f.read().strip()
        except (OSError, UnicodeDecodeError):
            return default_factory()
        if not content:
            return default_factory()
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            self._keep_corrupt(file_path, content)
            return default_factory()
        if not isinstance(data, dict):
            self._keep_corrupt(file_path, content)
            return default_factory()
        return data

    @staticmethod
    def _keep_corrupt(file_path: Path, content: str) -> None:
        import hashlib
        import sys

        digest = hashlib.sha1(content.encode("utf-8", "replace")).hexdigest()[:8]
        backup = file_path.with_name(f"{file_path.name}.corrupt-{digest}")
        if backup.exists():
            return
        try:
            fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"[kaggle_fleet] {file_path} is not valid JSON; kept a copy as {backup.name}",
                  file=sys.stderr)
        except OSError:
            pass

    def load_accounts(self) -> dict[str, Any]:
        """Load accounts document."""
        with self._lock:
            return self._safe_read(
                self.accounts_file,
                lambda: {"active_account_id": None, "accounts": []},
            )

    def save_accounts(self, data: dict[str, Any]) -> None:
        """Save accounts document atomically with 0600 permissions."""
        with self._lock:
            self._atomic_write(self.accounts_file, data, mode=0o600)

    def load_jobs(self) -> dict[str, Any]:
        """Load jobs document."""
        with self._lock:
            return self._safe_read(
                self.jobs_file,
                lambda: {"jobs": []},
            )

    def save_jobs(self, data: dict[str, Any]) -> None:
        """Save jobs document atomically with 0600 permissions."""
        with self._lock:
            self._atomic_write(self.jobs_file, data, mode=0o600)

    def load_queue(self) -> dict[str, Any]:
        """Load the run queue document (see `kaggle_fleet.scheduler`)."""
        with self._lock:
            return self._safe_read(self.queue_file, lambda: {"items": []})

    def save_queue(self, data: dict[str, Any]) -> None:
        """Save the run queue atomically with 0600 permissions."""
        with self._lock:
            self._atomic_write(self.queue_file, data, mode=0o600)

    def load_pipelines(self) -> dict[str, Any]:
        """Load pipeline run records (see `kaggle_fleet.pipelines`)."""
        with self._lock:
            return self._safe_read(self.pipelines_file, lambda: {"pipelines": []})

    def save_pipelines(self, data: dict[str, Any]) -> None:
        """Save pipeline run records atomically with 0600 permissions."""
        with self._lock:
            self._atomic_write(self.pipelines_file, data, mode=0o600)
