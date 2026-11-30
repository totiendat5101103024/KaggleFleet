"""
Kaggle dataset upload for KaggleFleet: `kfleet dataset sync`, `run push
--local-data`, and the queue's cross-account output bridge.

The user's folder is never modified. `kaggle datasets create/version` needs a
`dataset-metadata.json` next to the files, so each sync builds a throwaway
staging folder under `<state dir>/staging/datasets/` holding that file plus
symlinks to the folder's top-level entries (hidden ones are skipped).
Sub-folders are uploaded as zip archives by default (`dir_mode`).

Datasets are created private. They belong to the account that uploads them,
so a dataset's owner must be that account's username.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .models import Account

DIR_MODES = ("zip", "tar", "skip")
READY_TIMEOUT = 900            # seconds to wait for Kaggle to process a new version
READY_POLL = 10
_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{1,48}[a-z0-9]$")
_OWNER = re.compile(r"^[A-Za-z0-9_-]+$")


def parse_dataset_ref(ref: str) -> tuple[str, str]:
    """'owner/slug' -> (owner, slug). Raises ValueError."""
    owner, sep, slug = (ref or "").strip().partition("/")
    if not sep or not _OWNER.match(owner) or not _SLUG.match(slug):
        raise ValueError(f"Dataset '{ref}' must look like OWNER/SLUG, with a slug of 3-50 lowercase "
                         "letters, digits and hyphens.")
    return owner, slug


def default_title(slug: str) -> str:
    """Kaggle wants a 6-50 character title."""
    title = " ".join(p.capitalize() for p in slug.split("-") if p)
    if len(title) < 6:
        title = f"{title} Dataset"
    return title[:50]


def slug_for_dir(path: str | Path) -> str:
    """A dataset slug derived from a folder name."""
    name = re.sub(r"[^a-z0-9]+", "-", Path(path).resolve().name.lower()).strip("-") or "data"
    slug = f"kfleet-{name}"[:50].strip("-")
    return slug


class DatasetManager:
    """Creates and versions private Kaggle datasets as a given account."""

    def __init__(self, runner: Any, sleep: Callable[[float], None] | None = None) -> None:
        self.runner = runner
        self.account_manager = runner.account_manager
        self.staging_root = Path(runner.notebook_manager.staging_dir) / "datasets"
        self._sleep = sleep or time.sleep

    def _kaggle(self, account: Account, args: list[str], timeout: int = 60) -> tuple[int, str]:
        proc = self.account_manager.run_kaggle(account, args, timeout=timeout)
        return proc.returncode, ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()

    def status(self, ref: str, account: Account) -> str | None:
        """Kaggle's processing status ('ready', 'pending', 'error', ...) or None if it doesn't exist."""
        parse_dataset_ref(ref)
        code, out = self._kaggle(account, ["datasets", "status", ref], timeout=60)
        lower = out.lower()
        if code != 0 or "404" in lower or "not found" in lower or "forbidden" in lower:
            return None
        last = out.strip().splitlines()[-1].strip().lower() if out.strip() else ""
        return last or None

    def wait_ready(self, ref: str, account: Account, timeout: int = READY_TIMEOUT) -> str | None:
        deadline = time.monotonic() + timeout
        state = self.status(ref, account)
        while state != "ready" and time.monotonic() < deadline:
            if state and "error" in state:
                break
            self._sleep(READY_POLL)
            state = self.status(ref, account)
        return state

    def _stage(self, src: Path, ref: str, title: str, license_name: str) -> Path:
        self.staging_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        stage = self.staging_root / f"{ref.replace('/', '__')}_{uuid.uuid4().hex[:8]}"
        stage.mkdir(mode=0o700)
        entries = 0
        for entry in sorted(src.iterdir()):
            if entry.name.startswith(".") or entry.name == "dataset-metadata.json":
                continue
            os.symlink(entry.resolve(), stage / entry.name)
            entries += 1
        if not entries:
            shutil.rmtree(stage, ignore_errors=True)
            raise ValueError(f"{src} has no files to upload (hidden files are skipped).")
        meta = {"title": title, "id": ref, "licenses": [{"name": license_name}]}
        (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return stage

    def sync(
        self,
        local_dir: str | Path,
        ref: str,
        account: Account,
        title: str | None = None,
        message: str | None = None,
        dir_mode: str = "zip",
        license_name: str = "unknown",
        wait: bool = True,
        timeout: int = READY_TIMEOUT,
    ) -> dict[str, Any]:
        """
        Upload `local_dir` as dataset `ref` (create it, or add a new version).
        With `wait`, block until Kaggle has processed it so a kernel can
        attach it. Raises ValueError / RuntimeError.
        """
        owner, slug = parse_dataset_ref(ref)
        if owner.lower() != account.username.lower():
            raise ValueError(f"Dataset '{ref}' would belong to '{owner}', but the upload runs as "
                             f"'{account.username}'. Use {account.username}/{slug} or that account.")
        if dir_mode not in DIR_MODES:
            raise ValueError(f"dir_mode must be one of {', '.join(DIR_MODES)}.")
        src = Path(local_dir).expanduser().resolve()
        if not src.is_dir():
            raise ValueError(f"{src} is not a folder.")

        exists = self.status(ref, account) is not None
        stage = self._stage(src, ref, title or default_title(slug), license_name)
        try:
            if exists:
                args = ["datasets", "version", "-p", str(stage), "-m",
                        (message or "Updated by KaggleFleet")[:250], "-r", dir_mode, "-q"]
            else:
                args = ["datasets", "create", "-p", str(stage), "-r", dir_mode, "-q"]
            code, out = self._kaggle(account, args, timeout=3600)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        # The CLI can exit 0 and print "Dataset creation error: ..." instead.
        if code != 0 or "error:" in out.lower():
            action = "add a version to" if exists else "create"
            raise RuntimeError(f"Kaggle could not {action} dataset {ref}: {out[-500:]}")

        state = self.wait_ready(ref, account, timeout) if wait else None
        if wait and state != "ready":
            raise RuntimeError(f"Dataset {ref} was uploaded but is not ready yet "
                               f"(status: {state or 'unknown'}).")
        return {
            "ref": ref,
            "created": not exists,
            "status": state or "uploaded",
            "url": f"https://www.kaggle.com/datasets/{ref}",
            "source": str(src),
            "username": account.username,
        }
