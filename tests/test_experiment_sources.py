from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path

import pytest

from kaggle_fleet.models import OwnerType, SourceMode
from kaggle_fleet.registry import NotebookRegistry
from kaggle_fleet.source_manager import (
    SourceConflict,
    SourceError,
    SourceManager,
    sha256_file,
    sha256_text,
)
from kaggle_fleet.storage import StorageEngine


def make_notebook(path: Path, title: str = "Source") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            "cells": [{"cell_type": "markdown", "source": [f"# {title}\n"]}],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def source_env(tmp_path):
    source = make_notebook(tmp_path / "workspace" / "run.ipynb")
    manager = SourceManager(snapshot_root=tmp_path / "snapshots")
    storage = StorageEngine(base_dir=tmp_path / "state")
    registry = NotebookRegistry(storage=storage)
    return tmp_path, source, manager, registry


def test_local_snapshot_hash_and_original_untouched(source_env):
    _, source, manager, _ = source_env
    original_hash = sha256_file(source)

    snapshot = manager.local_snapshot(source, run_id="run_001")

    assert snapshot.mode == SourceMode.LOCAL_WORKSPACE
    assert snapshot.source_hash == original_hash
    assert snapshot.content_verified is True
    assert sha256_file(source) == original_hash
    assert Path(snapshot.snapshot_path).is_file()
    assert sha256_file(snapshot.snapshot_path) == original_hash

    assert stat.S_IMODE(Path(snapshot.snapshot_path).stat().st_mode) == 0o600
    assert stat.S_IMODE(Path(snapshot.snapshot_path).parent.stat().st_mode) == 0o700


def test_snapshot_is_idempotent_for_same_run_and_content(source_env):
    _, source, manager, _ = source_env

    first = manager.local_snapshot(source, run_id="run_same")
    second = manager.local_snapshot(source, run_id="run_same")

    assert first.snapshot_path == second.snapshot_path
    assert first.source_hash == second.source_hash


def test_snapshot_conflicts_when_destination_has_different_content(source_env):
    _, source, manager, _ = source_env
    folder = manager.snapshot_root / "run_conflict"
    folder.mkdir(parents=True)
    destination = folder / source.name
    destination.write_text("different content", encoding="utf-8")

    with pytest.raises(SourceConflict):
        manager.local_snapshot(source, run_id="run_conflict")


def test_snapshot_rejects_run_id_path_traversal(source_env):
    _, source, manager, _ = source_env

    for run_id in ("../escape", "/tmp/escape", "nested/path", "..", ""):
        with pytest.raises(SourceError):
            manager.local_snapshot(source, run_id=run_id)


def test_snapshot_rejects_symlinked_source(source_env, tmp_path):
    _, source, manager, _ = source_env
    link = tmp_path / "linked.ipynb"

    try:
        link.symlink_to(source)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")

    with pytest.raises(SourceError):
        manager.local_snapshot(link)


def test_snapshot_rejects_symlinked_snapshot_root(source_env, tmp_path):
    _, source, _, _ = source_env
    real_root = tmp_path / "real_snapshots"
    real_root.mkdir()
    linked_root = tmp_path / "linked_snapshots"

    try:
        linked_root.symlink_to(real_root, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")

    manager = SourceManager(snapshot_root=linked_root)
    with pytest.raises(SourceError):
        manager.local_snapshot(source, run_id="safe")


def test_snapshot_rejects_symlinked_run_directory(source_env, tmp_path):
    _, source, manager, _ = source_env
    manager.snapshot_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    try:
        (manager.snapshot_root / "linked").symlink_to(
            outside, target_is_directory=True
        )
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")

    with pytest.raises(SourceError):
        manager.local_snapshot(source, run_id="linked")


def test_snapshot_rejects_symlinked_destination(source_env):
    _, source, manager, _ = source_env
    folder = manager.snapshot_root / "linked_file"
    folder.mkdir(parents=True)
    outside = folder / "outside.ipynb"
    outside.write_text("do not overwrite", encoding="utf-8")
    destination = folder / source.name

    try:
        destination.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")

    with pytest.raises(SourceError):
        manager.local_snapshot(source, run_id="linked_file")

    assert outside.read_text(encoding="utf-8") == "do not overwrite"


def test_local_snapshot_copy_false_does_not_create_snapshot(source_env):
    _, source, manager, _ = source_env

    snapshot = manager.local_snapshot(source, copy=False)

    assert snapshot.snapshot_path is None
    assert snapshot.source_hash == sha256_file(source)
    assert not manager.snapshot_root.exists()


def test_remote_snapshot_is_descriptor_only(source_env):
    _, _, manager, _ = source_env

    snapshot = manager.remote_snapshot(
        "https://www.kaggle.com/code/alice/demo/versions/4"
    )

    assert snapshot.mode == SourceMode.KAGGLE_REMOTE
    assert snapshot.kaggle_username == "alice"
    assert snapshot.kernel_slug == "demo"
    assert snapshot.version == "4"
    assert snapshot.content_verified is False
    assert snapshot.snapshot_path is None
    assert "not been fetched" in snapshot.note

    expected = {
        "mode": SourceMode.KAGGLE_REMOTE,
        "kaggle_username": "alice",
        "kernel_slug": "demo",
        "version": "4",
    }
    canonical = json.dumps(
        expected, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert snapshot.source_hash == hashlib.sha256(canonical.encode()).hexdigest()
    assert sha256_text(canonical) == snapshot.source_hash


def test_remote_version_override_is_explicit(source_env):
    _, _, manager, _ = source_env

    snapshot = manager.remote_snapshot(
        "https://www.kaggle.com/code/alice/demo/versions/4",
        version="7",
    )

    assert snapshot.version == "7"


def test_both_sources_require_explicit_choice_and_report_conflict(source_env):
    _, source, manager, registry = source_env

    entry = registry.register(
        owner_type=OwnerType.PERSONAL,
        source_mode=SourceMode.LOCAL_WORKSPACE,
        local_path=source,
        notebook_url="https://www.kaggle.com/code/alice/demo",
    )

    with pytest.raises(SourceConflict):
        manager.choose_source(entry)

    assert manager.choose_source(entry, SourceMode.LOCAL_WORKSPACE) == SourceMode.LOCAL_WORKSPACE
    assert manager.choose_source(entry, SourceMode.KAGGLE_REMOTE) == SourceMode.KAGGLE_REMOTE

    report = manager.detect_conflict(entry)
    assert report["conflict"] is True
    assert report["requires_explicit_source"] is True


def test_local_change_since_recorded_hash_is_detected(source_env):
    _, source, manager, registry = source_env

    entry = registry.register(local_path=source)
    entry.last_local_hash = "0" * 64
    registry._save_entry(entry)

    report = manager.detect_conflict(registry.get(entry.notebook_id))

    assert report["conflict"] is True
    assert any("changed" in reason for reason in report["reasons"])


def test_remote_url_version_mismatch_is_detected(source_env):
    _, _, manager, registry = source_env

    entry = registry.register(
        owner_type=OwnerType.PERSONAL,
        source_mode=SourceMode.KAGGLE_REMOTE,
        notebook_url="https://www.kaggle.com/code/alice/demo/versions/4",
    )
    registry.update(entry.notebook_id, remote_version="5")

    report = manager.detect_conflict(registry.get(entry.notebook_id))
    assert report["conflict"] is True
    assert any("version differs" in reason for reason in report["reasons"])


def test_snapshot_for_entry_uses_selected_source(source_env):
    _, source, manager, registry = source_env

    entry = registry.register(local_path=source)
    snapshot = manager.snapshot_for_entry(entry, run_id="entry_run")

    assert snapshot.mode == SourceMode.LOCAL_WORKSPACE
    assert snapshot.source_hash == sha256_file(source)
    assert Path(snapshot.snapshot_path).is_file()


def test_sha256_file_rejects_symlink(source_env, tmp_path):
    _, source, _, _ = source_env
    link = tmp_path / "hash_link.ipynb"

    try:
        link.symlink_to(source)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")

    with pytest.raises(SourceError):
        sha256_file(link)
