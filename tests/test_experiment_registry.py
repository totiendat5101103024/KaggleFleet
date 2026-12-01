from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from kaggle_fleet.models import OwnerType, SourceMode
from kaggle_fleet.registry import (
    NotebookRegistry,
    RegistryError,
    parse_kaggle_notebook_url,
)
from kaggle_fleet.storage import StorageEngine


def write_notebook(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            "cells": [],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def registry_env(tmp_path):
    storage = StorageEngine(base_dir=tmp_path / "state")
    registry = NotebookRegistry(storage=storage)
    notebook = write_notebook(tmp_path / "notebooks" / "run.ipynb")
    return registry, notebook


def test_parse_kaggle_url_shapes():
    parsed = parse_kaggle_notebook_url(
        "https://www.kaggle.com/code/alice/demo"
    )
    assert (parsed["kaggle_username"], parsed["kernel_slug"]) == ("alice", "demo")

    versioned = parse_kaggle_notebook_url(
        "https://www.kaggle.com/code/alice/demo/versions/3"
    )
    assert versioned["version"] == "3"

    query_version = parse_kaggle_notebook_url(
        "https://www.kaggle.com/code/alice/demo?scriptVersionId=42"
    )
    assert query_version["version"] == "42"

    legacy = parse_kaggle_notebook_url("https://www.kaggle.com/alice/demo")
    assert legacy["kernel_slug"] == "demo"

    with pytest.raises(RegistryError):
        parse_kaggle_notebook_url("https://example.com/code/alice/demo")


def test_register_personal_local_and_member_remote(registry_env):
    registry, notebook = registry_env

    local = registry.register(
        owner_type=OwnerType.PERSONAL,
        source_mode=SourceMode.LOCAL_WORKSPACE,
        local_path=notebook,
        experiment_code="E1",
        seed=43,
    )
    assert local.local_path == str(notebook.resolve())
    assert local.kernel_slug == ""

    member = registry.register(
        owner_type=OwnerType.MEMBER,
        source_mode=SourceMode.KAGGLE_REMOTE,
        notebook_url="https://www.kaggle.com/code/bob/member-run/versions/2",
        account_id="acc_bob",
    )
    assert member.kaggle_username == "bob"
    assert member.remote_version == "2"

    assert len(registry.list()) == 2
    assert len(registry.list(owner_type=OwnerType.MEMBER)) == 1
    assert len(registry.list(source_mode=SourceMode.LOCAL_WORKSPACE)) == 1
    assert registry.find_by_url(member.notebook_url).notebook_id == member.notebook_id

    assert registry.remove(member.notebook_id)
    assert not registry.remove(member.notebook_id)


def test_member_must_be_remote_and_have_url(registry_env):
    registry, notebook = registry_env

    with pytest.raises(RegistryError):
        registry.register(
            owner_type=OwnerType.MEMBER,
            source_mode=SourceMode.LOCAL_WORKSPACE,
            local_path=notebook,
        )

    with pytest.raises(RegistryError):
        registry.register(owner_type=OwnerType.MEMBER)

    with pytest.raises(RegistryError):
        registry.register(
            owner_type=OwnerType.MEMBER,
            source_mode=SourceMode.KAGGLE_REMOTE,
        )


def test_remote_mode_requires_kaggle_url(registry_env):
    registry, _ = registry_env

    with pytest.raises(RegistryError):
        registry.register(source_mode=SourceMode.KAGGLE_REMOTE)


def test_local_registration_requires_existing_ipynb(registry_env, tmp_path):
    registry, _ = registry_env

    with pytest.raises(RegistryError):
        registry.register(local_path=tmp_path / "missing.ipynb")

    text_file = tmp_path / "notebook.txt"
    text_file.write_text("not a notebook", encoding="utf-8")
    with pytest.raises(RegistryError):
        registry.register(local_path=text_file)


def test_duplicate_notebook_id_is_refused(registry_env):
    registry, notebook = registry_env
    entry = registry.register(local_path=notebook, notebook_id="nb_fixed")

    with pytest.raises(RegistryError):
        registry.register(local_path=notebook, notebook_id="nb_fixed")

    assert registry.get("nb_fixed").notebook_id == entry.notebook_id
    assert len(registry.list()) == 1


def test_duplicate_id_is_atomic_across_threads(registry_env):
    registry, notebook = registry_env
    barrier = threading.Barrier(2)

    def register_same_id():
        barrier.wait()
        try:
            registry.register(local_path=notebook, notebook_id="nb_concurrent")
            return "created"
        except RegistryError:
            return "duplicate"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: register_same_id(), range(2)))

    assert sorted(results) == ["created", "duplicate"]
    assert len(registry.list()) == 1


def test_update_cannot_change_notebook_identity(registry_env):
    registry, notebook = registry_env
    entry = registry.register(local_path=notebook, notebook_id="nb_stable")

    updated = registry.update(
        entry.notebook_id,
        notebook_id="nb_hijacked",
        notes="updated notes",
        experiment_code="E2",
    )

    assert updated.notebook_id == "nb_stable"
    assert updated.notes == "updated notes"
    assert updated.experiment_code == "E2"
    assert registry.get("nb_hijacked") is None


def test_update_rejects_invalid_source_transition(registry_env):
    registry, notebook = registry_env
    entry = registry.register(local_path=notebook)

    with pytest.raises(RegistryError):
        registry.update(entry.notebook_id, source_mode=SourceMode.KAGGLE_REMOTE)

    assert registry.get(entry.notebook_id).source_mode == SourceMode.LOCAL_WORKSPACE


def test_update_and_remove_are_persisted(registry_env):
    registry, notebook = registry_env
    entry = registry.register(local_path=notebook)

    updated = registry.update(entry.notebook_id, notes="reviewed", monitoring_enabled=False)
    assert updated.notes == "reviewed"
    assert updated.monitoring_enabled is False
    assert registry.get(entry.notebook_id).notes == "reviewed"

    assert registry.remove(entry.notebook_id)
    assert registry.get(entry.notebook_id) is None


def test_symlinked_local_notebook_is_rejected(registry_env, tmp_path):
    registry, notebook = registry_env
    link = tmp_path / "linked.ipynb"

    try:
        link.symlink_to(notebook)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")

    with pytest.raises(RegistryError):
        registry.register(local_path=link)
