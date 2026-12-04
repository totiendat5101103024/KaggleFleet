"""Version-pinned ZIP-only output manager.

Only a user-selected `.zip` from one exact Kaggle kernel version is downloaded.
Archives are verified but never extracted. Checkpoints are never downloaded,
`raw/` is never created, and destination files are never silently overwritten.
The default adapter uses the official Kaggle CLI `kernels files` and selective
output commands; optional injected adapters must preserve the same version and
ZIP-only contract.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .kaggle_runner import KaggleRunner
from .models import JobRecord, RunOutputRecord, utc_now_iso
from .source_manager import sha256_file
from .storage import StorageEngine

_CHECKPOINT_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin")


class OutputError(ValueError):
    """The requested output cannot be downloaded safely."""


@dataclass
class RemoteOutput:
    name: str
    size_bytes: int | None = None

    @property
    def is_zip(self) -> bool:
        return self.name.lower().endswith(".zip")

    @property
    def is_checkpoint(self) -> bool:
        return self.name.lower().endswith(_CHECKPOINT_SUFFIXES)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size_bytes": self.size_bytes,
            "is_zip": self.is_zip,
            "is_checkpoint": self.is_checkpoint,
        }


class OutputAdapter(Protocol):
    """Adapter contract always binds listing/download to one job and version."""

    def list_outputs(self, job: JobRecord, version: str) -> list[RemoteOutput]:
        ...

    def download_output_zip(
        self, job: JobRecord, version: str, remote_name: str, destination: Path
    ) -> Path:
        ...


class CliOutputAdapter:
    """Version-pinned selective output access through the official Kaggle CLI."""

    def __init__(self, runner: KaggleRunner) -> None:
        self.runner = runner

    def list_outputs(self, job: JobRecord, version: str) -> list[RemoteOutput]:
        items = self.runner.list_kernel_output_files(job.id, version)
        return [RemoteOutput(item["name"], item.get("size_bytes")) for item in items]

    def download_output_zip(
        self, job: JobRecord, version: str, remote_name: str, destination: Path
    ) -> Path:
        downloaded = self.runner.download_kernel_output_file(
            job.id, remote_name, version, destination.parent
        )
        return Path(downloaded)


class AccountRoutedOutputAdapter:
    """Route output requests to an explicitly configured backend per account.

    No backend is inferred and no fallback occurs when an account is absent
    from the map. Callers may map accounts to MCP, CLI, or another adapter.
    """

    def __init__(
        self,
        adapters_by_account: Mapping[str, OutputAdapter],
        external_adapters_by_account: Mapping[str, OutputAdapter] | None = None,
    ) -> None:
        self.adapters_by_account = dict(adapters_by_account)
        self.external_adapters_by_account = dict(external_adapters_by_account or {})
        if not self.adapters_by_account or any(
            not str(account_id).strip() for account_id in self.adapters_by_account
        ):
            raise ValueError("At least one non-empty account id and output adapter are required.")

    def _adapter_for(self, job: JobRecord) -> OutputAdapter:
        if job.run_origin == "external":
            adapter = self.external_adapters_by_account.get(job.account_id)
            if adapter is None:
                raise OutputError(
                    "No external-run output backend is configured for this account."
                )
            return adapter
        adapter = self.adapters_by_account.get(job.account_id)
        if adapter is None:
            raise OutputError(
                "No output backend is configured for this run's KaggleFleet account."
            )
        return adapter

    def list_outputs(self, job: JobRecord, version: str) -> list[RemoteOutput]:
        return self._adapter_for(job).list_outputs(job, version)

    def download_output_zip(
        self, job: JobRecord, version: str, remote_name: str, destination: Path
    ) -> Path:
        return self._adapter_for(job).download_output_zip(
            job, version, remote_name, destination
        )


class ZipOutputManager:
    """Lists outputs and downloads one ZIP through its selected adapter."""

    def __init__(
        self,
        runner: KaggleRunner,
        storage: StorageEngine | None = None,
        adapter: OutputAdapter | None = None,
    ) -> None:
        self.runner = runner
        self.storage = storage or runner.storage
        self.adapter = adapter or CliOutputAdapter(runner)

    # -- destinations ------------------------------------------------------
    def default_destination_dir(self, job_id: str, *, create: bool = False) -> Path:
        """Return this run's output folder, refusing paths outside outputs_dir."""
        job = self._job(job_id)
        root = Path(self.runner.outputs_dir).expanduser()
        root_abs = Path(os.path.abspath(root))
        if root_abs.is_symlink():
            raise OutputError("The configured outputs directory is a symbolic link.")

        preferred = Path(job.download_dir).expanduser() if job.download_dir else root_abs / job.kernel_slug
        if not preferred.is_absolute():
            preferred = root_abs / preferred
        destination = Path(os.path.abspath(preferred))
        try:
            destination.relative_to(root_abs)
        except ValueError:
            raise OutputError(
                "The run's configured output directory is outside KaggleFleet outputs_dir."
            ) from None

        current = destination
        while current != root_abs:
            if current.is_symlink():
                raise OutputError(
                    f"Refusing a symbolic link in the output destination: {current}"
                )
            current = current.parent
        if destination.exists() and not destination.is_dir():
            raise OutputError("The run's output destination exists but is not a directory.")
        if create:
            destination.mkdir(mode=0o700, parents=True, exist_ok=True)
        return destination

    # -- listing -----------------------------------------------------------
    def list_outputs(
        self, job_id: str, version: str | int | None = None
    ) -> dict[str, Any]:
        job = self._job(job_id)
        self._assert_output_ready(job)
        selected_version = self._select_version(job, version)

        try:
            remote = self.adapter.list_outputs(job, selected_version)
        except Exception as exc:
            raise OutputError(f"Could not list outputs for Kaggle version {selected_version}: {exc}") from exc

        return {
            "job_id": job.id,
            "kernel_id": job.kernel_id,
            "remote_version": selected_version,
            "version_source": (
                "external_latest"
                if job.run_origin == "external"
                else job.remote_version_source
                if job.remote_version_source == "push_ack"
                and job.remote_version_after == selected_version
                else "operator_selected"
            ),
            "source": "adapter",
            "destination_directory": str(self.default_destination_dir(job_id)),
            "supported": bool(remote),
            "listing_error": None if remote else "No output files were returned for this version.",
            "outputs": [o.to_dict() for o in remote],
            "zip_files": [o.name for o in remote if o.is_zip],
            "checkpoint_files": [o.name for o in remote if o.is_checkpoint],
            "note": (
                "Checkpoint files are listed for transparency and are never downloaded individually."
                if any(o.is_checkpoint for o in remote) else None
            ),
        }

    @staticmethod
    def _assert_output_ready(job: JobRecord) -> None:
        if job.status_uncertain or job.status == "UNKNOWN":
            raise OutputError(
                "The run status is uncertain. Reconcile the run with Kaggle before accessing outputs."
            )
        if job.status not in ("COMPLETE", "DOWNLOADED"):
            raise OutputError(
                f"Outputs are available only after a confirmed COMPLETE run; current status is {job.status}."
            )

    def _select_version(self, job: JobRecord, requested: str | int | None) -> str:
        if job.run_origin == "external":
            if not job.external_run_key:
                raise OutputError(
                    "The external run has no lastRunTime identity; outputs are unavailable."
                )
            selector = f"external-latest:{job.external_run_key}"
            if requested not in (None, "", selector):
                raise OutputError(
                    "External runs can expose outputs only while the discovered latest run "
                    "still matches this job; numeric historical versions are not available here."
                )
            return selector

        run_version = (
            str(job.remote_version_after or "").strip()
            if job.remote_version_source == "push_ack" else ""
        )
        output_version = str(job.output_version_selected or "").strip()

        if requested is None or str(requested).strip() == "":
            selected = run_version or output_version
        else:
            selected = str(requested).strip()

            if not selected.isascii() or not selected.isdigit() or int(selected) < 1:
                raise OutputError("Kaggle version must be a positive integer.")

            if run_version and selected != run_version:
                raise OutputError(
                    f"Requested version {selected} differs from the run's recorded "
                    f"version {run_version}."
                )

            if not run_version and output_version != selected:
                job.output_version_selected = selected
                self.runner.save_job(job)

        if not selected or not selected.isascii() or not selected.isdigit() or int(selected) < 1:
            raise OutputError(
                "The exact Kaggle version is not recorded. Supply --version from the "
                "Kaggle run page; KaggleFleet will not use the latest version implicitly."
            )

        return selected

    # -- selection ---------------------------------------------------------
    @staticmethod
    def select_zip(outputs: list[RemoteOutput], chosen: str | None = None) -> RemoteOutput:
        zips = [o for o in outputs if o.is_zip]
        if chosen:
            for output in outputs:
                if output.name == chosen:
                    if not output.is_zip:
                        raise OutputError(f"'{chosen}' is not a ZIP file.")
                    if output.is_checkpoint:
                        raise OutputError("Checkpoint files are never downloaded.")
                    return output
            raise OutputError(f"'{chosen}' is not in the run output list.")
        if not zips:
            raise OutputError("The run has no ZIP output.")
        if len(zips) > 1:
            raise OutputError(
                "The run has multiple ZIP files; choose one explicitly: "
                + ", ".join(o.name for o in zips)
            )
        return zips[0]

    # -- download ----------------------------------------------------------
    def download_zip(
        self,
        job_id: str,
        remote_name: str,
        destination_dir: str | Path,
        overwrite: bool = False,
        version: str | None = None,
    ) -> dict[str, Any]:
        job = self._job(job_id)
        self._assert_output_ready(job)
        selected_version = self._select_version(job, version)
        name = Path(remote_name).name
        if name != remote_name or "/" in name or "\\" in name:
            raise OutputError("remote_name must be a plain file name.")
        if not name.lower().endswith(".zip"):
            raise OutputError("Only .zip outputs can be downloaded.")
        if name.lower().endswith(_CHECKPOINT_SUFFIXES):
            raise OutputError("Checkpoint files are never downloaded.")

        destination = Path(destination_dir).expanduser()
        unresolved_destination = Path(os.path.abspath(destination))
        # Reject symlinks in the selected directory path instead of resolving
        # them silently to a different destination.
        for component in (unresolved_destination, *unresolved_destination.parents):
            if component.is_symlink():
                raise OutputError(
                    f"Refusing a symbolic link in the destination path: {component}"
                )
        if not unresolved_destination.is_dir():
            raise OutputError(
                f"Destination directory does not exist: {unresolved_destination}"
            )
        dest_dir = unresolved_destination.resolve(strict=True)
        dest = dest_dir / name

        if dest.is_symlink():
            raise OutputError(f"Refusing to write through a symbolic link: {dest}")
        if dest.exists() and not overwrite:
            return self._exists_result(dest, selected_version)

        with tempfile.TemporaryDirectory(prefix="kfleet_zip_") as tmp:
            tmp_path = Path(tmp)
            try:
                source = self.adapter.download_output_zip(
                    job, selected_version, name, tmp_path / name
                )
            except Exception as exc:
                raise OutputError(
                    f"Could not fetch {name} from Kaggle version {selected_version}: {exc}"
                ) from exc

            source = Path(source)
            if source.is_symlink() or not source.is_file():
                raise OutputError(f"Kaggle did not return a regular file for '{name}'.")
            try:
                source_resolved = source.resolve()
                source_resolved.relative_to(tmp_path.resolve())
            except (OSError, ValueError) as exc:
                raise OutputError("Downloaded ZIP escaped its temporary directory.") from exc
            if not zipfile.is_zipfile(source):
                raise OutputError(
                    f"Downloaded artifact '{name}' has a .zip extension but is not a valid ZIP archive."
                )

            try:
                installed = self._install_download(source, dest, overwrite=overwrite)
            except OSError as exc:
                raise OutputError(f"Could not safely install '{name}': {exc}") from exc
            if not installed:
                return self._exists_result(dest, selected_version)

        record = RunOutputRecord(
            run_id=job.id,
            remote_file_name=name,
            remote_version=selected_version,
            destination_directory=str(dest_dir),
            local_file_path=str(dest),
            file_size=dest.stat().st_size,
            checksum=sha256_file(dest),
            download_status="DOWNLOADED",
            downloaded_at=utc_now_iso(),
        )
        self._save_record(record)
        return {
            "success": True,
            "status": "downloaded",
            "record": record.to_dict(),
            "warning": None,
            "extracted": False,
            "note": "ZIP saved as-is; KaggleFleet does not extract it.",
        }

    @staticmethod
    def _exists_result(dest: Path, version: str) -> dict[str, Any]:
        suggested = ZipOutputManager._suggest_name(dest, version)
        return {
            "success": False,
            "status": "exists",
            "error": (
                f"{dest} already exists. Pass overwrite=True or use the "
                f"suggested name {suggested.name}."
            ),
            "suggested_name": suggested.name,
            "destination_directory": str(dest.parent),
        }

    @staticmethod
    def _install_download(source: Path, dest: Path, *, overwrite: bool) -> bool:
        """Install a verified ZIP atomically; return False on no-overwrite race."""
        if dest.is_symlink():
            raise OutputError(f"Refusing to replace a symbolic link: {dest}")

        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "wb") as target, source.open("rb") as source_file:
                shutil.copyfileobj(source_file, target)
                target.flush()
                os.fsync(target.fileno())
            os.chmod(temporary, 0o644)

            if overwrite:
                # os.replace swaps the directory entry atomically and does not
                # follow an existing symlink at the destination.
                if dest.is_symlink():
                    raise OutputError(f"Refusing to replace a symbolic link: {dest}")
                os.replace(temporary, dest)
                return True

            try:
                # A same-filesystem hard link is an atomic no-clobber install.
                # It fails if any file, directory, or symlink appeared at dest.
                os.link(temporary, dest)
            except FileExistsError:
                return False
            return True
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def history(self, run_id: str | None = None) -> list[RunOutputRecord]:
        doc = self.storage.load_run_outputs()
        records = [RunOutputRecord.from_dict(d) for d in doc.get("outputs", [])]
        if run_id:
            records = [r for r in records if r.run_id == run_id]
        records.sort(key=lambda r: r.downloaded_at, reverse=True)
        return records

    # -- helpers -----------------------------------------------------------
    def _job(self, job_id: str) -> JobRecord:
        job = self.runner.get_job(job_id)
        if not job:
            raise OutputError(f"Job '{job_id}' not found.")
        return job

    def _save_record(self, record: RunOutputRecord) -> None:
        with self.storage.transaction():
            doc = self.storage.load_run_outputs()
            items = doc.get("outputs", [])
            items.append(record.to_dict())
            doc["outputs"] = items[-1000:]
            self.storage.save_run_outputs(doc)

    @staticmethod
    def _suggest_name(dest: Path, version: str) -> Path:
        safe_version = "".join(c for c in str(version) if c.isalnum() or c in "-_")[:24]
        return dest.with_name(f"{dest.stem}-{safe_version or 'new'}{dest.suffix}")
