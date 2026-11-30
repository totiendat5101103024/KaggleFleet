"""
Notebook discovery, inspection, slug generation, and kernel metadata builder.
"""

from __future__ import annotations

import json
import keyword
import math
import re
import shutil
from pathlib import Path
from typing import Any

from . import config
from .models import Account, NotebookInfo, RunOptions


INJECTED_TAG = "injected-parameters"
PARAMETERS_TAG = "parameters"


def parse_param_value(raw: str) -> Any:
    """`--param` value: JSON when it parses (numbers, true/false/null, lists), else the plain string."""
    text = raw.strip()
    try:
        value = json.loads(text)
    except ValueError:
        return raw
    if isinstance(value, float) and not math.isfinite(value):
        return raw
    return value


def parse_param(item: str) -> tuple[str, Any]:
    """'KEY=VALUE' -> (key, value). Raises ValueError."""
    key, sep, raw = item.partition("=")
    key = key.strip()
    if not sep:
        raise ValueError(f"--param '{item}' must look like KEY=VALUE.")
    validate_param_name(key)
    return key, parse_param_value(raw)


def validate_param_name(key: str) -> None:
    if not key.isidentifier() or keyword.iskeyword(key) or key.startswith("__"):
        raise ValueError(f"Parameter name '{key}' is not a valid Python variable name.")


def validate_params(params: Any) -> dict[str, Any]:
    """Check a params mapping: identifier keys, JSON-serializable finite values."""
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise ValueError("'params' must be an object of NAME: value pairs.")
    for key, value in params.items():
        validate_param_name(str(key))
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            raise ValueError(f"Parameter '{key}' must be a JSON value (number, string, bool, "
                             "null, list or object).") from None
    return {str(k): v for k, v in params.items()}


def _py_literal(value: Any) -> str:
    """Python source for a JSON value (json's true/false/null become True/False/None)."""
    return repr(value)


def inject_parameters(nb_data: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """
    Return a copy of the notebook with a code cell that assigns each
    parameter as a variable (plus a `FLEET_PARAMS` dict). Like papermill, the
    cell goes right after the cell tagged `parameters` so it overrides the
    defaults there; without such a cell it goes first.
    """
    import copy

    params = validate_params(params)
    out = copy.deepcopy(nb_data)
    cells = out.setdefault("cells", [])
    cells[:] = [c for c in cells
                if INJECTED_TAG not in ((c.get("metadata") or {}).get("tags") or [])]
    lines = ["# Parameters injected by KaggleFleet\n"]
    lines += [f"{k} = {_py_literal(v)}\n" for k, v in params.items()]
    lines.append(f"FLEET_PARAMS = {_py_literal(params)}\n")
    lines[-1] = lines[-1].rstrip("\n")
    cell: dict[str, Any] = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"tags": [INJECTED_TAG]},
        "outputs": [],
        "source": lines,
    }
    if any("id" in c for c in cells) or (out.get("nbformat", 4) >= 4
                                        and out.get("nbformat_minor", 0) >= 5):
        cell["id"] = "kfleet-injected-parameters"
    at = 0
    for idx, c in enumerate(cells):
        if PARAMETERS_TAG in ((c.get("metadata") or {}).get("tags") or []):
            at = idx + 1
            break
    cells.insert(at, cell)
    return out


class NotebookManager:
    """Discovers, parses, and stages local notebooks for Kaggle execution."""

    def __init__(
        self,
        notebooks_dir: Path | None = None,
        staging_dir: Path | None = None,
    ) -> None:
        self.notebooks_dir = Path(notebooks_dir or config.DEFAULT_NOTEBOOKS_DIR).resolve()
        self.staging_dir = Path(staging_dir or config.STAGING_DIR).resolve()
        self.staging_dir.mkdir(mode=0o755, parents=True, exist_ok=True)

    @staticmethod
    def derive_slug(filename_or_title: str) -> str:
        """Derive a clean, valid Kaggle kernel slug (lowercase alphanumeric and hyphens)."""
        stem = Path(filename_or_title).stem
        cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()
        if not cleaned:
            cleaned = "kaggle-notebook"
        # Prefix slugs that start with a digit (e.g. "00_data_prep") so they read
        # well on Kaggle; derive_title() adds the same prefix so the title
        # still resolves to the slug. Set KAGGLE_FLEET_SLUG_PREFIX per project.
        if cleaned[0].isdigit():
            cleaned = f"{config.SLUG_PREFIX}-{cleaned}"
        elif len(cleaned) < 5:
            cleaned = f"run-{cleaned}"
        return cleaned[:68]

    @staticmethod
    def derive_title(filename: str, first_header: str | None = None) -> str:
        """Derive a human-readable title from markdown header or filename."""
        if first_header:
            return first_header.strip()
        stem = Path(filename).stem
        parts = stem.replace("_", " ").replace("-", " ").split()
        capitalized = " ".join(p.capitalize() if not p.isupper() else p for p in parts)
        if stem[:1].isdigit():
            prefix = config.SLUG_PREFIX
            return f"{prefix.upper() if len(prefix) <= 3 else prefix.capitalize()} {capitalized}"
        return capitalized

    def inspect_notebook(self, notebook_path: str | Path) -> tuple[NotebookInfo, dict[str, Any]]:
        """Inspect a local .ipynb notebook file without external libraries."""
        path = Path(notebook_path).resolve()
        if not path.is_file():
            # Try resolving relative to notebooks_dir
            candidate = (self.notebooks_dir / notebook_path).resolve()
            if candidate.is_file():
                path = candidate
            else:
                candidate = (self.notebooks_dir / Path(notebook_path).name).resolve()
                if not candidate.name.endswith(".ipynb"):
                    candidate = candidate.with_suffix(".ipynb")
                if candidate.is_file():
                    path = candidate
                else:
                    raise FileNotFoundError(
                        f"Notebook file not found at: {notebook_path} "
                        f"(checked {path} and {self.notebooks_dir})"
                    )

        try:
            with open(path, encoding="utf-8") as f:
                nb_data = json.load(f)
        except Exception as e:
            raise ValueError(f"Failed to parse notebook JSON at {path}: {e}")

        cells = nb_data.get("cells", [])
        total_cells = len(cells)
        code_cells = sum(1 for c in cells if c.get("cell_type") == "code")
        markdown_cells = sum(1 for c in cells if c.get("cell_type") == "markdown")

        # Search for first level-1 markdown header
        extracted_header = None
        for cell in cells:
            if cell.get("cell_type") == "markdown":
                source = cell.get("source", [])
                lines = source if isinstance(source, list) else source.splitlines()
                for line in lines:
                    line_str = line.strip()
                    if line_str.startswith("# "):
                        extracted_header = line_str.lstrip("#").strip()
                        break
                if extracted_header:
                    break

        title = self.derive_title(path.name, extracted_header)
        slug = self.derive_slug(path.name)

        stat = path.stat()
        file_size = stat.st_size
        import datetime
        mtime = datetime.datetime.fromtimestamp(stat.st_mtime, datetime.timezone.utc).isoformat()

        info = NotebookInfo(
            name=path.name,
            path=str(path),
            slug=slug,
            title=title,
            total_cells=total_cells,
            code_cells=code_cells,
            markdown_cells=markdown_cells,
            file_size_bytes=file_size,
            last_modified=mtime,
        )

        return info, nb_data

    def list_notebooks(self, directory: Path | None = None) -> list[NotebookInfo]:
        """Scan directory for *.ipynb notebooks and return sorted list of NotebookInfo."""
        target_dir = Path(directory or self.notebooks_dir).resolve()
        if not target_dir.exists():
            return []

        results: list[NotebookInfo] = []
        for file in sorted(target_dir.glob("*.ipynb")):
            if file.name.startswith(".") or ".ipynb_checkpoints" in str(file):
                continue
            try:
                info, _ = self.inspect_notebook(file)
                results.append(info)
            except Exception:
                continue
        return results

    def generate_kernel_metadata(
        self,
        options: RunOptions,
        account: Account,
        notebook_path: Path,
    ) -> dict[str, Any]:
        """Generate clean, official Kaggle kernel-metadata.json dictionary."""
        slug = options.slug or self.derive_slug(notebook_path.name)
        title = options.title or self.derive_title(notebook_path.name)
        kernel_id = f"{account.username}/{slug}"

        accelerator = config.normalize_accelerator(options.accelerator)
        is_tpu = options.enable_tpu or accelerator.startswith("Tpu")
        is_gpu = options.enable_gpu and not is_tpu and accelerator != "None"

        metadata: dict[str, Any] = {
            "id": kernel_id,
            "title": title,
            "code_file": notebook_path.name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": "true",
            "enable_gpu": "true" if is_gpu else "false",
            "enable_tpu": "true" if is_tpu else "false",
            "enable_internet": "true" if options.enable_internet else "false",
            "dataset_sources": options.dataset_sources or [],
            "competition_sources": options.competition_sources or [],
            "kernel_sources": options.kernel_sources or [],
            "model_sources": options.model_sources or [],
        }

        return metadata

    def prepare_staging(
        self,
        job_id: str,
        notebook_path: str | Path,
        options: RunOptions,
        account: Account,
    ) -> Path:
        """Create staging folder, copy notebook, and generate kernel-metadata.json."""
        source_path = Path(notebook_path).resolve()
        if not source_path.exists():
            # Try finding in default notebooks directory
            fallback = self.notebooks_dir / source_path.name
            if fallback.exists():
                source_path = fallback
            else:
                raise FileNotFoundError(f"Notebook file not found: {notebook_path}")

        staging_job_dir = self.staging_dir / job_id
        staging_job_dir.mkdir(mode=0o755, parents=True, exist_ok=True)

        # Copy notebook file into staging
        dest_notebook = staging_job_dir / source_path.name
        shutil.copy2(source_path, dest_notebook)

        # Optionally strip cell outputs from the staged copy (never the source).
        if getattr(options, "strip_outputs", False):
            self._strip_outputs_in_place(dest_notebook)

        # `--param` values become a code cell in the staged copy.
        if getattr(options, "params", None):
            with open(dest_notebook, encoding="utf-8") as f:
                nb_data = json.load(f)
            with open(dest_notebook, "w", encoding="utf-8") as f:
                json.dump(inject_parameters(nb_data, options.params), f, indent=1)

        # Generate and save kernel-metadata.json
        metadata = self.generate_kernel_metadata(options, account, dest_notebook)
        meta_file = staging_job_dir / "kernel-metadata.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        return staging_job_dir

    # -- output stripping ------------------------------------------------------

    @staticmethod
    def strip_cell_outputs(nb_data: dict[str, Any]) -> dict[str, Any]:
        """
        Return a *copy* of the notebook dict with cell outputs cleared.

        Removes ``outputs`` and resets ``execution_count`` to ``None``
        for every code cell, reducing staged notebook size without
        modifying the user's source file.
        """
        import copy

        cleaned = copy.deepcopy(nb_data)
        for cell in cleaned.get("cells", []):
            if cell.get("cell_type") == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
        return cleaned

    @staticmethod
    def _strip_outputs_in_place(notebook_path: Path) -> None:
        """Read, strip, and rewrite the staged notebook file."""
        with open(notebook_path, encoding="utf-8") as f:
            nb_data = json.load(f)
        cleaned = NotebookManager.strip_cell_outputs(nb_data)
        with open(notebook_path, "w", encoding="utf-8") as f:
            json.dump(cleaned, f, indent=1)
