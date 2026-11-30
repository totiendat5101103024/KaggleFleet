"""
REST API request handlers and endpoint dispatchers for KaggleFleet.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from .. import __version__, config
from ..account_manager import AccountManager
from ..models import JobStatus, RunOptions
from ..notebook_manager import NotebookManager
from ..kaggle_runner import KaggleRunner, PreflightError, empty_usage, quota_info
from ..notebook_manager import validate_params
from ..scheduler import JobQueue
from ..storage import StorageEngine
from ..worker import worker_status


class ApiDispatcher:
    """Dispatches incoming JSON REST requests to core KaggleFleet managers."""

    def __init__(
        self,
        account_manager: AccountManager | None = None,
        notebook_manager: NotebookManager | None = None,
        runner: KaggleRunner | None = None,
        storage: StorageEngine | None = None,
    ) -> None:
        self.storage = storage or StorageEngine()
        self.account_manager = account_manager or AccountManager(storage=self.storage)
        self.notebook_manager = notebook_manager or NotebookManager()
        self.runner = runner or KaggleRunner(
            account_manager=self.account_manager,
            notebook_manager=self.notebook_manager,
            storage=self.storage,
        )

    def dispatch(
        self,
        method: str,
        path: str,
        query_string: str = "",
        body_data: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Main dispatcher entrypoint returning (HTTP status code, response dict)."""
        method = method.upper()
        clean_path = path.strip("/").split("/")
        # Path format: /api/<resource>/[sub_resource]/...
        if not clean_path or clean_path[0] != "api":
            return 404, {"error": "Not Found"}

        resource = clean_path[1] if len(clean_path) > 1 else ""
        query = parse_qs(query_string)

        try:
            if resource == "status":
                return self._handle_status(method)

            elif resource == "accounts":
                return self._handle_accounts(method, clean_path[2:], query, body_data or {})

            elif resource == "notebooks":
                return self._handle_notebooks(method, clean_path[2:], query)

            elif resource == "runs":
                return self._handle_runs(method, clean_path[2:], query, body_data or {})

            elif resource == "queue":
                return self._handle_queue(method, clean_path[2:], query, body_data or {})

            elif resource == "sweeps":
                return self._handle_sweeps(method, clean_path[2:], body_data or {})

            elif resource == "pipelines":
                return self._handle_pipelines(method, clean_path[2:], body_data or {})

            return 404, {"error": f"Unknown API endpoint: /{'/'.join(clean_path)}"}

        except ValueError as ve:
            return 400, {"error": str(ve)}
        except Exception as ex:
            return 500, {"error": f"Internal Server Error: {str(ex)}"}

    @staticmethod
    def _public(account) -> dict[str, Any]:
        """Account as JSON for the browser: tokens and API keys never leave the server."""
        d = account.to_dict()
        d["credentials"] = {}
        return d

    # -------------------------------------------------------------------------
    # /api/status
    # -------------------------------------------------------------------------
    def _handle_status(self, method: str) -> tuple[int, dict[str, Any]]:
        if method != "GET":
            return 405, {"error": "Method Not Allowed"}

        active_account = self.account_manager.get_active_account()
        accounts = self.account_manager.list_accounts()
        notebooks = self.notebook_manager.list_notebooks()

        # Check kaggle CLI version and path
        kaggle_bin = config.kaggle_bin()
        kaggle_cli_path = shutil.which(kaggle_bin)
        kaggle_version = "Unknown"
        kaggle_ok = False
        if kaggle_cli_path:
            try:
                proc = subprocess.run(
                    [kaggle_bin, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if proc.returncode == 0:
                    kaggle_version = proc.stdout.strip()
                    kaggle_ok = True
                else:
                    kaggle_version = proc.stderr.strip() or "Installed (Error running)"
            except Exception as e:
                kaggle_version = f"Error: {e}"

        return 200, {
            "version": __version__,
            "status": "ok",
            "kaggle_cli": {
                "installed": kaggle_ok,
                "path": kaggle_cli_path,
                "version": kaggle_version,
            },
            "active_account": self._public(active_account) if active_account else None,
            "total_accounts": len(accounts),
            "total_notebooks": len(notebooks),
            "base_hub_dir": str(self.storage.base_dir),
            "staging_dir": str(self.notebook_manager.staging_dir),
            "notebooks_dir": str(self.notebook_manager.notebooks_dir),
            "outputs_dir": str(self.runner.outputs_dir),
            "worker": worker_status(self.storage.base_dir),
        }

    # -------------------------------------------------------------------------
    # /api/accounts
    # -------------------------------------------------------------------------
    def _handle_accounts(
        self,
        method: str,
        sub_path: list[str],
        query: dict[str, list[str]],
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        # GET /api/accounts
        if not sub_path:
            if method == "GET":
                accounts = self.account_manager.list_accounts()
                active_id = self.account_manager.get_active_account_id()
                usage = self.runner.gpu_usage_by_account()
                out = []
                for a in accounts:
                    d = self._public(a)
                    d["usage"] = usage.get(a.id, empty_usage())
                    out.append(d)
                return 200, {
                    "accounts": out,
                    "active_account_id": active_id,
                    **quota_info(),
                }
            elif method == "POST":
                # Add account
                username = body.get("username", "").strip()
                if not username:
                    return 400, {"error": "Missing required 'username' field"}

                auth_type = body.get("auth_type", "api_key")
                credentials = body.get("credentials", {})
                if auth_type == "api_key" and not credentials.get("key"):
                    if "api_key" in body:
                        credentials["key"] = body["api_key"]
                    elif "key" in body:
                        credentials["key"] = body["key"]
                    else:
                        return 400, {"error": "Missing 'api_key' or credentials key"}

                label = body.get("label", username)
                make_active = bool(body.get("make_active", False))
                quota_notes = body.get("quota_notes", "30h weekly GPU")
                notes = body.get("notes", "")

                acc = self.account_manager.add_account(
                    label=label,
                    username=username,
                    auth_type=auth_type,
                    credentials=credentials,
                    make_active=make_active,
                    quota_notes=quota_notes,
                    notes=notes,
                )
                return 201, {"success": True, "account": self._public(acc)}
            else:
                return 405, {"error": "Method Not Allowed"}

        # POST /api/accounts/login -- sandboxed browser sign-in (blocks until done)
        if len(sub_path) == 1 and sub_path[0] == "login":
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            try:
                acc = self.account_manager.login_oauth(
                    label=(body.get("label") or "").strip() or None,
                    make_active=bool(body.get("make_active", False)),
                    timeout=int(body.get("timeout", 600)),
                )
            except RuntimeError as e:
                return 409, {"error": str(e)}
            valid, msg = self.account_manager.test_account(acc.id)
            acc = self.account_manager.get_account(acc.id) or acc
            return 201, {"success": True, "account": self._public(acc), "valid": valid, "message": msg}

        # POST /api/accounts/login/{start,finish,cancel} -- sign in with a link + code.
        # The link can be opened in any browser profile or private window, so
        # any Kaggle account can be added, not just the one the browser uses.
        if len(sub_path) == 2 and sub_path[0] == "login":
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            step = sub_path[1]
            try:
                if step == "start":
                    return 200, self.account_manager.start_link_login(
                        label=(body.get("label") or "").strip() or None,
                        make_active=bool(body.get("make_active", False)),
                    )
                if step == "finish":
                    acc = self.account_manager.finish_link_login(
                        str(body.get("session", "")), str(body.get("code", "")))
                    valid, msg = self.account_manager.test_account(acc.id)
                    acc = self.account_manager.get_account(acc.id) or acc
                    return 201, {"success": True, "account": self._public(acc),
                                 "valid": valid, "message": msg}
                if step == "cancel":
                    return 200, {"success": self.account_manager.cancel_link_login(
                        str(body.get("session", "")))}
            except RuntimeError as e:
                return 409, {"error": str(e)}
            return 404, {"error": f"Unknown login step '{step}'"}

        # Sub-endpoints: /api/accounts/import
        if len(sub_path) == 1 and sub_path[0] == "import":
            if method == "POST":
                imported = self.account_manager.import_existing_credentials()
                return 200, {
                    "success": True,
                    "imported_count": len(imported),
                    "accounts": [self._public(a) for a in imported],
                }
            return 405, {"error": "Method Not Allowed"}

        acc_id = sub_path[0]

        # DELETE /api/accounts/:id
        if len(sub_path) == 1 and method == "DELETE":
            ok = self.account_manager.delete_account(acc_id)
            if ok:
                return 200, {"success": True, "deleted_id": acc_id}
            return 404, {"error": f"Account '{acc_id}' not found"}

        # GET /api/accounts/:id
        if len(sub_path) == 1 and method == "GET":
            acc = self.account_manager.get_account(acc_id)
            if not acc:
                return 404, {"error": f"Account '{acc_id}' not found"}
            return 200, {"account": self._public(acc)}

        # Action sub-endpoints: /api/accounts/:id/switch or /api/accounts/:id/test
        if len(sub_path) == 2:
            action = sub_path[1]
            if action == "switch" and method == "POST":
                acc = self.account_manager.set_active_account(acc_id)
                return 200, {"success": True, "active_account_id": acc.id, "account": self._public(acc)}

            elif action == "test" and method == "POST":
                acc = self.account_manager.get_account(acc_id)
                if not acc:
                    return 404, {"error": f"Account '{acc_id}' not found"}
                valid, msg = self.account_manager.test_account(acc.id)
                return 200, {"valid": valid, "message": msg, "status": "valid" if valid else "invalid"}

        return 404, {"error": "Endpoint Not Found"}

    # -------------------------------------------------------------------------
    # /api/notebooks
    # -------------------------------------------------------------------------
    def _handle_notebooks(
        self,
        method: str,
        sub_path: list[str],
        query: dict[str, list[str]],
    ) -> tuple[int, dict[str, Any]]:
        if method != "GET":
            return 405, {"error": "Method Not Allowed"}

        # GET /api/notebooks
        if not sub_path:
            custom_dir = query.get("path", [None])[0]
            target_path = Path(custom_dir) if custom_dir else None
            notebooks = self.notebook_manager.list_notebooks(directory=target_path)
            return 200, {
                "notebooks": [n.to_dict() for n in notebooks],
                "directory": str(target_path or self.notebook_manager.notebooks_dir),
            }

        # GET /api/notebooks/:name
        nb_name = sub_path[0]
        try:
            info, data = self.notebook_manager.inspect_notebook(nb_name)
            cells = data.get("cells", [])
            preview = []
            for cell in cells[:5]:
                ctype = cell.get("cell_type", "")
                src = cell.get("source", [])
                src_str = "".join(src) if isinstance(src, list) else src
                preview.append({
                    "cell_type": ctype,
                    "preview": src_str[:200],
                })
            return 200, {
                "notebook": info.to_dict(),
                "cell_preview": preview,
            }
        except FileNotFoundError:
            return 404, {"error": f"Notebook '{nb_name}' not found"}
        except Exception as e:
            return 400, {"error": f"Failed to parse notebook: {e}"}

    @staticmethod
    def _sources(body: dict[str, Any], key: str) -> list[str]:
        value = body.get(key) or []
        if isinstance(value, str):
            value = value.split(",")
        if not isinstance(value, list):
            raise ValueError(f"'{key}' must be a list of strings")
        return [str(v).strip() for v in value if str(v).strip()]

    def _run_options(self, body: dict[str, Any]) -> tuple[RunOptions, int | None]:
        """RunOptions and the run-time cap (seconds) from a POST /api/runs or /api/queue body."""
        # Kernel run-time cap on Kaggle (`kernels push -t`). Empty -> 12h session limit.
        max_hours = body.get("max_runtime_hours")
        max_runtime = int(float(max_hours) * 3600) if max_hours not in (None, "") else None
        options = RunOptions(
            notebook=body.get("notebook"),
            account_id=body.get("account_id"),
            title=body.get("title"),
            slug=body.get("slug"),
            accelerator=body.get("accelerator", "NvidiaTeslaT4"),
            enable_gpu=bool(body.get("enable_gpu", True)),
            enable_internet=bool(body.get("enable_internet", True)),
            dataset_sources=self._sources(body, "dataset_sources"),
            competition_sources=self._sources(body, "competition_sources"),
            kernel_sources=self._sources(body, "kernel_sources"),
            model_sources=self._sources(body, "model_sources"),
            auto_download=bool(body.get("auto_download", True)),
            strip_outputs=bool(body.get("strip_outputs", False)),
            force=bool(body.get("force", False)),
            params=validate_params(body.get("params")),
        )
        return options, max_runtime

    @staticmethod
    def _chain_args(body: dict[str, Any]) -> dict[str, Any]:
        return {"max_chains": int(body.get("max_chains", 1) or 1),
                "chain_stop_file": body.get("stop_file") or None}

    # -------------------------------------------------------------------------
    # /api/queue
    # -------------------------------------------------------------------------
    def _handle_queue(
        self,
        method: str,
        sub_path: list[str],
        query: dict[str, list[str]],
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        queue = JobQueue(self.runner)
        if not sub_path:
            if method == "GET":
                include_all = query.get("all", ["false"])[0].lower() in ("true", "1")
                return 200, {
                    "items": [queue.public(i) for i in queue.list(include_finished=include_all)],
                    "counts": queue.counts(),
                    "worker": worker_status(self.storage.base_dir),
                }
            if method == "POST":
                if not body.get("notebook"):
                    return 400, {"error": "Missing 'notebook' parameter"}
                options, max_runtime = self._run_options(body)
                after = body.get("depends_on") or body.get("after") or []
                if isinstance(after, str):
                    after = [after]
                try:
                    item = queue.add(
                        options,
                        depends_on=[str(a) for a in after],
                        on_failure=str(body.get("on_failure", "stop")),
                        priority=int(body.get("priority", 0) or 0),
                        attach_outputs=bool(body.get("attach_outputs", False)),
                        bridge_outputs=bool(body.get("bridge_outputs", False)),
                        max_runtime=max_runtime,
                        **self._chain_args(body),
                    )
                except PreflightError as e:
                    return 409, {"error": str(e), "preflight": e.checks}
                except FileNotFoundError as e:
                    return 404, {"error": str(e)}
                return 201, {"success": True, "item": queue.public(item)}
            if method == "DELETE":
                return 200, {"success": True,
                             **queue.clear(pending=query.get("pending", ["false"])[0].lower()
                                           in ("true", "1"))}
            return 405, {"error": "Method Not Allowed"}

        item_id = sub_path[0]
        if len(sub_path) == 1 and method == "GET":
            item = queue.get(item_id)
            if not item:
                return 404, {"error": f"Queue item '{item_id}' not found"}
            return 200, {"item": queue.public(item)}
        if len(sub_path) == 1 and method == "DELETE":
            try:
                item = queue.cancel(item_id)
            except LookupError as e:
                return 404, {"error": str(e)}
            except ValueError as e:
                return 409, {"error": str(e)}
            return 200, {"success": True, "item": queue.public(item)}
        return 404, {"error": "Endpoint Not Found"}

    # -------------------------------------------------------------------------
    # /api/sweeps
    # -------------------------------------------------------------------------
    def _handle_sweeps(self, method: str, sub_path: list[str], body: dict[str, Any]
                       ) -> tuple[int, dict[str, Any]]:
        from ..sweeps import DEFAULT_MAX_RUNS, parse_grid, plan_sweep

        queue = JobQueue(self.runner)
        if sub_path:
            if method != "GET":
                return 405, {"error": "Method Not Allowed"}
            items = queue.group_items(sub_path[0])
            if not items:
                return 404, {"error": f"Sweep '{sub_path[0]}' not found in the queue"}
            return 200, {"sweep_id": sub_path[0], "items": [queue.public(i) for i in items]}
        if method != "POST":
            return 405, {"error": "Method Not Allowed"}
        if not body.get("notebook"):
            return 400, {"error": "Missing 'notebook' parameter"}
        grid = body.get("grid")
        if not isinstance(grid, dict):
            return 400, {"error": "'grid' must be an object of NAME: [values]"}
        options, max_runtime = self._run_options(body)
        try:
            group, items = plan_sweep(
                queue, options, parse_grid(grid),
                max_runs=int(body.get("max_runs", DEFAULT_MAX_RUNS) or DEFAULT_MAX_RUNS),
                priority=int(body.get("priority", 0) or 0), max_runtime=max_runtime,
                **self._chain_args(body))
        except PreflightError as e:
            return 409, {"error": str(e), "preflight": e.checks}
        except FileNotFoundError as e:
            return 404, {"error": str(e)}
        dry_run = bool(body.get("dry_run", False))
        if not dry_run:
            queue.add_many(items)
        return (200 if dry_run else 201), {
            "success": True, "dry_run": dry_run, "sweep_id": group, "count": len(items),
            "runs": [{"item_id": i.id, "slug": i.options["slug"], "params": i.options["params"]}
                     for i in items],
        }

    # -------------------------------------------------------------------------
    # /api/pipelines
    # -------------------------------------------------------------------------
    def _handle_pipelines(self, method: str, sub_path: list[str], body: dict[str, Any]
                          ) -> tuple[int, dict[str, Any]]:
        from ..pipelines import PipelineError, PipelineManager

        pm = PipelineManager(self.runner)
        if not sub_path:
            if method == "GET":
                return 200, {"pipelines": [
                    {k: r.get(k) for k in ("id", "name", "state", "created_at", "finished_at")}
                    for r in pm.list()]}
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            defn = body.get("definition")
            if not isinstance(defn, dict):
                return 400, {"error": "'definition' must be a pipeline object (the contents of fleet.json)"}
            try:
                if body.get("validate_only") or body.get("dry_run"):
                    return 200, {"success": True, **pm.validate(defn)}
                record = pm.run(defn, source="api")
            except PipelineError as e:
                return 400, {"error": str(e), "errors": e.errors}
            return 201, {"success": True, "pipeline": record}

        record = pm.get(sub_path[0])
        if record is None:
            return 404, {"error": f"Pipeline '{sub_path[0]}' not found"}
        if len(sub_path) == 1 and method == "GET":
            return 200, {"pipeline": pm.status(record)}
        if len(sub_path) == 1 and method == "DELETE":
            return 200, {"success": True, **pm.cancel(record)}
        return 404, {"error": "Endpoint Not Found"}

    # -------------------------------------------------------------------------
    # /api/runs
    # -------------------------------------------------------------------------
    def _handle_runs(
        self,
        method: str,
        sub_path: list[str],
        query: dict[str, list[str]],
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        # GET /api/runs
        if not sub_path:
            if method == "GET":
                limit_str = query.get("limit", ["50"])[0]
                limit = int(limit_str) if limit_str.isdigit() else 50
                acc_filter = query.get("account", [None])[0]
                jobs = self.runner.list_jobs(account_id=acc_filter, limit=limit)
                return 200, {"jobs": [j.to_dict() for j in jobs]}

            elif method == "POST":
                # Launch a new run
                notebook = body.get("notebook")
                if not notebook:
                    return 400, {"error": "Missing 'notebook' parameter"}

                options, max_runtime = self._run_options(body)
                accelerator, auto_download = options.accelerator, options.auto_download
                chain = self._chain_args(body)
                if chain["max_chains"] > 1:
                    from ..scheduler import MAX_CHAINS, chain_params, validate_stop_file
                    if chain["max_chains"] > MAX_CHAINS:
                        return 400, {"error": f"max_chains must be at most {MAX_CHAINS}"}
                    validate_stop_file(chain["chain_stop_file"])
                    options.params = chain_params(options.params, 1, chain["max_chains"], None)

                # Resolve the account ("auto" picks one), run preflight checks, stage.
                try:
                    job = self.runner.submit_job(
                        options, chain_index=1 if chain["max_chains"] > 1 else None)
                except PreflightError as e:
                    return 409, {"error": str(e), "preflight": e.checks}

                # Push directly
                job = self.runner.push_job(job.id, accelerator=accelerator, timeout=max_runtime)
                extra: dict[str, Any] = {}
                if chain["max_chains"] > 1 and job.status != JobStatus.ERROR:
                    nxt = JobQueue(self.runner).queue_next_chunk(
                        job.id, options, job, 2, chain["max_chains"], chain["chain_stop_file"],
                        max_runtime)
                    extra["next_chunk"] = nxt.id if nxt else None

                # A worker (in this server or `kfleet worker`) polls and downloads
                # every pushed job. Without one, watch this job in a thread.
                if (auto_download and job.status != JobStatus.ERROR
                        and not worker_status(self.storage.base_dir)["running"]):
                    self.runner.run_job_async(job.id, auto_download=True, poll_interval=10)

                return 201, {"success": True, "job": job.to_dict(), **extra}
            else:
                return 405, {"error": "Method Not Allowed"}

        job_id = sub_path[0]

        # GET /api/runs/:id
        if len(sub_path) == 1 and method == "GET":
            # Refresh status if requested or if job is currently active
            refresh = query.get("refresh", ["false"])[0].lower() in ["true", "1"]
            job = self.runner.get_job(job_id)
            if not job:
                return 404, {"error": f"Job '{job_id}' not found"}

            if refresh or job.status in [JobStatus.QUEUED, JobStatus.RUNNING]:
                try:
                    job = self.runner.check_status(job_id)
                except Exception:
                    pass

            return 200, {"job": job.to_dict()}

        # GET /api/runs/:id/logs
        if len(sub_path) == 2 and sub_path[1] == "logs":
            if method != "GET":
                return 405, {"error": "Method Not Allowed"}
            job = self.runner.get_job(job_id)
            if not job:
                return 404, {"error": f"Job '{job_id}' not found"}

            follow = query.get("follow", ["false"])[0].lower() in ["true", "1"]
            logs = self.runner.get_logs(job_id, follow=follow)
            return 200, {
                "job_id": job.id,
                "status": job.status,
                "logs": logs,
            }

        # POST /api/runs/:id/download
        if len(sub_path) == 2 and sub_path[1] == "download":
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            custom_dir = body.get("output_path") if body else None
            try:
                out_dir = self.runner.download_outputs(job_id, output_dir=custom_dir)
                job = self.runner.get_job(job_id)
                return 200, {
                    "success": True,
                    "output_dir": out_dir,
                    "job": job.to_dict() if job else None,
                }
            except Exception as e:
                return 500, {"error": f"Download failed: {e}"}

        return 404, {"error": "Endpoint Not Found"}
