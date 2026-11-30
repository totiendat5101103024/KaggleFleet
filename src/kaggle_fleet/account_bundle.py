"""
Account export and encrypted migration bundles (`kfleet account export|restore`).

Two kinds of export:

* **Metadata** (`export_metadata`, `metadata_csv`): the account inventory without
  any secret (id, username, label, auth type, status, quota notes, this quota
  week's usage). Safe for `--json`, team audits and spreadsheets.
* **Encrypted bundle** (`write_bundle` / `read_bundle`): everything needed to move
  the accounts to a new machine, credentials included. CLI only: the web panel
  and `/api/*` never offer it.

Bundle format. Python's standard library has no AES, so the encryption itself is
done by the `openssl` executable, and `openssl enc` cannot use AEAD modes such as
AES-GCM. Integrity therefore comes from an encrypt-then-MAC construction:

    KFLEET-ACCOUNTS-BUNDLE-1\\n
    {"cipher": "aes-256-cbc", "kdf": "pbkdf2-sha256", "iter": N, "mac": "hmac-sha256",
     "mac_salt": "<hex>"}\\n
    <hex HMAC-SHA256 over the two lines above and the ciphertext>\\n
    <ciphertext from `openssl enc -aes-256-cbc -pbkdf2 -iter N -md sha256 -salt`>

The HMAC key is derived from the passphrase with PBKDF2-SHA256 and its own salt,
separately from the key openssl derives, and is checked (constant time) before
anything is decrypted. The passphrase reaches openssl through an inherited pipe
(`-pass fd:N`), never through argv or the environment, and the plaintext only
exists in memory and on openssl's stdin/stdout pipes.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .account_manager import AccountManager
from .kaggle_runner import KaggleRunner, empty_usage, quota_info
from .models import utc_now_iso

MAGIC = b"KFLEET-ACCOUNTS-BUNDLE-1\n"
PAYLOAD_KIND = "kaggle-fleet-accounts"
PAYLOAD_VERSION = 1
CIPHER = "aes-256-cbc"
PBKDF2_ITERATIONS = 600_000
MIN_ITERATIONS, MAX_ITERATIONS = 100_000, 10_000_000
MIN_PASSPHRASE_LENGTH = 12
MAX_BUNDLE_BYTES = 10 * 1024 * 1024
PASSPHRASE_ENV = "KAGGLE_FLEET_BUNDLE_PASSPHRASE"

# Account fields that are never secret.
SAFE_FIELDS = ("id", "username", "label", "auth_type", "status", "quota_notes", "notes",
               "created_at", "last_used_at")
CSV_FIELDS = SAFE_FIELDS + ("active", "gpu_hours", "tpu_hours", "active_jobs")

# Account ids name directories under <state dir>/envs/, so a restored id must be a plain name.
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")


class BundleError(RuntimeError):
    """The bundle could not be written, read, decrypted or verified."""


# -- metadata export ------------------------------------------------------------

def export_metadata(mgr: AccountManager, runner: KaggleRunner | None = None) -> dict[str, Any]:
    """The account inventory with this quota week's usage. Contains no credentials."""
    runner = runner or KaggleRunner(account_manager=mgr, storage=mgr.storage)
    usage = runner.gpu_usage_by_account()
    active_id = mgr.get_active_account_id()
    accounts = []
    for acc in mgr.list_accounts():
        d = {k: getattr(acc, k) for k in SAFE_FIELDS}
        d["active"] = acc.id == active_id
        d["usage"] = usage.get(acc.id, empty_usage())
        accounts.append(d)
    return {"exported_at": utc_now_iso(), "active_account_id": active_id, **quota_info(),
            "accounts": accounts}


def metadata_csv(doc: dict[str, Any]) -> str:
    """`export_metadata()` as CSV, one row per account."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(CSV_FIELDS), extrasaction="ignore")
    writer.writeheader()
    for acc in doc.get("accounts", []):
        row = {k: acc.get(k) for k in SAFE_FIELDS}
        row["active"] = acc.get("active", False)
        row.update({k: acc.get("usage", {}).get(k) for k in ("gpu_hours", "tpu_hours", "active_jobs")})
        # A label or note starting with = + - @ would run as a formula in a spreadsheet.
        writer.writerow({k: ("'" + v if isinstance(v, str) and v and v[0] in "=+-@" else v)
                         for k, v in row.items()})
    return buf.getvalue()


# -- encrypted bundle -----------------------------------------------------------

def openssl_bin() -> str | None:
    """The openssl executable ($KAGGLE_FLEET_OPENSSL_BIN, else PATH), or None."""
    return os.environ.get("KAGGLE_FLEET_OPENSSL_BIN", "").strip() or shutil.which("openssl")


def check_passphrase(passphrase: str) -> None:
    if len(passphrase) < MIN_PASSPHRASE_LENGTH:
        raise BundleError(f"Use a passphrase of at least {MIN_PASSPHRASE_LENGTH} characters.")
    if "\n" in passphrase or "\r" in passphrase or "\0" in passphrase:
        raise BundleError("The passphrase cannot contain line breaks or NUL characters.")


def _mac_key(passphrase: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"),
                               b"kfleet-bundle-mac:" + salt, iterations)


def _openssl(decrypt: bool, data: bytes, passphrase: str, iterations: int) -> bytes:
    exe = openssl_bin()
    if not exe:
        raise BundleError("`openssl` was not found. Install it, or set KAGGLE_FLEET_OPENSSL_BIN.")
    cmd = [exe, "enc", "-d" if decrypt else "-e", f"-{CIPHER}", "-pbkdf2", "-iter", str(iterations),
           "-md", "sha256", "-salt"]
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, passphrase.encode("utf-8") + b"\n")
        os.close(write_fd)
        write_fd = -1
        proc = subprocess.run([*cmd, "-pass", f"fd:{read_fd}"], input=data, capture_output=True,
                              pass_fds=(read_fd,), timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        raise BundleError(f"Could not run openssl: {e}") from e
    finally:
        os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)
    if proc.returncode != 0:
        detail = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()[:1]
        action = "decrypt" if decrypt else "encrypt"
        raise BundleError(f"openssl could not {action} the bundle"
                          + (f": {detail[0]}" if detail else "."))
    return proc.stdout


def bundle_payload(mgr: AccountManager, usernames: list[str] | None = None) -> dict[str, Any]:
    """Every account (or those in `usernames`) with credentials. Keep it in memory only."""
    accounts = mgr.list_accounts()
    for acc in accounts:
        mgr.pull_refreshed_credentials(acc)          # include tokens the CLI refreshed
    accounts = mgr.list_accounts()
    if usernames:
        wanted = {u.lower() for u in usernames}
        accounts = [a for a in accounts if a.username.lower() in wanted or a.id in usernames]
        missing = wanted - {a.username.lower() for a in accounts} - {a.id.lower() for a in accounts}
        if missing:
            raise BundleError(f"No such account: {', '.join(sorted(missing))}")
    if not accounts:
        raise BundleError("There are no accounts to export.")
    return {"kind": PAYLOAD_KIND, "version": PAYLOAD_VERSION, "created_at": utc_now_iso(),
            "active_account_id": mgr.get_active_account_id(),
            "accounts": [a.to_dict() for a in accounts]}


def encrypt_bundle(payload: dict[str, Any], passphrase: str,
                   iterations: int = PBKDF2_ITERATIONS) -> bytes:
    check_passphrase(passphrase)
    plaintext = json.dumps(payload).encode("utf-8")
    ciphertext = _openssl(False, plaintext, passphrase, iterations)
    salt = os.urandom(16)
    header = json.dumps({"cipher": CIPHER, "kdf": "pbkdf2-sha256", "iter": iterations,
                         "mac": "hmac-sha256", "mac_salt": salt.hex()}).encode("utf-8") + b"\n"
    mac = hmac.new(_mac_key(passphrase, salt, iterations), MAGIC + header + ciphertext,
                   hashlib.sha256).hexdigest().encode("ascii")
    return MAGIC + header + mac + b"\n" + ciphertext


def decrypt_bundle(blob: bytes, passphrase: str) -> dict[str, Any]:
    if not blob.startswith(MAGIC):
        raise BundleError("This is not a KaggleFleet account bundle.")
    try:
        header_line, mac_line, ciphertext = blob[len(MAGIC):].split(b"\n", 2)
        header = json.loads(header_line)
        iterations = int(header["iter"])
        salt = bytes.fromhex(header["mac_salt"])
        expected = bytes.fromhex(mac_line.decode("ascii"))
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as e:
        raise BundleError("The bundle header is damaged.") from e
    if (header.get("cipher") != CIPHER or header.get("kdf") != "pbkdf2-sha256"
            or header.get("mac") != "hmac-sha256" or not MIN_ITERATIONS <= iterations <= MAX_ITERATIONS):
        raise BundleError("The bundle uses settings this version of KaggleFleet does not accept.")
    actual = hmac.new(_mac_key(passphrase, salt, iterations), MAGIC + header_line + b"\n" + ciphertext,
                      hashlib.sha256).digest()
    if not hmac.compare_digest(actual, expected):
        raise BundleError("Wrong passphrase, or the bundle was changed or damaged.")
    plaintext = _openssl(True, ciphertext, passphrase, iterations)
    try:
        payload = json.loads(plaintext)
    except ValueError as e:
        raise BundleError("The decrypted bundle is not valid JSON.") from e
    if (not isinstance(payload, dict) or payload.get("kind") != PAYLOAD_KIND
            or not isinstance(payload.get("accounts"), list)):
        raise BundleError("The decrypted bundle does not contain KaggleFleet accounts.")
    if payload.get("version") != PAYLOAD_VERSION:
        raise BundleError(f"Unsupported bundle version {payload.get('version')!r}.")
    return payload


def write_bundle(path: str | Path, blob: bytes, overwrite: bool = False) -> Path:
    """Write the encrypted bundle with mode 0600 (never through a symlink)."""
    target = Path(path).expanduser()
    if target.is_symlink() or target.is_dir():
        raise BundleError(f"{target} is a directory or a symlink; choose a regular file path.")
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if overwrite else os.O_EXCL)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(target, flags, 0o600)
    except FileExistsError as e:
        raise BundleError(f"{target} already exists. Pass --overwrite to replace it.") from e
    except OSError as e:
        raise BundleError(f"Could not create {target}: {e.strerror or e}") from e
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
    except OSError as e:
        raise BundleError(f"Could not write {target}: {e.strerror or e}") from e
    return target.resolve()


def read_bundle_file(path: str | Path) -> bytes:
    p = Path(path).expanduser()
    try:
        if p.stat().st_size > MAX_BUNDLE_BYTES:
            raise BundleError(f"{p} is too large to be an account bundle.")
        return p.read_bytes()
    except FileNotFoundError as e:
        raise BundleError(f"{p} not found.") from e
    except OSError as e:
        raise BundleError(f"Could not read {p}: {e.strerror or e}") from e


def restore_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Account records from a decrypted bundle, checked field by field."""
    records = []
    for raw in payload.get("accounts", []):
        if not isinstance(raw, dict):
            raise BundleError("The bundle contains a malformed account record.")
        username = str(raw.get("username") or "").strip()
        if not username or not re.match(r"^[A-Za-z0-9_.-]{1,64}$", username):
            raise BundleError(f"The bundle contains an invalid username: {username[:40]!r}")
        if raw.get("auth_type") not in ("api_key", "oauth_token"):
            raise BundleError(f"Account '{username}' has an unknown auth type.")
        if not isinstance(raw.get("credentials"), dict):
            raise BundleError(f"Account '{username}' has malformed credentials.")
        rec = dict(raw)
        rec["username"] = username
        if not _SAFE_ID.match(str(rec.get("id") or "")):
            rec["id"] = None                 # a new id is generated on restore
        records.append(rec)
    if not records:
        raise BundleError("The bundle contains no accounts.")
    return records
