"""Immutable provenance manifests and reproduction validator for benchmark runs.

Modeled on `scripts/shd_calibration/provenance.py`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

from scripts.benchmarks.fixture_io import sha256_file


def _run_cmd(root: Path, *args: str) -> str:
    try:
        return subprocess.check_output(args, cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _cpu_info() -> str:
    proc = platform.processor()
    if proc:
        return f"{proc} ({os.cpu_count() or 1} logical CPUs)"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, val = line.split(":", 1)
                return f"{val.strip()} ({os.cpu_count() or 1} logical CPUs)"
    return f"{platform.machine()} ({os.cpu_count() or 1} logical CPUs)"


def pip_freeze_list() -> list[str]:
    try:
        out = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return sorted(line.strip() for line in out.splitlines() if line.strip())
    except (OSError, subprocess.CalledProcessError):
        return []


def environment_record(root: Path) -> dict[str, Any]:
    cargo_lock = root / "Cargo.lock"
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "os_platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_info": _cpu_info(),
        "python": sys.version,
        "rustc": _run_cmd(root, "rustc", "--version"),
        "cargo": _run_cmd(root, "cargo", "--version"),
        "git_head": _run_cmd(root, "git", "rev-parse", "HEAD"),
        "git_status_sha256": hashlib.sha256(
            _run_cmd(root, "git", "status", "--porcelain=v1").encode("utf-8")
        ).hexdigest(),
        "cargo_lock_sha256": sha256_file(cargo_lock) if cargo_lock.is_file() else "missing",
        "pip_freeze": pip_freeze_list(),
    }


def write_immutable_manifest(path: Path, payload: dict[str, Any]) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != encoded:
            raise RuntimeError(f"immutable manifest mismatch: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp-{os.getpid()}")
    with tmp.open("wb") as fh:
        fh.write(encoded)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _parse_pip_pins(freeze: list[str]) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in freeze:
        if "==" in line:
            pkg, ver = line.split("==", 1)
            pins[pkg.strip().lower()] = ver.strip()
    return pins


def validate_manifest_for_repro(
    manifest_path: Path,
    root: Path,
    strict_git: bool = False,
) -> dict[str, Any]:
    """Validate Git HEAD, Cargo.lock, Python package pins, fixture hashes, and seeds."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    env = manifest.get("environment", {})
    current = environment_record(root)
    errors: list[str] = []
    warnings: list[str] = []

    if env.get("git_head") and env["git_head"] != current["git_head"]:
        msg = f"git HEAD mismatch: manifest={env['git_head']} current={current['git_head']}"
        if strict_git:
            errors.append(msg)
        else:
            warnings.append(msg)

    if env.get("cargo_lock_sha256") and env["cargo_lock_sha256"] != current["cargo_lock_sha256"]:
        errors.append(
            f"Cargo.lock SHA-256 mismatch: manifest={env['cargo_lock_sha256']} "
            f"current={current['cargo_lock_sha256']}"
        )

    expected_pins = _parse_pip_pins(env.get("pip_freeze", []))
    current_pins = _parse_pip_pins(current.get("pip_freeze", []))
    for pkg in ("numpy", "scipy", "brian2", "torch", "norse", "snntorch"):
        if pkg in expected_pins and current_pins.get(pkg) != expected_pins[pkg]:
            errors.append(
                f"Python package pin mismatch for '{pkg}': "
                f"manifest={expected_pins[pkg]} current={current_pins.get(pkg)}"
            )

    seeds = manifest.get("seeds")
    if not isinstance(seeds, list) or len(seeds) < 1:
        errors.append("manifest missing non-empty 'seeds' list")

    # Verify any fixture files still present on disk match their recorded SHA-256.
    for rel_or_key, expected_sha in manifest.get("fixture_sha256s", {}).items():
        candidate = manifest_path.parent / "fixtures" / f"{rel_or_key}.bin"
        if candidate.is_file():
            actual_sha = sha256_file(candidate)
            if actual_sha != expected_sha:
                errors.append(
                    f"fixture hash mismatch for {candidate}: "
                    f"manifest={expected_sha} actual={actual_sha}"
                )

    if warnings:
        for w in warnings:
            sys.stderr.write(f"[manifest WARNING] {w}\n")
    if errors:
        raise RuntimeError("Manifest validation failed:\n  - " + "\n  - ".join(errors))
    return manifest
