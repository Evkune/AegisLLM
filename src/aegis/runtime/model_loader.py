from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger("aegis.model_loader")

DEFAULT_MODEL_BASE_URL = "https://github.com/Evkune/AegisLLM/releases/download/v1.0.0-model"
_CHUNK_SIZE = 1024 * 1024


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _read_metadata(model_dir: Path) -> dict[str, Any]:
    meta_path = model_dir / "model_metadata.json"
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _has_model_files(directory: Path, primary_file: str) -> bool:
    return (directory / primary_file).is_file() and (directory / "tokenizer.json").is_file()


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".aegis_write_probe"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _download_file(url: str, dest: Path, expected_sha256: str | None, timeout_s: float) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.part")
    req = urllib.request.Request(url, headers={"User-Agent": "AegisLLM-Runtime/1.0"})
    digest = hashlib.sha256()
    downloaded = 0

    logger.info("Downloading %s -> %s", url, dest)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_path.open("wb") as out:
            while chunk := resp.read(_CHUNK_SIZE):
                out.write(chunk)
                digest.update(chunk)
                downloaded += len(chunk)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    actual_sha = digest.hexdigest()
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}"
        )

    tmp_path.replace(dest)
    logger.info(
        "Verified %s (%.1f MiB, sha256=%s...)",
        dest.name,
        downloaded / (1024 * 1024),
        actual_sha[:12],
    )


def resolve_model_dir(
    model_dir: Path,
    cache_dir: Path | None = None,
    auto_download: bool = False,
    base_url: str | None = None,
    timeout_s: float = 180.0,
) -> Path:
    """
    Resolves a directory containing the ONNX INT8 model and Rust tokenizer.

    Lookup order:
      1. `model_dir` directly (fast offline path when weights exist locally).
      2. `cache_dir` (persistent volume/user cache populated from a prior download).
      3. Automatic verified HTTPS download from `base_url` (GitHub Release) into
         `cache_dir` (or `model_dir` if writable) when `auto_download=True`.
    """
    model_dir = Path(model_dir)
    meta = _read_metadata(model_dir)
    primary_file = str(meta.get("primary_onnx_file", "model_int8_dynamic.onnx"))

    if _has_model_files(model_dir, primary_file):
        return model_dir

    resolved_cache = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(os.environ.get("AEGIS_MODEL_CACHE_DIR", str(Path.home() / ".cache" / "aegisllm")))
        / model_dir.name
    )

    if _has_model_files(resolved_cache, primary_file):
        src_meta = model_dir / "model_metadata.json"
        dst_meta = resolved_cache / "model_metadata.json"
        if src_meta.is_file() and not dst_meta.is_file():
            try:
                shutil.copy2(src_meta, dst_meta)
            except OSError:
                pass
        return resolved_cache

    if not auto_download:
        return model_dir

    artifacts_meta = meta.get("artifacts", {}) if isinstance(meta.get("artifacts"), dict) else {}
    resolved_base_url = (
        base_url
        or os.environ.get("AEGIS_MODEL_BASE_URL")
        or str(artifacts_meta.get("download_base_url", DEFAULT_MODEL_BASE_URL))
    ).rstrip("/")

    files_meta = artifacts_meta.get("files", {}) if isinstance(artifacts_meta.get("files"), dict) else {}
    target_dir = model_dir if _is_writable_dir(model_dir) else resolved_cache
    target_dir.mkdir(parents=True, exist_ok=True)

    src_meta = model_dir / "model_metadata.json"
    dst_meta = target_dir / "model_metadata.json"
    if src_meta.is_file() and src_meta.resolve() != dst_meta.resolve() and not dst_meta.is_file():
        shutil.copy2(src_meta, dst_meta)

    required_files = [primary_file, "tokenizer.json"]
    if not dst_meta.is_file():
        required_files.append("model_metadata.json")

    for filename in required_files:
        dest = target_dir / filename
        entry = files_meta.get(filename, {}) if isinstance(files_meta.get(filename), dict) else {}
        expected_sha = str(entry["sha256"]) if "sha256" in entry else None

        if dest.is_file():
            if expected_sha is None or compute_sha256(dest).lower() == expected_sha.lower():
                continue
            logger.warning("Existing %s failed checksum; re-downloading.", dest)
            dest.unlink(missing_ok=True)

        file_url = f"{resolved_base_url}/{filename}"
        try:
            _download_file(file_url, dest, expected_sha256=expected_sha, timeout_s=timeout_s)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            logger.warning("Auto-download failed for %s: %s", file_url, exc)
            return model_dir

    return target_dir
