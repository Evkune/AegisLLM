#!/usr/bin/env python3
"""Download and verify AegisLLM production ONNX INT8 runtime artifacts."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from aegis.runtime.model_loader import DEFAULT_MODEL_BASE_URL, resolve_model_dir


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Download AegisLLM ONNX INT8 model artifacts.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/deberta_v3_small_aegis_v1"),
        help="Target directory for model artifacts.",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_MODEL_BASE_URL,
        help="Base URL hosting release assets.",
    )
    args = parser.parse_args()

    resolved = resolve_model_dir(
        model_dir=args.model_dir,
        cache_dir=args.model_dir,
        auto_download=True,
        base_url=args.base_url,
    )
    onnx_path = resolved / "model_int8_dynamic.onnx"
    tok_path = resolved / "tokenizer.json"
    if not onnx_path.is_file() or not tok_path.is_file():
        logging.error("Artifacts could not be downloaded into %s.", resolved)
        return 1

    logging.info("Model artifacts ready in %s", resolved)
    return 0


if __name__ == "__main__":
    sys.exit(main())
