"""Shared CLI & environment-variable path resolution for UniDuplex paper experiments.

All experiment scripts read paths strictly from CLI flags or ``OMNIRUA_*`` /
``UNIDUPLEX_*`` environment variables with zero hardcoded user/cluster directories:

  - ``OMNIRUA_ROOT``         : Workspace root containing ``ckpts/``, ``data/``, ``evals/``
  - ``OMNIRUA_CKPT_9B``      : Path to UniDuplex-9B v3b checkpoint directory
  - ``OMNIRUA_CKPT_27B``     : Path to UniDuplex-27B v3b checkpoint directory
  - ``OMNIRUA_AUDIO_TOWER``  : Path to standalone 648M Qwen3-Omni audio tower directory
  - ``OMNIRUA_DATA_DIR``     : Path to evaluation datasets directory
  - ``OMNIRUA_OUT_DIR``      : Output directory for JSON artifacts (default: ``./experiments/results``)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_ROOT = Path(os.environ.get("OMNIRUA_ROOT", "./uniduplex_workspace"))


def default_root() -> Path:
    return Path(os.environ.get("OMNIRUA_ROOT", str(DEFAULT_ROOT)))


def default_ckpt(size: str) -> Path:
    sz = size.lower()
    env_key = f"OMNIRUA_CKPT_{sz.upper()}"
    if os.environ.get(env_key):
        return Path(os.environ[env_key])
    return default_root() / "ckpts" / f"p3b_audio_{sz}_stage01_bilingual_v3b"


def default_audio_tower() -> Path:
    if os.environ.get("OMNIRUA_AUDIO_TOWER"):
        return Path(os.environ["OMNIRUA_AUDIO_TOWER"])
    if os.environ.get("UNIDUPLEX_AUDIO_TOWER_DIR"):
        return Path(os.environ["UNIDUPLEX_AUDIO_TOWER_DIR"])
    return default_root() / "ckpts" / "qwen3_omni_audio_tower_only"


def default_data_dir() -> Path:
    if os.environ.get("OMNIRUA_DATA_DIR"):
        return Path(os.environ["OMNIRUA_DATA_DIR"])
    return default_root() / "data"


def default_out_dir() -> Path:
    if os.environ.get("OMNIRUA_OUT_DIR"):
        return Path(os.environ["OMNIRUA_OUT_DIR"])
    return default_root() / "evals"


def build_exp_parser(description: str) -> argparse.ArgumentParser:
    """Create a standard ArgumentParser for reproducible UniDuplex paper scripts."""
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Workspace root containing ckpts/, data/, and evals/ (or set OMNIRUA_ROOT).",
    )
    parser.add_argument(
        "--ckpt-9b",
        type=Path,
        default=None,
        help="UniDuplex-9B v3b checkpoint directory (or set OMNIRUA_CKPT_9B).",
    )
    parser.add_argument(
        "--ckpt-27b",
        type=Path,
        default=None,
        help="UniDuplex-27B v3b checkpoint directory (or set OMNIRUA_CKPT_27B).",
    )
    parser.add_argument(
        "--audio-tower",
        type=Path,
        default=None,
        help="Standalone 648M Qwen3-Omni audio tower directory (or set OMNIRUA_AUDIO_TOWER).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Evaluation datasets directory (or set OMNIRUA_DATA_DIR).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for JSON results (or set OMNIRUA_OUT_DIR).",
    )
    return parser


def bootstrap_experiment_cli(doc: str | None, *, is_main: bool) -> None:
    """Parse shared ``--root`` / ``--ckpt-*`` / ``--help`` flags before heavy GPU/dist imports.

    Strips recognized optional flags into ``OMNIRUA_*`` environment variables and preserves
    any remaining positional arguments in ``sys.argv`` for full compatibility with ``torchrun``.
    """
    if not is_main:
        return
    parser = build_exp_parser((doc or "UniDuplex paper experiment script.").strip())
    args, remaining = parser.parse_known_args(sys.argv[1:])
    env_map = {
        "OMNIRUA_ROOT": args.root,
        "OMNIRUA_CKPT_9B": args.ckpt_9b,
        "OMNIRUA_CKPT_27B": args.ckpt_27b,
        "OMNIRUA_AUDIO_TOWER": args.audio_tower,
        "OMNIRUA_DATA_DIR": args.data_dir,
        "OMNIRUA_OUT_DIR": args.output_dir,
    }
    for key, val in env_map.items():
        if val is not None:
            os.environ[key] = str(val)
    sys.argv = [sys.argv[0], *remaining]
