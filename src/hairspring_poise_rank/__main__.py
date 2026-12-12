"""Module execution entry point for `python3 -m hairspring_poise_rank`."""

from __future__ import annotations

import sys
from typing import Sequence

from hairspring_poise_rank.cli import main as cli_main


def run_module(argv: Sequence[str] | None = None) -> int:
    """Invoke CLI main function with optional explicit argument sequence."""
    try:
        return cli_main(argv)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"runtime_error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run_module())
