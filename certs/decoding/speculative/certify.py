"""Run from an isolated interpreter without installing the package."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from speculative_certs.cli import main

    raise SystemExit(main())
