#!/usr/bin/env python3
"""File entry point, including when the interpreter is in isolated mode."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flashkv.cli import main

if __name__ == "__main__":
    sys.exit(main())
