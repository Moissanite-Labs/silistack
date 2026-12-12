#!/usr/bin/env python3
"""Isolated entry point for local test discovery."""
import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    for folder in ("flashkv", "scripts", "tests", "."):
        for path in (ROOT / folder).glob("*.py"):
            if any(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(path.read_bytes()))):
                raise RuntimeError(f"removable assertion in {path.name}")
    cases = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    if not cases.countTestCases():
        raise RuntimeError("empty suite")
    result = unittest.TextTestRunner(verbosity=0).run(cases)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(f"{result.testsRun} tests, {len(result.skipped)} skipped")
