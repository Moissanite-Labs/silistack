"""Stable test summary under isolated interpreter modes."""

import sys
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
suite = unittest.defaultTestLoader.discover(str(root / "tests"))
result = unittest.TestResult()
suite.run(result)
if not result.wasSuccessful() or result.skipped or not result.testsRun:
    for test, detail in result.errors + result.failures + result.skipped:
        print(test, detail, file=sys.stderr)
    raise SystemExit("test failure, skip or empty suite")
print(f"python_tests={result.testsRun} failures=0")
