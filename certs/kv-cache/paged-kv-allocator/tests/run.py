"""Deterministic aggregate entry point for all Python verification modes."""

from pathlib import Path
import sys
import unittest

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS), str(TESTS.parent / "src")]
import adversarial
import records
from test_native import PATHS, library


def main():
    tests = unittest.TestLoader().discover(str(TESTS))
    result = unittest.TestResult()
    tests.run(result)
    if not result.testsRun or not result.wasSuccessful() or result.skipped:
        for test, reason in result.errors + result.failures + result.skipped:
            print(test, reason, file=sys.stderr)
        raise SystemExit(1)
    lib = library()
    active = [name for i, name in enumerate(PATHS) if lib.kv_supported(i)]
    print(f"unit tests={result.testsRun}, native paths={','.join(active)}")
    cases = list(records.expected())
    with records.DEFAULT.open("rb") as stream:
        print(f"verified records={records.verify(stream, cases)}")
    adversarial.run(cases)


if __name__ == "__main__":
    main()
