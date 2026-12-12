"""Require specific diagnostic failures from single-fault source variants."""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
PYTHON = [sys.executable, "-I", "-B", "-W", "error"]
# Each fault must compile, run and fail the intended proof obligation.
PRODUCER = (
    ('"margin": win - lose', '"margin": win - lose + shift', "partition cancellation"),
    ('"gradient": (beta, -beta)', '"gradient": (beta, beta)', "margin differential"),
    ('Q(1, 2) if win == lose', 'Q(1) if win == lose', "tie gradient"),
    ("grpo_sq = None", "grpo_sq = [Q(0)] * g", "0/0 must be marked singular"),
    ("a / cap for a in centered", "a / n for a, n in zip(centered, lengths)",
     "constant normalization"),
    ("min(r * advantage, clip(r) * advantage)", "max(r * advantage, clip(r) * advantage)", "hinge penalty"),
    ("objective < raw", "objective <= raw", "strict mask"),
    ("ratio - 1 - hi", "ratio - 1 + hi", "estimator bounds"),
    ("round(x / unit)", "int(x / unit + Q(1, 2))", "lower midpoint"),
)
KERNELS = (
    ("g * rewards[i] - sum", "g * rewards[i] + sum", "conserved(actual, n, g)"),
    ("raw < cap ? raw : cap", "raw > cap ? raw : cap", "equal_bits(actual, expected, n)"),
    ("mask[i] = cap < raw", "mask[i] = cap <= raw", "equal_bits(mask, expected_mask, n)"),
)


def inject(source, target, before, after):
    text = source.read_text(encoding="utf-8")
    if text.count(before) != 1:
        raise RuntimeError(f"mutation location is ambiguous or missing ({before})")
    target.write_text(text.replace(before, after), encoding="utf-8")


def expect_failure(command, reason):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 1 or reason not in result.stderr:
        raise RuntimeError(f"expected rejection for {reason}\n{result.stdout}{result.stderr}")


def main():
    build = ROOT / ".build"
    with TemporaryDirectory(dir=build) as tmp:
        test = Path(tmp)
        shutil.copyfile(ROOT / "verify.py", test / "verify.py")
        for before, after, reason in PRODUCER:
            inject(ROOT / "generate.py", test / "generate.py", before, after)
            # Regenerate a valid digest for every faulty dataset.
            subprocess.run([*PYTHON, test / "generate.py", test / "data"], check=True)
            expect_failure([*PYTHON, test / "verify.py"], f"failed ({reason})")
        for before, after, reason in KERNELS:
            inject(ROOT / "native/kernels.c", test / "kernels.c", before, after)
            subprocess.run([*sys.argv[1:], "-I", ROOT / "native", ROOT / "native/verify.c",
                            test / "kernels.c", "-o", test / "verify"], check=True)
            expect_failure([test / "verify", build / "fixtures"], f"({reason})")
    print(f"source mutations rejected python={len(PRODUCER)} c={len(KERNELS)}")


if __name__ == "__main__":
    main()
