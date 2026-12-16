"""Compile each faulty kernel and demand an explicit mismatch on the oracle stream."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "native"
BUILD = ROOT / "build"
OPT = BUILD / "opt"
PATHS = {
    "scalar": ("scalar", "-fno-tree-vectorize"),
    "avx2": ("AVX2", "-mavx2"),
    "avx512f": ("AVX-512F", "-mavx512f"),
}

# Isolate faults in the common header by rebuilding only the scalar object.
# Each fault has one site and a specific operation that must expose it.
FAULTS = {
    "common.h": [
        ("384, 448", "384, 447", "quantise"),
        ("52, 56, 60", "52, 56, 59", "quantise"),
        ("? 4 : 2", "? 3 : 2", "encode"),
        ("e < -127 ? -127", "e < -127 ? -126", "encode"),
        ("e > 127 ? 127", "e > 127 ? 126", "encode"),
        ("(a >> n) | ((a & ((1u << n) - 1)) != 0)", "(a >> n)", "encode"),
        ("a->scale == 255 ||", "a->scale == 255 &&", "NaN scale"),
        ("? 8 : 6", "? 8 : 7", "dot"),
    ],
    "scalar.c": [
        ("p[3] << 18", "p[3] << 17", "encode"),
        ("(6 * j)) & 63u", "(6 * j)) & 31u", "unpack"),
        ("? -a : a", "? a : a", "decode"),
        ("(mid & 1u)", "!(mid & 1u)", "quantise"),
        ("y >> (6*j)", "y >> (5*j)", "dot"),
    ],
    "avx2.c": [
        ("0x4001", "0x2001", "encode"),
        ("0x3f00", "0x1f00", "unpack"),
        ("1,8,-1,-8", "1,8,-1,-7", "decode"),
        ("(half, one), odd", "(half, odd), one", "quantise"),
        ("(x.odd, y.odd)", "(x.odd, y.even)", "dot"),
    ],
    "avx512f.c": [
        ("(pairs, 20)", "(pairs, 21)", "encode"),
        ("0,6,12,18,0,6,12,18,0,6,12,18,0,6,12,18",
         "0,6,12,17,0,6,12,18,0,6,12,18,0,6,12,18", "unpack"),
        ("codes, _mm512_set1_epi32(32)", "codes, _mm512_set1_epi32(16)", "decode"),
        ("(half, one), odd", "(half, odd), one", "quantise"),
        ("values(lut, y.hi)", "values(lut, y.lo)", "dot"),
    ],
}


def execute(program):
    with (BUILD / "vectors.dat").open("rb") as stream:
        return subprocess.run([program], stdin=stream, capture_output=True,
                              text=True, timeout=30)


def trial(work, filename, fault, kernel, compiler):
    before, after, operation = fault
    name, flag = PATHS[kernel]
    for file in ["common.h", kernel + ".c"]:
        source = (SOURCE / file).read_text(encoding="ascii")
        if file == filename:
            if source.count(before) != 1:
                raise ValueError(f"expected a unique site in {file} for {before}")
            source = source.replace(before, after)
        (work / file).write_text(source, encoding="ascii")
    executable = work / "mutant"
    objects = [OPT / (key + ".o") for key in PATHS if key != kernel]
    subprocess.run([*compiler, "-O3", flag, "-I", SOURCE, work / (kernel + ".c"),
                    OPT / "check.o", *objects, "-o", executable], check=True)
    result = execute(executable)
    if (result.returncode != 1 or not result.stderr.startswith(f"mismatch {name} ")
            or not result.stderr.endswith(f" {operation}\n")):
        raise RuntimeError(f"expected {operation} to catch {filename} {before!r}, got {result}")


def suite(compiler):
    baseline = execute(OPT / "check")
    baseline.check_returncode()
    count = skipped = 0
    with TemporaryDirectory(dir=BUILD) as work:
        for filename, faults in FAULTS.items():
            kernel = "scalar" if filename == "common.h" else Path(filename).stem
            if PATHS[kernel][0] not in baseline.stdout.split():
                skipped += len(faults)
                continue
            for fault in faults:
                trial(Path(work), filename, fault, kernel, compiler)
                count += 1
    print(f"Native mutations killed {count}/{count}, unsupported {skipped}")


if __name__ == "__main__":
    suite(sys.argv[1:] or ["cc"])
