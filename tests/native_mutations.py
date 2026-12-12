"""Compile one arithmetic fault per executable and check its first failing field."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def faults():
    # Indices follow enum output_field in kernels.h.
    yield "scalar", 0, "(y > LOW) + (y >= HIGH)", "(y > LOW) - (y >= HIGH)"
    yield "scalar", 1, "SPAN : y - LOW", "SPAN : y + LOW"
    yield "scalar", 3, "num * in->col[M]", "(num & UINT32_MAX) * in->col[M]"
    yield "scalar", 13, "8 * (32 - s)", "8 * (32 + s)"
    yield "scalar", 14, "(s - 1) * x * x", "(s + 1) * x * x"
    yield "scalar", 5, "cq * in->col[QX][i] - sq", "cq * in->col[QX][i] + sq"
    yield "scalar", 11, "rx * sx + ry * sy", "rx * sx - ry * sy"

    yield "avx2", 0, "_mm256_add_epi64(above, high)", "_mm256_sub_epi64(above, high)"
    yield "avx2", 1, "_mm256_sub_epi64(y, CONST4(LOW))", "_mm256_add_epi64(y, CONST4(LOW))"
    yield "avx512f", 0, "high, CONST8(2)", "high, CONST8(1)"
    yield "avx512f", 1, "_mm512_maskz_sub_epi64(above, y", "_mm512_maskz_add_epi64(above, y"
    for engine, op, const in (("avx2", "_mm256", "CONST4"), ("avx512f", "_mm512", "CONST8")):
        yield engine, 3, f"{op}_slli_epi64(hi, 32)", f"{op}_slli_epi64(hi, 31)"
        yield engine, 13, f"{op}_sub_epi64({const}(32), s)", f"{op}_add_epi64({const}(32), s)"
        yield engine, 14, f"delta, {op}_mul_epi32(ramp, ramp)", f"s, {op}_mul_epi32(ramp, ramp)"
        yield engine, 5, f"*rx = {op}_sub_epi64", f"*rx = {op}_add_epi64"
        yield engine, 11, f"DOT_NUM, {op}_add_epi64", f"DOT_NUM, {op}_sub_epi64"


def edit(source, old, new):
    if source.count(old) != 1 or old == new:
        raise ValueError(f"expected a single source edit at {old!r}")
    return source.replace(old, new)


def passed(result):
    match = re.match(r"native PASS engines=([a-z0-9,]+) dispatch=([a-z0-9]+) ", result.stdout)
    if result.returncode or result.stderr or not match:
        raise RuntimeError(f"native verification failed {result}")
    engines = match[1].split(",")
    ordered = [key for key in ("scalar", "avx2", "avx512f") if key in engines]
    if engines != ordered or engines[0] != "scalar" or engines[-1] != match[2]:
        raise RuntimeError(f"unexpected dispatch {result.stdout}")
    return engines


def main():
    if len(sys.argv) < 2:
        raise SystemExit("supply a compiler and its flags")
    source = Path("native/kernels.c").read_text(encoding="utf-8")
    compiler = [*sys.argv[1:], "-Inative", "-O2"]
    with TemporaryDirectory() as directory:
        work = Path(directory)
        verifier = work / "verify.o"
        subprocess.run([*compiler, "-c", "native/verify.c", "-o", verifier], check=True)

        def run(name, text):
            code, exe = work / f"{name}.c", work / name
            code.write_text(text, encoding="utf-8")
            subprocess.run([*compiler, code, verifier, "-o", exe], check=True)
            return subprocess.run([exe], capture_output=True, text=True, timeout=30)

        available = passed(run("control", source))
        cases = list(faults())
        active = [case for case in cases if case[0] in available]

        def test(case):
            engine, field, old, new = case
            result = run(f"{engine}-{field}", edit(source, old, new))
            pattern = rf"FAIL {engine} field={field} lane=(\d+) got=(-?\d+) expected=(-?\d+)\n"
            mismatch = re.fullmatch(pattern, result.stderr)
            if (result.returncode != 1 or not mismatch or int(mismatch[1]) >= 256
                    or int(mismatch[2]) == int(mismatch[3])):
                raise RuntimeError(f"incorrect diagnosis for {old!r} {result}")
            return 1

        # Only suppress features that the unmodified executable detected.
        def fallback(count):
            code = source
            for engine in available[count:]:
                code = edit(code, f'__builtin_cpu_supports("{engine}")', "0")
            if passed(run(f"fallback-{count}", code)) != available[:count]:
                raise RuntimeError("incorrect fallback dispatch")

        with ThreadPoolExecutor(max_workers=4) as pool:
            killed = sum(pool.map(test, active))
            list(pool.map(fallback, range(1, len(available))))
    print(f"native mutations PASS killed={killed}/{len(active)} "
          f"skipped={len(cases)-len(active)} fallbacks={len(available)-1}")


if __name__ == "__main__":
    main()
