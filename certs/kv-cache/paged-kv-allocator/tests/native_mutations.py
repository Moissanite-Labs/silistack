"""Compile exclusive edits to kv.c, then start a fresh verifier for each edit."""

from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


CSRC = Path(__file__).resolve().parents[1] / "csrc"


@dataclass(frozen=True)
class Edit:
    before: str
    after: str
    isa: int = 0
    copy: bool = False


def edits():
    # Wrong but in-bounds page, slot, head, buffer and output mappings.
    yield Edit("(size_t)table[b] * B", "b * B")
    yield Edit("start + o", "start")
    yield Edit("L - b * B < B ? L - b * B : B", "L - b * B < B ? 0 : B")
    yield Edit("(const byte *)q + h * D * width", "(const byte *)q")
    yield Edit("(const byte *)k + offset", "(const byte *)v + offset")
    yield Edit("(const byte *)v + offset", "(const byte *)k + offset")
    yield Edit("(b * B + o) * H + h", "(b * B + o) * H + (H - 1 - h)")
    for bits in (8, 16):
        for buf in ("k", "v"):
            ptr = f"((const int{bits}_t *){buf})"
            yield Edit(f"{ptr}[i]", f"{ptr}[n - 1 - i]")
    yield Edit("((const byte *)src)[i]", "((const byte *)src)[0]", copy=True)

    # Exercise each vector reduction, split-word multiply, accumulation and copy.
    for isa, width in ((1, 256), (2, 512)):
        op = f"_mm{width}"
        reduction = f"{op}_add_epi64(a, b)"
        yield Edit(reduction, reduction.replace("add", "sub"), isa)
        shift = f"{op}_slli_epi64(upper, 32)"
        yield Edit(shift, shift.replace("32)", "31)"), isa)
        yield Edit(f"{op}_mul_epi32(val, lo)", f"{op}_mul_epi32(val, hi)", isa)
        dst = "dst" if width == 256 else "out + i"
        update = f"{op}_add_epi64({op}_loadu_si{width}({dst}), inc)"
        yield Edit(update, update.replace("add", "sub"), isa)
        src = "(const __m256i_u *)(src + i)" if width == 256 else "src + i"
        yield Edit(f"{op}_loadu_si{width}({src})", f"{op}_setzero_si{width}()", isa, True)


def instrument(changes):
    source = (CSRC / "kv.c").read_text(encoding="utf-8")
    spans = []
    for number, edit in enumerate(changes, 1):
        if source.count(edit.before) != 1:
            raise RuntimeError(f"expected one source location for {edit.before}")
        start = source.index(edit.before)
        replacement = f"(active_edit == {number} ? ({edit.after}) : ({edit.before}))"
        spans.append((start, start + len(edit.before), replacement))

    # Patch original offsets from the end so no edit can match another edit.
    boundary = len(source)
    for start, end, replacement in sorted(spans, reverse=True):
        if end > boundary:
            raise RuntimeError("overlapping edits")
        source = source[:start] + replacement + source[end:]
        boundary = start

    return "int active_edit;\n" + source


DRIVER = """
extern int active_edit;
#define main verify
#include "check.c"
#undef main
int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    active_edit = atoi(argv[1]);
    return verify();
}
"""


def run():
    changes = list(edits())
    env = dict(os.environ, OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "variants.c"
        binary = source.with_suffix("")
        driver = source.with_name("driver.c")
        driver.write_text(DRIVER, encoding="utf-8")
        source.write_text(instrument(changes), encoding="utf-8")
        compiler = shlex.split(os.environ.get("CC", "cc"))
        subprocess.run([*compiler, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                        "-I", CSRC, source, driver, "-o", binary], check=True, env=env, timeout=60)

        def execute(number):
            return subprocess.run([binary, str(number)], capture_output=True, text=True,
                                  env=env, timeout=15, check=False)

        baseline = execute(0)
        if baseline.returncode:
            raise RuntimeError(f"unmodified verification failed: {baseline.stderr}")
        supported = {0}
        for isa, name in ((1, "avx2"), (2, "avx512f")):
            if f"{name}=1" in baseline.stdout:
                supported.add(isa)
            elif f"{name}=0" not in baseline.stdout:
                raise RuntimeError("missing feature report from native verifier")

        killed = 0
        for number, edit in enumerate(changes, 1):
            if edit.isa not in supported:
                continue
            result = execute(number)
            marker = ("!memcmp(dst + 3, src + 1, n)" if edit.copy
                      else f"mismatch: isa={edit.isa} ")
            if result.returncode != 1 or marker not in result.stderr:
                raise RuntimeError(f"expected a value mismatch for {edit}, got "
                                   f"status {result.returncode}: {result.stderr}")
            killed += 1
    print(f"native mutations killed={killed} skipped={len(changes) - killed}")
    return killed


if __name__ == "__main__":
    run()
