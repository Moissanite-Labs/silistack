"""Source mutations of the native vector scan, including the scalar tail."""

import json
import subprocess
import tempfile
from pathlib import Path

CSRC = Path(__file__).resolve().parents[1] / "csrc"
MODES = {
    "optimized": ["-O3"],
    "sanitized": ["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                  "-fno-omit-frame-pointer", "-no-pie"],
}
EDITS = (
    ("max", "min_epu32", "max_epu32"),
    ("signed", "min_epu32", "min_epi32"),
    ("wrong_side", "sub_epi32(x, a)", "sub_epi32(y, a)"),
    ("unclamped", "sub_epi32(x, a)", "sub_epi32(x, y)"),
    ("target_mass", "add_epi32(sums, a)", "add_epi32(sums, x)"),
    ("forget_mass", "_mm512_add_epi32(sums, a)", "a"),
    *((f"shift_{16-i}", f"alignr_epi32(v, zero, {i})", f"alignr_epi32(v, zero, {i-1})")
      for i in (15, 14, 12, 8)),
    ("wrong_lane", "set1_epi32(15)", "set1_epi32(14)"),
    ("forget_carry", "add_epi32(carry, _mm512_", "add_epi32(zero, _mm512_"),
    ("local_only", "_mm512_add_epi32(carry, v)", "v"),
    ("store_input", "si512(res + i, v)", "si512(res + i, x)"),
    ("short_reduction", "j < 16", "j < 15"),
    ("tail_offset", "(uint32_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(carry))", "accepted"),
    ("tail_max", "p[i] < q[i]", "p[i] > q[i]"),
    ("tail_prefix", "prefix += res[i]", "prefix += a"),
    ("tail_forget", "accepted += a", "accepted = a"),
    ("tail_exclusive", "cdf[i] = prefix", "cdf[i] = prefix - res[i]"),
)

# Send every overlap, residual and CDF to the parent process. The verifier
# must reject every mutant on at least one input and accept both controls.
HARNESS = r"""
#include <stdio.h>
#include <string.h>
#include "fixture.h"

typedef uint32_t (*kernel)(const uint32_t *, const uint32_t *, size_t,
                           uint32_t *, uint32_t *);

static int probe(kernel f)
{
    int bad = 0;
    uint32_t p[82], q[82], r[82], c[82];
    for (size_t n = 1; n <= 82; ++n) {
        uint32_t d = fill_pair(p, q, n);
        if (n == 82) {
            memset(p, 0, sizeof p);
            memset(q, 0, sizeof q);
            p[0] = q[31] = d = UINT32_MAX;
        }
        uint32_t a = f(p, q, n, r, c);
        bad |= !sc_verify(p, q, n, d, r, c, a);
        if (fwrite(&a, sizeof a, 1, stdout) != 1 ||
            fwrite(r, sizeof *r, n, stdout) != n ||
            fwrite(c, sizeof *c, n, stdout) != n)
            return -1;
    }
    return bad;
}

int main(void)
{
    if (!sc_has_avx512())
        return 2;
    kernel scans[] = {sc_scalar, sc_avx512, MUTANTS};
    for (size_t j = 0; j < sizeof scans / sizeof *scans; ++j) {
        if (probe(scans[j]) != (j >= 2)) {
            fprintf(stderr, "unexpected verifier outcome at batch index %zu\n", j);
            return 1;
        }
    }
    return fflush(stdout) != 0;
}
"""


def generate(batch):
    code = (CSRC / "speculative_avx512.c").read_text(encoding="utf-8")
    start = code.index('__attribute__((target("avx512f")))')
    body = code[start:code.index("\n#else", start)]
    parts = ['#include "speculative_avx512.c"']
    names = []
    for tag, old, new in batch:
        if body.count(old) != 1:
            raise ValueError(f"ambiguous mutation site for {tag}")
        name = "mut_" + tag
        parts.append(body.replace(old, new).replace("vector_scan", name))
        names.append(name)
    parts.append(HARNESS.replace("MUTANTS", ", ".join(names)))
    return "\n".join(parts)


def execute(command):
    result = subprocess.run(command, capture_output=True, timeout=60)
    if result.returncode or result.stderr:
        message = result.stderr.decode(errors="replace")
        raise RuntimeError(f"{command} returned {result.returncode}\n{message}")
    return result.stdout


def run():
    cpu = Path("/proc/cpuinfo")
    if not cpu.exists() or "avx512f" not in cpu.read_text().split():
        return {"skipped": "avx512f unavailable"}
    outputs = set()
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path(tmp, "mutants.c"), Path(tmp, "probe")
        for i in range(0, len(EDITS), 10):
            batch = EDITS[i:i+10]
            src.write_text(generate(batch), encoding="utf-8")
            control = None
            for flags in MODES.values():
                execute(["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", *flags,
                         "-I", CSRC, src, "-o", exe])
                data = execute([exe])
                if control is not None and data != control:
                    raise RuntimeError(f"build disagreement in batch {i}")
                control = data
            size = 4 * sum(1 + 2*n for n in range(1, 83))
            if len(control) != (len(batch) + 2) * size or control[:size] != control[size:2*size]:
                raise RuntimeError(f"bad baseline in batch {i}")
            for j, (tag, _, _) in enumerate(batch, 2):
                output = control[j*size:(j+1)*size]
                if output == control[:size] or output in outputs:
                    raise RuntimeError(f"surviving or duplicate behavior for {tag}")
                outputs.add(output)
    return {"distinct": len(outputs), **{mode: len(outputs) for mode in MODES}}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
