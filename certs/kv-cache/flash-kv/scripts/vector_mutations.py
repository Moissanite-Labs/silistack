"""Compile one vector mutant selector per build and test single-site edits."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flashkv import native as k

# Replace whole intrinsics when they take an immediate operand.
EDITS = (
    ("attention", "_mm512_set1_ps(a)", "_mm512_set1_ps(1.0f)"),
    ("attention", "_mm512_mul_ps(w, _mm512_loadu_ps(p + 32))",
     "_mm512_mul_ps(w, _mm512_loadu_ps(p + 16))"),
    ("attention", "_mm512_mul_ps(beta, s3)", "_mm512_mul_ps(alpha, s3)"),
    ("fwht", "_mm512_permute_ps(v, 0xb1)", "_mm512_permute_ps(v, 0x4e)"),
    ("fwht", "0xf0f0", "0x0f0f"),
    ("fwht", "_mm512_sub_ps(u, v)", "_mm512_sub_ps(v, u)"),
    ("pack", "_mm512_cmp_ps_mask(residual, _mm512_set1_ps(0.5f), _CMP_GE_OQ)",
     "_mm512_cmp_ps_mask(residual, _mm512_set1_ps(0.5f), _CMP_GT_OQ)"),
    ("pack", "_mm512_mask_sub_epi32(_mm512_add_epi32(limit, z), neg, limit, z)",
     "_mm512_mask_add_epi32(_mm512_add_epi32(limit, z), neg, limit, z)"),
    ("pack", "_mm_set1_epi16(bits == 2 ? 0x0401 : 0x1001)",
     "_mm_set1_epi16(bits == 2 ? 0x0104 : 0x1001)"),
    ("dot", "_mm512_maskz_set1_epi32(0xff00, 1)", "_mm512_maskz_set1_epi32(0x00ff, 1)"),
    ("dot", "_mm512_sub_epi32(fields, limit)", "_mm512_add_epi32(fields, limit)"),
    ("dot", "_mm512_add_ps(p, q)", "_mm512_sub_ps(p, q)"),
)

# Selector zero leaves every operation intact. Internal callers pass only
# decimal indices 1..len(EDITS) after the "edit=" prefix.
WRAPPER = """
#define main driver_main
#include "driver.c"
#undef main
int main(int argc, char **argv)
{
    if (argc == 2 && !strncmp(argv[1], "edit=", 5)) {
        kv_edit = atoi(argv[1] + 5);
        argv[1] = "auto";
    }
    return driver_main(argc, argv);
}
"""


def instrument():
    source = (ROOT / "csrc/flash_kv_avx512.c").read_text()
    for i, (_, old, new) in enumerate(EDITS, 1):
        k.require(source.count(old) == 1 and old != new, ("ambiguous edit", i))
        source = source.replace(old, f"(kv_edit == {i} ? ({new}) : ({old}))")
    return "static int kv_edit;\n" + source + WRAPPER


def exercise(program, cases):
    k.require(k.dispatch(program) == "avx512f", "vector dispatch unavailable")
    baseline = []
    for family, _, request, check in cases:
        scalar = k.execute(program, "scalar", request)
        vector = k.execute(program, "auto", request)
        k.require(scalar == vector and check(vector), ("baseline", family))
        baseline.append(scalar)
    signatures = []
    for i, (target, _, _) in enumerate(EDITS, 1):
        outputs = []
        rejected = False
        for (family, _, request, check), expected in zip(cases, baseline):
            if family != target:
                continue
            reply = k.execute(program, f"edit={i}", request)
            k.require(len(reply) == len(expected), ("malformed reply", i))
            if reply != expected and not check(reply):
                rejected = True
            outputs.append(reply)
        k.require(rejected, ("surviving edit", i, target))
        signatures.append((target, tuple(outputs)))
    k.require(len(set(signatures)) == len(EDITS), "indistinguishable edits")
    return signatures


def run():
    from scripts.mutate import probes

    if k.cpu_avx512() is not True:
        return {"skipped": "avx512f not confirmed by /proc/cpuinfo"}
    cases = list(probes())
    flags = ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
             "-fno-tree-vectorize", "-I", ROOT / "csrc"]
    modes = {"optimized": ["-O3"],
             "sanitized": ["-O1", "-fsanitize=address,undefined", "-no-pie",
                           "-fno-omit-frame-pointer", "-fno-sanitize-recover=all"]}
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "vector.c"
        program = Path(directory) / "run"
        source.write_text(instrument())
        results = {}
        for mode, options in modes.items():
            subprocess.run(flags + options + [source, "-o", program, "-lm"], check=True)
            results[mode] = exercise(program, cases)
    k.require(results["optimized"] == results["sanitized"], "build-dependent outputs")
    labels = "\n".join(" | ".join(edit) for edit in EDITS)
    return {"killed": {mode: len(out) for mode, out in results.items()},
            "distinct": len(EDITS), "families": Counter(e[0] for e in EDITS),
            "edits_sha256": sha256(labels.encode()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
