"""Materialize single-term deletions in private copies of both checkers.

Every variant gets a distinct body. No production hook or mutant number
enters either verifier. Group C functions to bound compiler memory.
"""

from hashlib import sha256
from pathlib import Path

from moe_certs import witness


def sites():
    for t in range(16):
        for e in range(8):
            yield (f"mass[{t},{e}]", "cert_build", "q->mass[e] += p;",
                   f"if (t != {t} || e != {e}) q->mass[e] += p;",
                   "row[e] for row in probs",
                   f"row[e] for t, row in enumerate(probs) if (t,e) != ({t},{e})")
    for t in range(16):
        yield (f"primal[{t}]", "cert_equilibrium", "primal += q->score[t][pick];",
               f"if (t != {t}) primal += q->score[t][pick];",
               'enumerate(w["assignment"]))', f'enumerate(w["assignment"]) if t != {t})')
    for t in range(16):
        yield (f"dual[{t}]", "cert_equilibrium", "dual += alpha;",
               f"if (t != {t}) dual += alpha;", 'a for a in w["alpha"]',
               f'a for t, a in enumerate(w["alpha"]) if t != {t}')
    for e in range(8):
        for r in range(2):
            yield (f"coverage[{e},{r}]", "cert_expert_choice", "++coverage[best];",
                   f"if (e != {e} || r != {r}) ++coverage[best];",
                   'for t in picks:\n        visits[t] += 1',
                   f'for i, t in enumerate(picks):\n        if i != {2*e+r}: visits[t] += 1')


def edit(text, old, new):
    if text.count(old) != 1 or old == new:
        raise RuntimeError(f"missing or ambiguous mutation site {old}")
    return text.replace(old, new)


def digest(s):
    return sha256(s.encode("ascii")).hexdigest()


def run(build, fields):
    if not witness.accepts(fields):
        raise RuntimeError("baseline rejected")
    src = Path(witness.__file__).read_text(encoding="utf-8")
    body = Path("csrc/certificates.inc").read_text(encoding="utf-8")
    entry = body[body.index("int moe_verify("):]
    header = []
    hashes = [set(), set()]
    table = ["id\tomission\tpython_source_sha256\tc_function_sha256"]
    for i, (name, fn, old_c, new_c, old_py, new_py) in enumerate(sites()):
        variant = edit(src, old_py, new_py)
        namespace = {"__package__": "moe_certs"}
        exec(compile(variant, f"<{name}>", "exec"), namespace)
        if namespace["_check"](fields) is not False:
            raise RuntimeError(f"surviving Python mutant {name}")

        # Each group includes the actual unmodified helper functions.
        # Replace exactly one call in a private copy of the entry point.
        start = body.index("static int " + fn + "(")
        original = body[start:body.index("\n}", start)+2]
        changed = edit(original, old_c, new_c)
        if i % 16 == 0:
            unit = build / f"group{i//16:02d}.c"
            unit.write_text(f'#define moe_verify control_{i}\n'
                            '#include "certificates.inc"\n#undef moe_verify\n')
        new_fn = f"altered_{i}"
        renamed = edit(changed, fn + "(", new_fn + "(")
        wrapper = edit(edit(entry, fn + "(", new_fn + "("),
                       "moe_verify(", f"mutant_{i}(")
        with unit.open("a") as f:
            f.write(renamed + "\n" + wrapper)
        header.append(f"int mutant_{i}(const int64_t *, size_t);")
        h1, h2 = digest(variant), digest(changed)
        hashes[0].add(h1)
        hashes[1].add(h2)
        table.append(f"{i}\t{name}\t{h1}\t{h2}")
    if [len(s) for s in hashes] != [176, 176]:
        raise RuntimeError("duplicate or missing mutants")
    names = ",\n".join(f"mutant_{i}" for i in range(len(header)))
    header.append("static int (*const variants[])(const int64_t *, size_t) = {\n"
                  + names + "\n};")
    (build / "variants.h").write_text("\n".join(header) + "\n")
    (build / "mutations.tsv").write_text("\n".join(table) + "\n")
    return len(header)-1
