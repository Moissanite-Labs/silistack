"""Paired single-site source edits. The same semantic change is made in both languages."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = (ROOT / "csrc/flash_kv_avx512.c").read_text()
PY = (ROOT / "flashkv/portable.py").read_text()


def variants():
    edits = []

    def site(kernel, function, expr, changes):
        # A spelling pair is (Python, C). One string means identical spelling.
        def pair(item):
            return (item, item) if isinstance(item, str) else item

        def change(text, start, end, old, new):
            left = text.index(start)
            right = text.find(end, left + len(start))
            if right == -1:
                right = len(text)
            if text.count(old, left, right) != 1 or new == old:
                raise ValueError((start, old, new))
            return text[:left] + text[left:right].replace(old, new) + text[right:]

        p0, c0 = pair(expr)
        for item in changes:
            p1, c1 = pair(item)
            py = change(PY, "def " + kernel + "(", "\n\ndef ", p0, p1)
            c = change(C, "void " + function + "(", "\n}", c0, c1)
            edits.append((kernel, p0, p1, py, c))

    def att(expr, *changes):
        site("attention", "kv_attention", expr, changes)

    def merge(expr, *changes):
        site("attention", "merge_scalar", expr, changes)

    def pack(expr, *changes):
        site("pack", "pack_scalar", expr, changes)

    def dot(expr, *changes):
        site("dot", "dot_scalar", expr, changes)

    att("scores[first + i] - local_max",
        "local_max - scores[first + i]", "scores[first + i] + local_max",
        "scores[first + i]", "scores[first] - local_max", "scores[i] - local_max",
        "scores[first + i] - m", "(scores[first + i] - local_max) / 2.0",
        "2 * (scores[first + i] - local_max)")
    att(("m - pivot", "m - next"), ("pivot - m", "next - m"),
        "m - local_max", ("m + pivot", "m + next"), "0", "-m",
        ("(m - pivot) / 2.0", "(m - next) / 2.0"))
    att(("local_max - pivot", "local_max - next"),
        ("pivot - local_max", "next - local_max"), "local_max - m",
        ("local_max + pivot", "local_max + next"), "0", "-local_max",
        ("(local_max - pivot) / 2.0", "(local_max - next) / 2.0"))
    att(("m = pivot", "m = next"), "m = local_max", "m = scores[first]", "m = 0")
    att(("item / mass", "out[j] /= mass"),
        ("item * mass", "out[j] *= mass"), ("item - mass", "out[j] -= mass"),
        ("item / (1 + mass)", "out[j] /= (1 + mass)"))

    # Same rescaling error, introduced separately in the mass and the moment.
    for apply, x, y in ((att, "mass", "local_mass"), (merge, "out[j]", "local[j]")):
        changes = [f"a * {x} - b * {y}", f"b * {x} + a * {y}",
                   f"a + {x} + b * {y}", f"a * {x} + b + {y}",
                   f"a * {x} + b - {y}", f"a * a * {x} + b * {y}",
                   f"a * {x} + b * b * {y}"]
        if apply is att:
            changes.extend([f"{x} + b * {y}", f"a * {x} + {y}",
                            f"a * {x} + a * {y}", f"b * {x} + b * {y}", f"{x} + {y}"])
        apply(f"a * {x} + b * {y}", *changes)
    merge("weights[i] * v[i * d + j]", "weights[i] + v[i * d + j]",
          "weights[i] - v[i * d + j]", "weights[0] * v[i * d + j]",
          "weights[count - 1 - i] * v[i * d + j]", "weights[i] * v[j]",
          "weights[i] * v[i * d]", "weights[i] * v[i * d + d - 1 - j]",
          "weights[i] * v[(count - 1 - i) * d + j]", "weights[i] * weights[i] * v[i * d + j]",
          "weights[i] * v[i * d + (j ^ 1)]")

    for sign, opposite in (("+", "-"), ("-", "+")):
        site("fwht", "fwht_scalar", f"u {sign} v",
             [f"u {opposite} v", f"-u {sign} v", f"u {sign} u",
              "u", "v", "-v", f"u {sign} 2 * v", f"2 * u {sign} v",
              f"(u {sign} v) / 2.0"])
    for size in (1, 2, 4, 8, 16, 32, 64):
        site("fwht", "fwht_scalar", "x[j] = u + v",
             [(f"x[j] = u if span == {size} else u + v",
               f"x[j] = span == {size} ? u : u + v")])
        site("fwht", "fwht_scalar", "x[j + span] = u - v",
             [(f"x[j + span] = v if span == {size} else u - v",
               f"x[j + span] = span == {size} ? v : u - v")])

    pack(("peak / limit", "group_scale(peak, limit)"),
         ("peak * limit", "group_scale(peak * limit, 1)"), ("peak", "group_scale(peak, 1)"),
         ("peak / (limit + 1)", "group_scale(peak, limit + 1)"),
         ("peak / (2 * limit)", "group_scale(peak, 2 * limit)"))
    pack(("_away(keys[j] / scale)", "(int)roundf(keys[j] / scale)"),
         ("int(keys[j] / scale)", "(int)(keys[j] / scale)"),
         ("floor(keys[j] / scale)", "(int)floorf(keys[j] / scale)"),
         ("-floor(-keys[j] / scale)", "(int)ceilf(keys[j] / scale)"))
    pack("keys[j] / scale", "keys[j] * scale", "keys[j] + scale",
         "-keys[j] / scale", "keys[31 - j] / scale", "keys[0] / scale",
         "keys[j ^ 1] / scale", "keys[j ^ 16] / scale")
    pack("(z + limit) << shift", "(limit - z) << shift", "(z + limit) >> shift",
         "(z + limit) << (8 - bits - shift)", "(z + limit) << (shift ^ bits)",
         "(z + limit + 1) << shift", ("(z + limit) << (shift // 2)", "(z + limit) << (shift / 2)"))
    pack("shift = (j * bits) % 8", "shift = j % 8", "shift = (j * bits) % 4",
         "shift = ((j + 1) * bits) % 8", "shift = (j * bits) % 16")

    dot("((j * bits) % 8)", "(j % 8)", "((j * bits) % 4)", "((j * bits) % 16)",
        "((j * bits + bits) % 8)", "(8 - bits - (j * bits) % 8)")
    dot("(field & mask) - limit", "(field & mask) + limit", "limit - (field & mask)",
        "(field | mask) - limit", "(field ^ mask) - limit", "(field & mask) - limit * bits",
        "(field & mask) - (limit + 1)", "(field & (mask >> 1)) - limit")
    dot("query[base + j]", "query[j]", "query[base]", "query[base + 31 - j]",
        "query[base + (j ^ 1)]", "query[base + (j ^ 16)]")
    dot(("query[base + j] * level", "query[base + j] * (float)level"),
        "query[base + j] + level", "query[base + j] - level", "level - query[base + j]")
    dot("p[j] += p[j + gap]", "p[j] -= p[j + gap]", "p[j] = p[j + gap]",
        "p[j] += p[gap]", "p[j] += p[j]", "p[j] += p[j + gap - 1]")
    dot(("total += p[0] * scales[offset // 32]", "sum += p[0] * *scales++"),
        ("total -= p[0] * scales[offset // 32]", "sum -= p[0] * *scales++"),
        ("total = p[0] * scales[offset // 32]", "sum = p[0] * *scales++"),
        ("total += p[0] + scales[offset // 32]", "sum += p[0] + *scales++"),
        ("total += p[1] * scales[offset // 32]", "sum += p[1] * *scales++"))
    return edits
