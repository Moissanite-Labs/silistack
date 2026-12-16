"""First-order proof mutations. Run from the root of the checkout."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory


ORACLE = (
    ("w * norm2(p,", "(1 - w) * norm2(p,"),
    ("product /= probability", "product *= probability"),
    ("rel += weight", "rel -= weight"),
    ("res += weight", "res -= weight"),
    ("s + v - 2 * root", "s + v + 2 * root"),
    ("confidence - correct", "confidence + correct"),
    ("10**7", "10**6"),
    ("126 << 23", "125 << 23"),
    ("epsilon / 3", "epsilon / 2"),
    ("soft = norm2(forecast, target)", "soft = norm2(forecast, reference)"),
    ("accuracy = F(4, 5)", "accuracy = F(1, 2)"),
    ("power // t", "power * t"),
    ("pairs, correct = [[2, 1], [4, 1]], [1, 0]", "pairs, correct = [[2, 1], [4, 1]], [0, 1]"),
    ("lam * x + (1 - lam) * y", "lam * x + lam * y"),
    ("[-1, -1], [0, 1]", "[-1, -1], [0, 0]"),
)

CHECKER = (
    ("risk = 1 + norm(p)", "risk = 1 - norm(p)"),
    ("likelihood(q) / likelihood(p)", "likelihood(p) / likelihood(q)"),
    ("error -= min(abs(x)", "error += min(abs(x)"),
    ("bound = 2 * (spread - radius)", "bound = 2 * (spread + radius)"),
    ("rounded = F(2**23 +", "rounded = F(2**23 -"),
    ("shift = displacement - 6", "shift = displacement + 6"),
    ("t == 1", "t == 2"),
    ("mixed = (1 - 2 * weight", "mixed = (1 + 2 * weight"),
)


def reject(check, text, name):
    try:
        check(text)
    except (ValueError, TypeError, KeyError, ArithmeticError):
        return
    raise RuntimeError(f"surviving mutation: {name}")


def change(source, before, after, dest):
    if source.count(before) != 1:
        raise RuntimeError(f"ambiguous mutation: {before}")
    dest.write_text(source.replace(before, after), encoding="utf-8")


def sources(check, original, dest):
    oracle = Path("oracle.py").read_text(encoding="utf-8")
    checker = Path("verify.py").read_text(encoding="utf-8")
    for before, after in ORACLE:
        change(oracle, before, after, dest)
        stream = StringIO()
        try:
            with redirect_stdout(stream):
                runpy.run_path(str(dest), run_name="__main__")
        except ValueError:  # the generator's own mathematical checks
            continue
        text = stream.getvalue()
        json.loads(text)  # a broken generator is not a mathematical rejection
        reject(check, text, before)
    for before, after in CHECKER:
        change(checker, before, after, dest)
        mutant = runpy.run_path(str(dest))["check"]
        reject(mutant, original, before)


def leaves(node):
    if isinstance(node, (dict, list)):
        for key in node if isinstance(node, dict) else range(len(node)):
            if isinstance(node[key], (dict, list)):
                yield from leaves(node[key])
            else:
                yield node, key


def main():
    original = Path("certs/proofs.json").read_text(encoding="utf-8")
    check = runpy.run_path("verify.py")["check"]
    check(original)
    with TemporaryDirectory() as temp:
        sources(check, original, Path(temp) / "mutant.py")
    data = json.loads(original)
    count = 0
    for parent, key in leaves(data):
        value = parent[key]
        if type(value) is int:
            parent[key] = value + 1
        else:
            numerator, _, denominator = value.partition("/")
            parent[key] = str(int(numerator) + int(denominator or "1"))
            if denominator:
                parent[key] += "/" + denominator
        reject(check, json.dumps(data), key)
        parent[key] = value
        count += 1
    malformed = [
        "", "null", "[]", original[:-3], '{"edge":null,' + original[1:],
        '{"extra":0,' + original[1:], original.replace('"bin": 2', '"bin": true', 1),
        original.replace('"3/4"', '"6/8"', 1), original.replace('"3/4"', '0.75', 1),
        original.replace('"81/83"', '"1/0"'), original.replace('"81/83"', '"-1/83"'),
        original.replace('"81/83"', '"84/83"'), original.replace('"81/83"', 'NaN'),
        original.replace('"T": 1', '"T": 0', 1), original.replace('"T": 1', '"T": true', 1),
        original.replace('"epsilon": "3/5"', '"epsilon": "6/5"'),
        original.replace('"lambda": "1/2"', '"lambda": "-1/2"'),
        json.dumps({k: v for k, v in data.items() if k != "edge"}),
    ]
    for i, text in enumerate(malformed):
        reject(check, text, f"malformed {i}")
    total = len(ORACLE) + len(CHECKER)
    print(f"Python source {total}/{total}, proof leaves {count}/{count} killed, "
          f"invalid proofs {len(malformed)}/{len(malformed)} rejected")


if __name__ == "__main__":
    main()
