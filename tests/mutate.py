"""Exercise every transcript field, then corrupt complete files on disk."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
checker = runpy.run_path(str(ROOT / "verify.py"))


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()


def reject(action, label):
    try:
        action()
    except ValueError:
        return
    raise RuntimeError(f"undetected mutation - {label}")


def probe(table, stream, name, t, validate, kind=None):
    original = json.loads(next(stream))

    def parse_and_test(obj):
        streams = {table: iter([encoded(obj)])}
        row = checker["record"](streams, table, name, t, kind)
        validate(row)
        return row

    reference = parse_and_test(original)
    for key, value in original.items():
        if key == "t":
            replacement = t + 1
        elif key in ("name", "kind"):
            replacement = "invalid"
        elif value is None:
            replacement = "0"
        else:
            replacement = str(Fraction(value) + Fraction(1, 97))
        changed = {**original, key: replacement}
        reject(lambda: parse_and_test(changed), (table, name, t, kind, key))
    return reference, len(original)


def field_faults():
    streams = checker["read_tables"](DATA)
    count = 0
    for name, length in checker["SCHEDULES"]:
        prev_c, prev_var = Fraction(1), Fraction(0)
        history = []
        for t in range(1, length + 1):
            def test_step(row):
                checker["check_step"](row, name, t, length, prev_c, prev_var, history.copy())

            step, n = probe("schedules", streams["schedules"], name, t, test_step)
            count += n
            history.append((step["a"], step["beta"]))
            for kind in checker["CASES"]:
                def test_ddim(row):
                    checker["check_ddim"](row, kind, step, prev_c, prev_var)

                _, n = probe("ddim", streams["ddim"], name, t, test_ddim, kind)
                count += n
            _, n = probe("bayes", streams["bayes"], name, t,
                         lambda row: checker["check_bayes"](row, step, t))
            count += n
            prev_c, prev_var = step["c"], step["var"]
    return count


def file_faults(dest):
    blobs = {p.name: p.read_bytes() for p in sorted(DATA.glob("*.jsonl"))}
    for key, data in blobs.items():
        (dest / key).write_bytes(data)
    manifest = dest / "SHA256SUMS"
    manifest.write_bytes((DATA / manifest.name).read_bytes())
    verify = lambda: checker["verify"](dest)
    verify()
    manifest.write_bytes(manifest.read_bytes()[:-1])
    reject(verify, "manifest truncation")
    manifest.write_bytes((DATA / manifest.name).read_bytes())
    extra = dest / "extra.jsonl"
    extra.touch()
    reject(verify, "unexpected table")
    extra.unlink()
    target = dest / "schedules.jsonl"
    target.unlink()
    reject(verify, "missing table")
    data = blobs[target.name]
    target.write_bytes(data.replace(b"1/9", b"2/9", 1))
    reject(verify, "stale digest")

    # Give each attacker a *valid* manifest for their modified bytes.
    first, second, rest = data.split(b"\n", 2)
    row = json.loads(first)
    variants = {
        "algebra": encoded({**row, "pvar": "1/97"}) + second + b"\n" + rest,
        "missing field": encoded({k: v for k, v in row.items() if k != "a"}) + second + b"\n" + rest,
        "extra field": encoded({**row, "extra": "1"}) + second + b"\n" + rest,
        "boolean step": data.replace(b'"t":1', b'"t":true', 1),
        "numeric fraction": data.replace(b'"p0":"1"', b'"p0":1', 1),
        "equivalent fraction": data.replace(b'"1/9"', b'"2/18"', 1),
        "duplicate key": b'{"t":1,' + data[1:],
        "order": second + b"\n" + first + b"\n" + rest,
        "truncation": data.rsplit(b"\n", 2)[0] + b"\n",
        "trailing row": data + first + b"\n",
        "newline": data[:-1],
    }
    for label, payload in variants.items():
        target.write_bytes(payload)
        contents = "".join(f"{sha256((dest/k).read_bytes()).hexdigest()}  {k}\n" for k in blobs)
        manifest.write_text(contents, encoding="ascii")
        reject(verify, label)
    return 4 + len(variants)


if __name__ == "__main__":
    fields = field_faults()
    with TemporaryDirectory() as temporary:
        files = file_faults(Path(temporary))
    print(f"PASS rejected field_mutations={fields} file_mutations={files}")
