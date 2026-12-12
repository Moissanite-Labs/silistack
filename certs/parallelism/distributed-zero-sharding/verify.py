"""Verify the committed corpus without loading any generator or native code."""

from hashlib import sha256
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SUITES = ("collectives", "memory", "obstructions", "optimizer")


def reject_noninteger(token):
    raise ValueError(f"non-integer JSON number {token}")


def check_types(value):
    if isinstance(value, dict):
        for item in value.values():
            check_types(item)
    elif isinstance(value, list):
        for item in value:
            check_types(item)
    elif type(value) not in (int, str):
        raise ValueError("certificate scalars must be integers or strings")


def parse(blob):
    if not blob or not blob.endswith(b"\n"):
        raise ValueError("empty file or missing final newline")
    rows = []
    for line in blob[:-1].split(b"\n"):
        row = json.loads(line.decode("ascii"), parse_float=reject_noninteger,
                         parse_constant=reject_noninteger)
        check_types(row)
        encoded = json.dumps(row, separators=(",", ":"), sort_keys=True).encode("ascii")
        if type(row) is not dict or encoded != line:
            raise ValueError("noncanonical JSON object or duplicate key")
        rows.append(row)
    return rows


def authenticate(files, manifest):
    expected = []
    for name in sorted(files):
        digest = sha256(files[name]).hexdigest()
        expected.append(f"{digest}  data/{name}.jsonl\n")
    if "".join(expected).encode("ascii") != manifest:
        raise ValueError("manifest mismatch")


def integrity_tests(files, manifest):
    damaged = dict(files)
    damaged["collectives"] = files["collectives"][:-1]
    cases = [(authenticate, (damaged, manifest)), (authenticate, (files, manifest[1:]))]
    for bad in (b"", b"{}", b'{"a":1,"a":1}\n', b'{"a":true}\n', b'{"a":0.1}\n',
                b'{"a":NaN}\n', b'{"a":null}\n', b"[]\n", b"{}\r\n"):
        cases.append((parse, (bad,)))
    for fn, args in cases:
        try:
            fn(*args)
        except ValueError:
            continue
        raise ValueError("accepted integrity fault")
    return len(cases)


def main():
    paths = {name: DATA / (name + ".jsonl") for name in SUITES}
    sums = ROOT / "SHA256SUMS"
    if (set(DATA.iterdir()) != set(paths.values()) or DATA.is_symlink()
            or any(p.is_symlink() or not p.is_file() for p in (*paths.values(), sums))):
        raise ValueError("dataset inventory mismatch")
    files = {name: p.read_bytes() for name, p in paths.items()}
    manifest = sums.read_bytes()
    authenticate(files, manifest)
    mutations = integrity_tests(files, manifest)
    print(f"integrity PASS mutations_killed={mutations}")
    total = 0
    for name in SUITES:
        rows = parse(files[name])
        checker = runpy.run_path(str(ROOT / "certs" / (name + ".py")))
        killed = checker["verify"](rows)
        if type(killed) is not int or killed <= 0:
            raise ValueError(f"no mutation coverage for {name}")
        print(f"{name} PASS rows={len(rows)} mutations_killed={killed}")
        total += len(rows)
        mutations += killed
    print(f"python PASS rows={total} mutations_killed={mutations}")


if __name__ == "__main__":
    main()
