"""Isolated driver. Only this file handles paths, options and serialisation."""

import hashlib
import json
import struct
import sys
from runpy import run_path


def columns(rows, width, height):
    table = list(rows)
    if len(table) != height or any(len(row) != width for row in table):
        raise ValueError("unexpected table shape")
    pack = struct.Struct(f"<{height}I").pack
    return b"".join(pack(*column) for column in zip(*table))


def words(row):
    return struct.pack(f"<{len(row)}I", *row)


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def file(path, expected, write):
    if write:
        with open(path, "wb") as stream:
            stream.write(expected)
    else:
        with open(path, "rb") as stream:
            if stream.read() != expected:
                raise ValueError(f"{path} differs from exact regeneration")


def run(args):
    if args not in ([], ["--write"], ["--emit"]):
        raise ValueError("usage: verify.py [--write | --emit]")
    write = args == ["--write"]
    # Absolute interpreter isolation disables implicit imports from the
    # working directory. The three generators have no project imports.
    proof = run_path("proofs.py")
    precision = run_path("precision.py")
    tables = run_path("tables.py")
    invalid = proof["invalid_cases"]()
    documents = {}
    for name, generator in (("merging", proof), ("rounding", precision)):
        path = f"certificates/{name}.json"
        documents[path] = encode(generator["certify"]())
        file(path, documents[path], write)

    traces = list(proof["cascade_rows"]())
    if len(traces) != 256:
        raise ValueError("cascade count")
    sections = [
        ("reversal", words(precision["precision_rows"]()[0])),
        ("cascades", words([len(traces)]) + b"".join(map(words, traces))),
        ("scores", columns(precision["score_rows"](4099), 8, 4099)),
        ("matching", columns(tables["rows"](65551), 44, 65551)),
    ]
    binary = b"TOMEv1\r\n" + b"".join(data for _, data in sections)
    description = {
        "format": "TOMEv1", "byte_count": len(binary),
        "sha256": hashlib.sha256(binary).hexdigest(),
        "sections": [{"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                     for name, data in sections],
        "cascades": len(traces), "score_rows": 4099, "matching_rows": 65551,
        "invalid_rejected": invalid,
    }
    path = "certificates/tables.json"
    documents[path] = encode(description)
    file(path, documents[path], write)
    manifest = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                       for name, data in sorted(documents.items()))
    file("SHA256SUMS", manifest.encode("ascii"), write)
    if args == ["--emit"]:
        file("build/corpus.bin", binary, True)
    action = "written" if write else "verified"
    print(f"Exact certificates {action}, invalid cases rejected={invalid}, "
          f"corpus SHA-256={description['sha256']}")


if __name__ == "__main__":
    run(sys.argv[1:])
