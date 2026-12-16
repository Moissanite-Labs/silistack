"""Regenerate in memory by default. Use --write to replace the reference files."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proofs.corpus import DOMAINS, SUMS, manifest, parse, path, serialise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    options = parser.parse_args()
    blobs = {}
    for name, domain in DOMAINS.items():
        records = domain.generate()
        blob = serialise(records)
        domain.verify(parse(blob))
        blobs[name] = blob
    output = {path(key): blob for key, blob in blobs.items()}
    output[SUMS] = manifest(blobs)
    for file, expected in output.items():
        if options.write:
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(expected)
        elif file.read_bytes() != expected:
            raise ValueError(f"regeneration differs in {file.name}")
    print("Wrote certificates and manifest" if options.write
          else "Regeneration matches all certificate bytes and SHA256SUMS")


if __name__ == "__main__":
    main()
