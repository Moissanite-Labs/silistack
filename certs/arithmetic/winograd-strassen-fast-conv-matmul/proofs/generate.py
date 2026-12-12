"""Rebuild the three certificates and their digest manifest."""

from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec import ROOT, manifest, serialise
import rounding
import strassen
import winograd


def render():
    return {module.__name__: serialise(module.generate())
            for module in (winograd, strassen, rounding)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "regenerated")
    dest = parser.parse_args().output
    files = render()
    (dest / "certificates").mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        (dest / "certificates" / (name + ".json")).write_bytes(raw)
    (dest / "SHA256SUMS").write_bytes(manifest(files))
    print("Generated", len(files), "exact certificates")


if __name__ == "__main__":
    main()
