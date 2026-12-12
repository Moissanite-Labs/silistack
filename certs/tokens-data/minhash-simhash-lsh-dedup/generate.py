"""Rebuild every certificate in memory. Only --write updates the reference files."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent


def generate():
    files = {}
    for domain in ("banding", "geometry", "minhash"):
        module = runpy.run_path(str(ROOT / "proofs" / (domain + ".py")))
        data = module["generate"]()
        text = json.dumps(data, allow_nan=False, indent=2, sort_keys=True)
        files[f"certificates/{domain}.json"] = (text + "\n").encode("ascii")
    manifest = "".join(f"{sha256(raw).hexdigest()}  {path}\n" for path, raw in files.items())
    files["SHA256SUMS"] = manifest.encode("ascii")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the checked-in certificates")
    args = parser.parse_args()
    files = generate()
    for name, raw in files.items():
        target = ROOT / name
        if args.write:
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(raw)
        elif target.read_bytes() != raw:
            raise SystemExit(f"regeneration differs for {name}")
    print("Wrote certificates and SHA256SUMS" if args.write
          else "Regenerated certificates and SHA256SUMS match byte for byte")


if __name__ == "__main__":
    main()
