"""Attack each record and the framing of the complete file in both verifiers."""

from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from certs.stream import DATA, NATIVE, check_file, generate


def corruptions(data):
    rows = data.splitlines(keepends=True)
    offset = 0
    for index, row in enumerate(rows):
        # Change one numerical field per row, keeping valid canonical syntax.
        fields = row.split()
        column = 1 + (7*index + 3) % (len(fields)-1)
        value = int(fields[column])
        fields[column] = str(value + (1 if index%2 else -1)).encode("ascii")
        end = offset + len(row)
        yield f"row {index} field {column}", data[:offset] + b" ".join(fields) + b"\n" + data[end:]
        offset = end

    for index in (0, 17, len(rows)//2, len(rows)-2):
        prefix = b"".join(rows[:index])
        suffix = b"".join(rows[index+1:])
        row = rows[index]
        yield "delete", prefix + suffix
        yield "duplicate", prefix + row + row + suffix
        yield "transpose", prefix + rows[index+1] + row + b"".join(rows[index+2:])
        yield "leading zero", prefix + b"0" + row + suffix
        yield "explicit plus", prefix + b"+" + row + suffix
        yield "double space", prefix + row.replace(b" ", b"  ", 1) + suffix
        yield "extra field", prefix + row[:-1] + b" 0\n" + suffix
        yield "negative final field", prefix + row.rsplit(b" ", 1)[0] + b" -1\n" + suffix
        yield "embedded zero", prefix + row[:-1] + b"\0\n" + suffix
        yield "overlong", prefix + b"9"*10000 + row + suffix
        yield "tab", prefix + row.replace(b" ", b"\t", 1) + suffix
        yield "non-ASCII", prefix + b"\xff" + row + suffix
        yield "carriage return", prefix + row[:-1] + b"\r\n" + suffix
    for attack in (b"", data[:1], data[:-1], data + b"\n", data + b"\x00", data + data):
        yield "framing", attack


def main():
    expected = generate()
    check_file(DATA, expected)
    subprocess.run([NATIVE, DATA], check=True, stdout=subprocess.DEVNULL)
    rejected = 0
    seen = set()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adversarial.txt"
        for label, corrupt in corruptions(expected):
            digest = sha256(corrupt).digest()
            if corrupt == expected or digest in seen:
                raise ArithmeticError(f"duplicate or ineffective corruption {label}")
            seen.add(digest)
            path.write_bytes(corrupt)
            try:
                check_file(path, expected)
            except ValueError:
                pass
            else:
                raise ArithmeticError(f"Python accepted {label} at case {rejected}")
            result = subprocess.run([NATIVE, path], capture_output=True, check=False)
            if result.returncode != 1 or not result.stderr.startswith(b"record "):
                raise ArithmeticError(f"unexpected C response to {label} at case {rejected}")
            rejected += 1
    if rejected < 500:
        raise ArithmeticError("insufficient adversarial coverage")
    print(f"Corruptions rejected in both implementations {rejected}/{rejected}")


if __name__ == "__main__":
    main()
