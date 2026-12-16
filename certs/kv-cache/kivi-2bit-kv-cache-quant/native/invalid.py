"""Require clean rejection of malformed streams by the sanitised reader."""

from pathlib import Path
import struct
import subprocess
import tempfile

BUILD = Path(__file__).resolve().parents[1] / 'build'


def cases(stream):
    count, t, d, g = struct.unpack_from('<4I', stream)
    bad_count, bad_block = 'invalid block count', 'invalid block 0'
    for size in (0, 4, 16, 20, 8192):
        yield stream[:size], bad_count if size < 4 else bad_block
    yield stream[:-1], f'invalid block {count - 1}'
    yield stream + b'\0', 'malformed block stream'

    # Word indices of the first weight and the four metadata arrays.
    w = 4 + d
    kz = w + t
    ks = kz + d * ((t + g - 1) // g)
    vz = ks + (ks - kz)
    vs = vz + t * ((d + g - 1) // g)
    first_weight, = struct.unpack_from('<i', stream, w * 4)
    for index, value in ((0, 1), (1, 129), (2, 0), (3, 129), (3, 0),
                         (4, 128), (w, 65537), (w, first_weight ^ 1),
                         (kz, 4097), (ks, 4097), (vz, -4097), (vs, -1)):
        bad = bytearray(stream)
        struct.pack_into('<i', bad, index * 4, value)
        yield bad, bad_count if index == 0 else bad_block


def main():
    stream = (BUILD / 'blocks.bin').read_bytes()
    with tempfile.TemporaryDirectory(dir=BUILD) as directory:
        path = Path(directory) / 'invalid.bin'
        for number, (data, message) in enumerate(cases(stream), 1):
            path.write_bytes(data)
            result = subprocess.run([BUILD / 'san-runner', 'verify', path],
                                    capture_output=True, text=True, timeout=30)
            if (result.returncode, result.stdout, result.stderr) != (1, '', message + '\n'):
                raise RuntimeError(f'wrong rejection for case {number}: {result}')
    print(f'sanitised reader rejected {number} malformed streams')


if __name__ == '__main__':
    main()
