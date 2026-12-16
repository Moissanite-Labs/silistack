"""Inject one fault at a time. Only explicit rejections count towards the score."""

import io
import json
import runpy
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = (
    ('F(max(xs) - z, 3)', 'F(max(xs) - z, 4)'),
    ('return 0\n', 'return 1\n'),
    ('/ step + F(1, 2)', '/ step + F(1, 3)'),
    ('min(3, max(0, y.numerator // y.denominator))', 'y.numerator // y.denominator'),
    ('radii.append(step / 2)', 'radii.append(step / 3)'),
    ('linear(mat, q)', 'linear(mat, alpha)'),
    ('xs.index(max(xs))', 'xs.index(min(xs))'),
    ('dot(alpha, transpose(radii)[1])', 'dot(q, transpose(radii)[1])'),
    ('rows(transpose(keys[:n]), g)', 'rows(transpose(keys[:n]), g + 1)'),
    ('rows(values[:n], g)', 'rows(values[:n], g + 1)'),
    ('+ keys[n:]', '+ keys[n:][::-1]'),
    ('v += values[n:]', 'v += values[n:][::-1]'),
    ('(d + 3) // 4', 'd // 4'),
    ('4 * d * ((n + g - 1) // g)', '4 * d * (n // g)'),
    ('2 * r * d', 'r * d'),
)
METADATA = (
    ('round(x / spacing)', 'int(x / spacing)'),
    ('round(x / spacing)', 'int(x / spacing + F(1, 2))'),
    ('significand * spacing', '(significand + 1) * spacing'),
    ('zr + 3 * sr - maximum', 'zr + 2 * sr - maximum'),
    ('quantise(probe, zr, sr)', 'quantise(probe, z, s)'),
)
BLOCKS = (
    ('3 * lo)', '2 * lo)'),
    ('6 * (x - lo)', '5 * (x - lo)'),
    ('+ span) //', '+ span - 1) //'),
    ('lanes[j + 1] << 2', 'lanes[j + 1] << 1'),
    ('zip(*ks)', 'ks'),
    ('x * y for', 'x + y for'),
    ('dot(weights, col)', 'dot(weights[::-1], col)'),
)
# First block field starts. The file header occupies four bytes.
OFFSETS = (0, 4, 8, 12, 16, 528, 784, 1808, 2832, 3856, 4880, 6928, 8976, 9232)


def reject(verifier, label, *args):
    try:
        verifier(*args)
    except ValueError:
        return
    raise RuntimeError(f'surviving mutation: {label}')


def source_faults(tmp, block_check, cache_check, metadata_check):
    killed = 0
    for script, changes in (('generate.py', CACHE), ('metadata.py', METADATA),
                            ('blocks.py', BLOCKS)):
        source = (ROOT / script).read_text(encoding='utf-8')
        for old, new in changes:
            if source.count(old) != 1:
                raise RuntimeError(f'expected one edit site: {script} {old}')
            altered = tmp / script
            altered.write_text(source.replace(old, new), encoding='utf-8')
            mod = runpy.run_path(str(altered))
            target = tmp / 'trial.json'
            if script == 'generate.py':
                target.write_text(json.dumps(mod['certificate'](), default=str), encoding='ascii')
                reject(cache_check, old, target)
            elif script == 'metadata.py':
                target.write_bytes(mod['generate']())
                reject(metadata_check, old, target)
            else:
                data = mod['block'](0, 64, 128, 32)
                reject(block_check, old, io.BytesIO(data), 0)
            killed += 1
    return killed


def fields(obj):
    """Visit each field of each record type, including the first nested trial."""
    if type(obj) is list:
        yield from fields(obj[0])
    elif type(obj) is dict:
        for name in obj:
            yield obj, name
            yield from fields(obj[name])


def json_faults(tmp, filename, verifier):
    path = ROOT / 'data' / filename
    verifier(path)
    data = json.loads(path.read_bytes())
    target = tmp / filename
    count = 0
    for record, name in fields(data):
        # Replace a single leaf, preserving its container and the other fields.
        owner, key = record, name
        while isinstance(owner[key], list):
            owner, key = owner[key], 0
        original = owner[key]
        if isinstance(original, dict):
            continue
        owner[key] = original + 1 if type(original) is int else '0' if original != '0' else '1'
        target.write_text(json.dumps(data), encoding='ascii')
        reject(verifier, name, target)
        owner[key] = original
        count += 1
    raw = path.read_text(encoding='ascii')
    first = next(iter(data))
    # Replace an actual integer code by true or a decimal with the same value.
    if filename == 'cache.json':
        data['geometry'][0]['probes'][0][1] = False
        boolean, decimal = 'false', '0.0'
    else:
        data['binary16']['overshoot']['stored_code'] = True
        boolean, decimal = 'true', '1.0'
    wrong_type = json.dumps(data)
    for changed in (raw[:-3], '{"extra":1,' + raw[1:], '{"' + first + '":0,' + raw[1:],
                    wrong_type, wrong_type.replace(boolean, decimal, 1)):
        target.write_text(changed, encoding='ascii')
        reject(verifier, 'format', target)
        count += 1
    return count


def packed_faults(tmp, verifier):
    data = bytearray((ROOT / 'build/blocks.bin').read_bytes())
    target = tmp / 'trial.bin'
    target.write_bytes(data)
    for offset in OFFSETS:
        with target.open('r+b') as stream:
            stream.seek(offset)
            stream.write(bytes([data[offset] ^ 1]))
        reject(verifier, f'byte {offset}', target)
        with target.open('r+b') as stream:
            stream.seek(offset)
            stream.write(data[offset:offset + 1])
    target.write_bytes(data[:5000])
    reject(verifier, 'truncated packed codes', target)
    return len(OFFSETS) + 1


def main():
    cache = runpy.run_path(str(ROOT / 'verify.py'))['verify']
    metadata = runpy.run_path(str(ROOT / 'verify_metadata.py'))['verify']
    packed = runpy.run_path(str(ROOT / 'verify_blocks.py'))
    with tempfile.TemporaryDirectory(dir=ROOT / 'build') as directory:
        tmp = Path(directory)
        with (ROOT / 'build/blocks.bin').open('rb') as source:
            source.seek(4)
            packed['verify_block'](source, 0)
        faults = source_faults(tmp, packed['verify_block'], cache, metadata)
        records = json_faults(tmp, 'cache.json', cache) + json_faults(tmp, 'metadata.json', metadata)
        streams = packed_faults(tmp, packed['verify'])
    total = faults + records + streams
    print(f'Python mutations killed {total}/{total} ({faults} source, {records} JSON, {streams} packed)')


if __name__ == '__main__':
    main()
