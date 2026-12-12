"""End-to-end parity, exhaustive small partitions and boundary tests (Linux)."""
from fractions import Fraction as Q
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from subprocess import run, PIPE
import ast
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from usage import peak_kib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from verify import bounds, encode, online, rotary, validate

DATA = Path('data/certificates.txt')
PY = [sys.executable, '-I', '-B']
C = ['build/verify', 'build/verify-san']


def require(ok, name):
    if not ok:
        raise ValueError(name)


def execute(args):
    p = run(args, stdout=PIPE, stderr=PIPE)
    if p.returncode or p.stderr:
        raise ValueError(f'{args} exited {p.returncode} {p.stderr!r}')
    return p.stdout


def hygiene():
    for folder in ('python', 'tests', 'bench'):
        for path in Path(folder).glob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Assert) or (
                        isinstance(node, ast.Constant) and type(node.value) in (float, complex)):
                    raise ValueError(f'{path} forbidden syntax at {node.lineno}')


def partitions():
    count = 0
    for n in range(1, 9):
        scores = [Q(i*7 % 9, 23) for i in range(n)]
        weights = [Q(2**(s*23).numerator, 17) for s in scores]
        values = [(Q(1, 1+i), i-7) for i in range(n)]
        ref = tuple(sum(w*x for w, x in zip(weights, col))/sum(weights)
                    for col in zip(*values))
        for mask in range(1 << (n-1)):
            points = [0] + [i for i in range(1, n) if mask & (1 << (i-1))] + [n]
            blocks = tuple(r-l for l, r in zip(points, points[1:]))
            for direction in (False, True):
                require(online.online(scores, weights, values, blocks, right=direction) == ref,
                        'partition')
                count += 1
    return count


def api():
    # A common shift and arbitrary changes to future tokens have no visible effect.
    s = (Q(-17, 7), Q(-2, 3), 2, 10000)
    v = ((-1, 1), (2, -2), (3, -3), (0, 9))
    row = online.certify_exp(s, v, [1, 2], shift=Q(10, 13), last=2)
    require(row == online.certify_exp((*s[:3], -300), (*v[:3], (8, 2)), [3], last=2),
            'arbitrary exponential mask')
    (l, h), (l2, h2) = row[1]
    require(-1 < l < h < 3 and (l, h) == (-h2, -l2), 'signed output interval')
    require(online.certify_exp([2, 2], v[:2], [1, 1])[1][0] == (Q(1, 2),)*2, 'tie')
    require(online.bracket(1) == (Q(103, 280), Q(14833, 40320)), 'Taylor fractions')
    u = tuple(tuple(Q(3*int(i == j)-2, 3) for i in range(3)) for j in range(3))
    q, k = ((2, 1, -3),), ((1, 0, 0), (0, 1, 0))
    p = ((Q(2, 3), Q(1, 3)),)
    require(rotary.certify_gauge(q, k, k, p, u) == (((2, 1),), ((*p[0], 0),)), 'O(3)')
    require(rotary.multiple(1, -8192) == ((1, 0), (0, 1)), 'quarter-turn')
    result = bounds.certify([Q(19, 20), Q(1, 20)], [[0, 0], [3, -4]], [1], 3)
    require((result.error_inf, result.error_sq) == (Q(19, 5), Q(361, 16)), 'sink')
    failures = [
        (online.online, ([1], [0], [[0]], [1])),
        (online.online, ([1, 1], [1, 2], [[0], [1]], [2])),
        (online.online, ([1], [1], [[0]], [0])),
        (online.online, ([1], [1], [[0]], [])),
        (online.online, ([1, 2], [1, 2], [[0], [1, 2]], [2])),
        (online.certify_exp, ([1], [[0]], [2])),
        (online.bracket, (Q(101, 100),)),
        (online.bracket, (-1,)),
        (rotary.multiple, (1, 8193)),
        (rotary.certify_gauge, (q, k, k, p, (q[0],)*3)),
        (bounds.certify, ([1, 0], [[1], [3]], [1])),
        (bounds.certify, ([-1, 2], [[1], [3]], [1])),
        (bounds.certify, ([1], [[1]], [1])),
    ]
    for fn, args in failures:
        try:
            fn(*args)
        except ValueError:
            continue
        raise ValueError(f'accepted invalid input to {fn.__name__}')
    print(f'Python API valid=7 rejected={len(failures)}')


def boundary_stream():
    rows = []
    for kind in ('A', 'T'):
        n, d, last, shift = 64, 8, 62, Q(-9997, 60)
        s, w, v = [], [], []
        f = [n, d, last, *online._pack([shift])]
        for i in range(n):
            t = i % 2
            s.append((Q(9997, 60) if t else -10000) if kind == 'A' else Q(t - 1, 4))
            w.append(Q(2)**(12 if t else -12) * Q(119, 60))
            v.append(tuple((10000 if j % 2 else Q(-9997, 60)) for j in range(d)))
            f.extend(online._pack(s[-1:]))
            if kind == 'A':
                f.extend((12 if t else -12, 119, 60))
            f.extend(online._pack(v[-1]))
        f.extend(online._pack(online._claims(kind, s, w, v, last, shift, False)))
        rows.append(encode(kind, f))
    ev = bounds._record(0, (16,)*32, 128, (1 << 31),
                        *(((-256, 256)*8 if i else (0,)*16) for i in range(32)))
    rows.append(encode(ev[0], ev[1:]))
    for params in ((-3, 4, 8192, 0), (3, 4, 8192, 8192), (1, 2, 8192, 8191)):
        rows.append(encode('R', (*params, *rotary._claims(*params))))
    stream = b''.join(rows)
    path = Path('build/boundaries.txt')
    path.write_bytes(stream)
    ref = validate(BytesIO(stream), False).encode() + b'\n'
    for exe in C:
        require(execute([exe, '--records', path]) == ref, 'wire boundary parity')
    print(f'custom boundary records={len(rows)}')


def main():
    hygiene()
    api()
    print(f'exhaustive directed partitions={partitions()}')
    for exe in ['build/unit-san', 'build/kernel-test', 'build/kernel-test-san']:
        print(execute([exe]).decode().strip())
    print('backend', execute([C[0], '--backend']).decode().strip())
    corpus = DATA.read_bytes()
    require(execute([*PY, '-W', 'error', 'python/generate.py']) == corpus, 'regeneration')
    lines = corpus.splitlines(keepends=True)
    ref = sha256(b'attention-exact-certs/v1\n' + b''.join(b'ok '+x for x in lines))
    expected = ref.hexdigest().encode() + b'\n'
    modes = (('-B',), ('-O', '-B'), ('-B', '-W', 'error'), ('-O', '-B', '-W', 'error'))
    for flags in modes:
        cmd = [sys.executable, '-I', *flags]
        require(execute([*cmd, 'python/verify.py', DATA]) == expected, 'Python parity')
        print(' '.join(cmd[1:]), 'OK', flush=True)
    for exe in C:
        for flags in ([], ['--scalar']):
            require(execute([exe, *flags, DATA]) == expected, 'C parity')
            print(' '.join([exe, *flags]), 'OK', flush=True)
    print(f'{len(lines)} records SHA-256 {ref.hexdigest()}')
    boundary_stream()
    rss = peak_kib()
    print(f'check peak RSS {rss} KiB')
    require(rss < 250*1024, 'RSS budget')


if __name__ == '__main__':
    main()
