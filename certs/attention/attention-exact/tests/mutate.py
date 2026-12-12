"""Test malformed certificates and compile single-fault verifier variants."""
from hashlib import sha256
from pathlib import Path
from shutil import copytree
from subprocess import run, PIPE
from tempfile import TemporaryDirectory
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from usage import peak_kib

PY = [sys.executable, '-I', '-O', '-B', '-W', 'error']
CC = ['gcc', '-std=c11', '-O1', '-Wall', '-Wextra', '-Werror', '-Ic',
      '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
      '-fno-omit-frame-pointer', '-no-pie']
PROBES = [[*PY, 'python/verify.py'], ['build/verify'], ['build/verify-san']]
LINES = Path('data/certificates.txt').read_bytes().splitlines(keepends=True)


def row(prefix):
    return next(x for x in LINES if x.startswith(prefix.encode() + b' '))


def edit(line, *edits):
    tag, *parts = line.split()
    for index, x in edits:
        parts[index] = str(x).encode()
    return b' '.join([tag, *parts]) + b'\n'


A, T, X, R = map(row, ('A 2', 'T 2', 'X 2', 'R 1 2'))
K, E, S = map(row, ('K 256 64', 'E 1', 'E 3'))
UNREDUCED = edit(A, (3, -4), (4, 6))
BAD_K = edit(K, (-1, 123456))
BAD_X = edit(X, (-1, -19999))


def malformed():
    # Pass individual records with --records so a pinned digest cannot kill them.
    return {
        'empty': b'', 'tag': b'Z' + A[1:], 'empty field': A[:2] + b' ' + A[2:],
        'no newline': A[:-1], 'crlf': A[:-1] + b'\r\n', 'nul': A[:-1] + b'\0\n',
        'trailing data': A + b' ', 'tab': A.replace(b' ', b'\t', 1),
        'huge token': b'A ' + b'1'*46000 + b'\n', 'extra fields': b'A' + b' 1'*2049 + b'\n',
        'leading zero': edit(A, (0, '02')), 'negative zero': edit(A, (2, '-0')),
        'plus': edit(A, (0, '+2')), 'too large': edit(A, (0, 1<<63)),
        'too small': edit(A, (0, -(1<<63)-1)), 'int64 min': edit(A, (0, -(1<<63))),
        'int64 max': edit(A, (1, (1<<63)-1)), 'last': edit(A, (2, 2)),
        'noncanonical rational': UNREDUCED, 'zero divisor': edit(A, (6, 0)),
        'exponent': edit(A, (7, 13)), 'negative weight': edit(A, (8, -13)),
        'reverse order': edit(A, (7, 11)), 'wrong sum': edit(A, (-8, -5368)),
        'causal leak': edit(A, (-4, -5367), (-3, 2573)),
        'Taylor lower': edit(T, (17, 4333960)), 'Taylor upper': edit(T, (19, 138687480)),
        'Taylor range': edit(T, (11, 5)), 'interval output': edit(T, (-2, -3)),
        'extreme missing': edit(X, (1, -9999)), 'dyadic bound': BAD_X,
        'formal coefficient': edit(X, (6, 2)), 'R domain': edit(R, (3, 8193)),
        'circle': edit(R, (4, 4)), 'relative': edit(R, (6, 0)),
        'bias': edit(R, (7, 1)), 'head': edit(R, (-1, 0)),
        'negative mass': edit(E, (6, -3)), 'simplex': edit(E, (3, 12)),
        'empty mask': edit(E, (5, 0)), 'mask range': edit(E, (5, 16)),
        'no kept mass': edit(row('E 0 3 1'), (5, 1)), 'eviction bound': edit(E, (-8, 0)),
        'squared error': edit(E, (-10, 99)), 'diameter': edit(E, (-2, 0)),
        'sink value': edit(S, (8, 1)), 'sink error': edit(S, (-12, 20)),
        'shape': edit(K, (0, 255)), 'kernel widths': edit(K, (1, 128)),
        'maximum': edit(K, (2, 15)), 'normalizer': edit(K, (3, 0)), 'lane': BAD_K,
    }


def faults(avx):
    # A failing guard can either reject a valid control or let a bad record through.
    py = [
        ('online', 'if j <= last)', 'if j <= last + 1)', A),
        ('online', 'wa / w, wb / w', 'Q(1), wb / w', A),
        ('online', 'k = g + (m - top)', 'k = g - (m - top)', X),
        ('online', 'lower = total - term', 'lower = total + term', T),
        ('rotary', '((c, -s), (s, c))', '((c, s), (s, c))', R),
        ('rotary', 'keys[i//2], values[i//2]', 'keys[i%2], values[i%2]', R),
        ('bounds', 'error_inf <= bound_inf', 'error_inf > bound_inf', E),
        ('bounds', 'ratio = eps / (1 - eps)', 'ratio = eps', E),
        ('bounds', 'x != (1 - p[0]) * y', 'x != p[0] * y', S),
        ('kernel', 'total >> shift', 'total << shift', K),
        ('online', '(q.numerator, q.denominator) != (a, b)', 'q != Q(a, b)', UNREDUCED),
        ('online', 'tuple(_extreme(s, v, True)) != fields[1+2*n:]',
         'tuple(_extreme(s, v, True))[:-1] != fields[1+2*n:-1]', BAD_X),
    ]
    c = [
        ('online', 'if (j <= last)', 'if (j <= last+1)', A),
        ('online', 'left = divq(x->gauge,w)', 'left = rat(1,1)', A),
        ('online', 'gap[j] += next-m', 'gap[j] -= next-m', X),
        ('online', 'l = taylor(g,7)', 'l = taylor(g,5)', T),
        ('rotary', '(Matrix){c, neg(s, p), s, c}', '(Matrix){c, s, s, c}', R),
        ('rotary', 'transform(k[h/2][j]', 'transform(k[h%2][j]', R),
        ('bounds', '!within(error, bound)', 'within(error, bound)', E),
        ('bounds', 'ratio = rat(den - retained, retained)', 'ratio = rat(den - retained, den)', E),
        ('bounds', 'mul(sub(one, eps), pruned[j])', 'mul(eps, pruned[j])', S),
        ('kernel', 'scaled + partial[j]', 'scaled - partial[j]', K),
        ('online', 'return claim(p,*x);', 'return true;', UNREDUCED),
        ('online', ' || f[pos+4]!=-gap', '', BAD_X),
    ]
    if avx:
        c.append(('kernel', '_mm512_add_epi64(a, lo)', '_mm512_sub_epi64(a, lo)', K))
    return py, c


def verdict(cmd, path, data, corpus=False):
    path.write_bytes(data)
    flags = [] if corpus else ['--records']
    p = run([*cmd, *flags, path], stdout=PIPE, stderr=PIPE)
    if p.returncode == 1 and not p.stdout and p.stderr.startswith(b'rejected: ') and (
            p.stderr.count(b'\n') == 1):
        return False
    transcript = b''.join(b'ok ' + x for x in data.splitlines(keepends=True))
    expected = sha256(b'attention-exact-certs/v1\n' + transcript).hexdigest()
    if p.returncode == 0 and not p.stderr and p.stdout == expected.encode() + b'\n':
        return True
    raise ValueError(f'unclean exit {cmd} {p.returncode} {p.stderr!r}')


def mutate(path, before, after, target):
    original = path.read_text()
    if original.count(before) != 1:
        raise ValueError(f'mutation site changed {path} {before}')
    target.write_text(original.replace(before, after))


def audit(tmp):
    path = tmp / 'probe'
    avx = run(['build/verify', '--backend'], check=True, stdout=PIPE).stdout == b'avx512f\n'
    records = malformed()
    for name, data in records.items():
        for cmd in PROBES:
            if verdict(cmd, path, data):
                raise ValueError(f'surviving record {name} {cmd}')
    print(f'records {len(records)}/{len(records)} killed by each of three verifiers', flush=True)

    py, c = faults(avx)
    for data in {case[-1] for case in py+c}:
        valid = data in LINES
        for cmd in PROBES:
            if verdict(cmd, path, data) != valid:
                raise ValueError(f'incorrect baseline {cmd}')

    copytree('python', tmp/'py')
    for module, before, after, data in py:
        src = Path('python') / (module+'.py')
        mutant = tmp / 'py' / src.name
        mutate(src, before, after, mutant)
        if verdict([*PY, tmp/'py/verify.py'], path, data) == (data in LINES):
            raise ValueError(f'surviving Python mutant {before}')
        mutant.write_bytes(src.read_bytes())
    print(f'Python source {len(py)}/{len(py)} killed', flush=True)

    # Compile unaltered objects once. Each executable links one new translation unit.
    objs = {}
    for src in sorted(Path('c').glob('*.c')):
        objs[src.stem] = tmp/(src.stem+'.o')
        run([*CC, '-c', src, '-o', objs[src.stem]], check=True)
    for module, before, after, data in c:
        mutant = tmp / (module+'.c')
        mutate(Path('c') / mutant.name, before, after, mutant)
        others = [obj for name, obj in objs.items() if name != module]
        run([*CC, mutant, *others, '-o', tmp/'verify'], check=True)
        if verdict([tmp/'verify'], path, data) == (data in LINES):
            raise ValueError(f'surviving C mutant {before}')
    print(f'C source {len(c)}/{len(c)} killed (ASan+UBSan)', flush=True)
    # Separate coverage test. All component records are individually valid.
    duplicate = LINES[0]*2 + b''.join(LINES[2:])
    for cmd in PROBES:
        if verdict(cmd, path, duplicate, corpus=True):
            raise ValueError('duplicate record accepted')
    print('duplicate full stream 1/1 killed by all three')
    total = len(records) + 1 + len(py) + len(c)
    print(f'unique mutants {total}/{total} killed')


if __name__ == '__main__':
    with TemporaryDirectory(dir='build/tmp') as work:
        audit(Path(work))
    rss = peak_kib()
    print(f'audit peak RSS including compiler {rss} KiB')
    if rss >= 250*1024:
        raise ValueError('audit RSS budget')
