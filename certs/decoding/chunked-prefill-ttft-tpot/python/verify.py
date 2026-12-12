"""Read the sealed corpus and independently check every certificate."""

import hashlib
import json
import sys
from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path

# Isolated mode omits the script directory. Only checker modules live here
# alongside the producer, which this program never imports or executes.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bounds import cross_check, require, verify_frontier, verify_thrash
from ledger import verify_account, verify_native
from replay import verify_trace
from rounding import verify_drift


CHECKS = {'account': verify_account, 'drift': verify_drift, 'frontier': verify_frontier,
          'thrash': verify_thrash, 'trace': verify_trace}
COUNTS = {'account': 84, 'drift': 3, 'frontier': 3, 'native': 10180, 'thrash': 3, 'trace': 37}


def reject_number(token):
    raise ValueError(f'unexpected JSON number {token}')


def parse(line):
    val = json.loads(line, parse_constant=reject_number, parse_float=reject_number)
    canonical = json.dumps(val, separators=(',', ':'), sort_keys=True).encode() + b'\n'
    require(canonical == line, 'noncanonical, duplicate or unterminated record')
    return val


def read(root):
    paths = sorted((root / 'data').glob('*'))
    require([p.name for p in paths] == [f'{name}.jsonl' for name in COUNTS], 'bad file set')
    manifest = b''
    data = {}
    for path in paths:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        manifest += f'{digest}  data/{path.name}\n'.encode()
        rows = [parse(line) for line in raw.splitlines(keepends=True)]
        require(len(rows) == COUNTS[path.stem], f'wrong row count in {path.name}')
        data[path.stem] = rows
    require(manifest == (root / 'SHA256SUMS').read_bytes(), 'checksum mismatch')
    return data


def verify(data):
    for name, check in CHECKS.items():
        for line, record in enumerate(data[name], 1):
            try:
                check(record)
            except ValueError as exc:
                raise ValueError(f'{name} line {line}: {exc}') from exc
    verify_native(data['native'])
    cross_check(data['account'], data['trace'], data['frontier'])
    require({r['exact_ok'] for r in data['drift']} == {0, 1}, 'missing drift direction')
    require(max(Q(r['speedup']) for r in data['frontier']) >= 16, 'missing 16x case')
    require(any(Q(t[2]) == Q(r['compute']) for r in data['thrash'] for t in r['table']),
            'no exact crossover example')
    multi = [r for r in data['trace'] if len(r['arrivals']) > 1]
    require({r['policy'] for r in multi} == {'prefill', 'decode', 'chunk'}, 'policy coverage')
    require(any(r['arrivals'][0][1] > r['cap'] for r in multi), 'no oversized prompt')
    print('certificates', *(f'{name}={len(items)}' for name, items in data.items()))
    print('events=%d gaps=%d budgets=%d Pareto=%d residual=0' %
          (sum(len(r['events']) for r in data['trace']),
           sum(len(v) for r in data['trace'] for v in r['itl']),
           sum(len(r['points']) for r in data['frontier']),
           sum(len(r['frontier']) for r in data['frontier'])))


def mutations(data):
    """Inject errors after parsing, bypassing the protection of the digest."""
    rejected = 0

    def reject(check, record):
        nonlocal rejected
        try:
            check(record)
        except ValueError:
            rejected += 1
            return
        raise RuntimeError(f'corruption survived {check.__name__} at test {rejected+1}')

    def flip(value):
        if type(value) is list:
            if not value:
                return [0]
            return [flip(value[0]), *value[1:]]
        return value ^ 1 if type(value) is int else str(Q(value)+1)

    for invalid in (b'{"x":1,"x":1}\n', b'[NaN]\n', b'[1.0]\n', b'[1]', b'[]\r\n'):
        reject(parse, invalid)
    # Every schema must reject missing or unknown fields.
    for name, check in CHECKS.items():
        row = data[name][0]
        reject(check, dict(row, extra=0))
        for field in row:
            reject(check, {k: v for k, v in row.items() if k != field})

    # Overwrite each computed field independently with a validly typed error.
    inputs = {
        'account': 'p b d cap hardware bw',
        'frontier': 'p d hardware choice',
        'thrash': 'p d hardware outputs',
        'trace': 'active arrivals policy budget cap hardware slo',
        'drift': 'n hardware deadline',
    }
    for name, check in CHECKS.items():
        sample = data[name] if name == 'drift' else data[name][:1]
        for row in sample:
            for key in sorted(row.keys() - set(inputs[name].split())):
                reject(check, {**row, key: flip(row[key])})

    accounts = data['account']
    for row in accounts:
        reject(verify_account, dict(row, cap=row['b']+row['d']-1))
        if row['kv'] != row['pairs']:
            reject(verify_account, dict(row, kv=row['pairs']))
        if row['p'] % row['b']:
            reject(verify_account, dict(row, sizes=[row['b']]*len(row['sizes'])))
    reject(verify_account, dict(accounts[0], linear=True))
    reject(verify_account, dict(accounts[0], bw='2/1'))

    # Replace each event field for each policy, including the served set.
    for row in data['trace']:
        events = row['events']
        reject(verify_trace, dict(row, events=events[:-1]))
        reject(verify_trace, dict(row, events=events + [events[-1]]))
        for j, val in enumerate(events[0]):
            event = events[0].copy()
            event[j] = flip(val)
            reject(verify_trace, dict(row, events=[event] + events[1:]))
        if row['worst'] == row['slo']:
            reject(verify_trace, dict(row, violations=1))
    for row in data['thrash']:
        for i, value in enumerate(row['table'][0]):
            first = row['table'][0].copy()
            first[i] = flip(value)
            reject(verify_thrash, dict(row, table=[first] + row['table'][1:]))
    case = data['frontier'][0]
    reject(verify_frontier, dict(case, frontier=case['frontier'][:-1]))
    reject(verify_frontier, dict(case, frontier=[1] + case['frontier']))
    for j in range(3):
        point = case['points'][-1].copy()
        point[j] += 1
        reject(verify_frontier, dict(case, points=case['points'][:-1] + [point]))
    for r in data['drift']:
        reject(verify_drift, dict(r, deadline='1/3'))
        reject(verify_drift, dict(r, hardware=[r['hardware'][0], 1, 1, 1]))

    # These records are individually valid. Their workloads no longer match
    # the assumptions of the comparison or the claimed counterexample.
    changed = deepcopy(data['trace'])
    trace = next(r for r in changed if r['arrivals'] == [['0', 1260, 1]]
                 and r['budget'] == 252)
    trace['active'][0][0] += 6
    for event in trace['events']:
        event[-1] += 6
    verify_trace(trace)
    reject(lambda rows: cross_check(accounts, rows, [case]), changed)
    changed = deepcopy(accounts)
    witness = next(r for r in changed if (r['p'], r['d'], r['b']) == (32, 2, 16))
    witness.update(hardware=[6, 31, 7, 43], ridge=5, times=['3', '143/43'])
    verify_account(witness)
    reject(lambda rows: cross_check(rows, data['trace'], [case]), changed)

    # One complete native workload, with faults in each integer position.
    start = next(i for i, r in enumerate(data['native']) if r[0] == 17)
    rows = data['native'][start:start+17]
    verify_native(rows)
    for j in range(16):
        changed = rows[1].copy()
        changed[j] ^= 1
        reject(verify_native, rows[:1] + [changed] + rows[2:])
    for bad in (rows[:-1], rows+rows, rows[::-1], [[True]+rows[0][1:]] + rows[1:]):
        reject(verify_native, bad)
    print(f'Python mutations rejected={rejected}')


if __name__ == '__main__':
    corpus = read(HERE.parent)
    verify(corpus)
    mutations(corpus)
