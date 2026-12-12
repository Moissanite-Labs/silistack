"""Verify the three rational tables independently of their producer."""
from fractions import Fraction as Q
from itertools import combinations
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data'
LENGTHS = {'bridge': 3, 'grid': 8, 'quadratic': 10, 'edge': 9, 'long': 64}
POSTERIOR = 'precision kl_ratio kl_log_arg kl_constant kl_eps matched_eps'.split()
SCHEDULE = ('path t u a b root alpha beta signal2 noise2 snr w0 wt post '
            'unit_a unit_noise2 lin_a lin_noise2').split() + POSTERIOR
TRAJECTORY = 'path t a b x v'.split()
TERMINAL = ('case a b noise2 snr shift bound optimal_mse prior_constant '
            'prior_log_arg eps_gain2 v_gain2 eps_gain').split()


class Invalid(ValueError):
    """A failed certificate, including its first violated condition."""


def require(test, reason):
    if not test:
        raise Invalid(reason)


def decode(line, schema):
    obj = json.loads(line)
    require(type(obj) is dict and obj.keys() == set(schema), 'wrong fields')
    canonical = json.dumps(obj, sort_keys=True, separators=(',', ':')) + '\n'
    require(canonical == line, 'noncanonical or duplicate fields')
    for key, value in obj.items():
        if key == 't':
            require(type(value) is int, 'non-integer index')
        elif key in ('path', 'case'):
            require(type(value) is str, 'non-text label')
        elif value is not None:
            require(type(value) is str, 'non-text fraction')
            obj[key] = Q(value)
            require(str(obj[key]) == value, 'noncanonical fraction')
    return obj


def load(name, schema, keys):
    lines = (DATA / (name + '.jsonl')).read_bytes().decode('ascii').splitlines(True)
    require(len(lines) == len(keys), f'{name} coverage')
    return {key: decode(line, schema) for key, line in zip(keys, lines)}


def validate(rows, check):
    """Reject a semantic mutation to every field, without consulting any hash."""
    count = 0
    for key, row in rows.items():
        try:
            check(key, row)
        except Invalid as exc:
            raise Invalid(f'{key}: {exc}') from exc
        for field, value in row.items():
            if value is None:
                changed = Q(0)
            elif isinstance(value, Q):
                changed = value + Q(1, 1000003)
            elif type(value) is int:
                changed = value + 1
            else:
                changed = value + '!'
            try:
                check(key, {**row, field: changed})
            except Invalid:
                count += 1
            else:
                raise Invalid(f'surviving mutation: {key} {field}')
    return count


def check_schedule(rows):
    def check(key, row):
        name, t = key
        size = LENGTHS[name]
        require((row['path'], row['t']) == key, 'wrong step')
        missing = set(POSTERIOR) if t == 1 else set()
        require({k for k in row if row[k] is None} == missing, 'undefined fields')
        a, b, u = row['a'], row['b'], row['u']
        require(0 < a < 1 and 0 < b < 1 and a*a + b*b == 1, 'circle')
        require(b == (1+a)*u, 'inverse circle parameter')
        if name == 'bridge':
            require(a == (Q(2337, 2465), Q(897, 1025), Q(17, 145))[t-1], 'bridge')
        elif name == 'edge':
            require((1-u) * 2**t == 1, 'edge')
        elif name == 'quadratic':
            require(u * (size+1)**2 == t*t, 'quadratic')
        else:
            require(u * (size+1) == t, 'grid')

        prev = rows[name, t-1] if t > 1 else None
        p = prev['a'] if prev else Q(1)
        old = prev['noise2'] if prev else Q(0)
        beta, alpha, root = row['beta'], row['alpha'], row['root']
        require(0 < beta < 1 and alpha+beta == 1, 'strict beta')
        require(root*root == alpha and root*p == a, 'step amplitude')
        total = row['signal2']
        var = row['noise2']
        require(total == a*a == alpha*(1-old), 'cumulative product')
        require(1-total == var == b*b == alpha*old + beta, 'VP closure')
        require(row['snr']*var == total, 'SNR')

        # Conditional regression from the covariance of (x_prev,x_t).
        cov = root * old
        gain = cov / var
        w0, wt, post = row['w0'], row['wt'], row['post']
        require(wt == gain and w0 + wt*a == p, 'mean coefficients')
        require(w0*var == p*beta and wt*var == cov, 'posterior weights')
        require(post == old - gain*cov and post*var == old*beta, 'Schur complement')
        if prev is None:
            require((post, w0, wt) == (0, 1, 0), 'first step')
        else:
            require(0 < post < beta, 'posterior bounds')
            require(row['precision'] == 1/old + alpha/beta == 1/post, 'precision')
            gap = prev['snr'] - row['snr']
            require(gap > 0 and gap*old*var == beta*p*p, 'SNR decay')
            # Compare both KL weights with an actual perturbed reverse mean.
            x0, eps, delta = Q(7, 9), Q(-5, 8), Q(2, 7)
            xt = a*x0 + b*eps
            mean = w0*x0 + wt*xt
            estimate = (xt - beta*(eps+delta)/b) / root
            loss = (estimate-mean)**2 / (2*delta**2)
            require(row['kl_eps']*beta == loss == row['matched_eps']*post, 'KL error')
            require(row['matched_eps']*2*total == gap*var, 'KL via SNR')
            ratio = row['kl_ratio']
            require(ratio*beta == post and ratio*row['kl_log_arg'] == 1, 'KL ratio')
            require((2*row['kl_constant']+1)*beta == post, 'KL constant')

        # The two rescalings agree at the endpoint, differ at t=1.
        first, last = rows[name, 1]['a'], rows[name, size]['a']
        for prefix, top in [('unit', Q(1)), ('lin', first)]:
            signal = row[prefix + '_a']
            noise = row[prefix + '_noise2']
            require(signal*(first-last) == top*(a-last), 'affine rescaling')
            require(0 <= signal <= 1 and signal**2+noise == 1, 'rescaled variance')
            before = prev[prefix + '_a'] if prev else Q(1)
            step = 1 - (signal/before)**2
            if t == size:
                require((signal, noise, step) == (0, 1, 1), 'terminal reset')
            elif t == 1 and prefix == 'unit':
                require(step == 0, 'repeated clean state')
            else:
                require(0 < step < 1, 'interior step')

    return validate(rows, check)


def check_trajectories(paths, schedules):
    clean, noise = Q(-7, 3), Q(11, 5)

    def check(key, row):
        name, t = key
        require((row['path'], row['t']) == key, 'trajectory index')
        a, b, x, v = (row[k] for k in 'abxv')
        require(None not in (a, b, x, v), 'undefined rotation')
        if t == 0:
            expected = Q(1)
        elif name in ('lin', 'unit'):
            expected = schedules['bridge', t][name + '_a']
        else:
            expected = schedules[key]['a']
        require(a == expected and b >= 0 and a*a + b*b == 1, 'rotation scale')
        require(a*x-b*v == clean and b*x+a*v == noise, 'orthogonal inverse')
        require(x*x + v*v == clean**2 + noise**2, 'energy')
        if a == 0:
            require((x, v) == (noise, -clean), 'terminal v')

    mutations = validate(paths, check)
    pairs = trips = 0
    for name, length in {**LENGTHS, 'lin': 3, 'unit': 3}.items():
        states = [paths[name, t] for t in range(length+1)]
        for early, late in combinations(states, 2):
            for src, dst in ((early, late), (late, early)):
                a, b, x, v = (src[k] for k in 'abxv')
                c, d = dst['a'], dst['b']
                # R_dst R_src^T gives the transported position and velocity.
                dot, cross = c*a+d*b, d*a-c*b
                require(dot*x+cross*v == dst['x'], 'v transport')
                require(dot*v-cross*x == dst['v'], 'v transport inverse')
                if b:
                    oracle = (x-a*clean)/b
                    require(oracle == noise and c*clean+d*oracle == dst['x'], 'x0 oracle')
                else:
                    oracle = noise
                if a:
                    recovered = (x-b*oracle)/a
                    require(recovered == clean and c*recovered+d*oracle == dst['x'],
                            'epsilon transport')
            pairs += 1

        # Replay all subsequences for short paths and every constant stride
        # for the long one. Carry the computed state through both legs.
        if length <= 10:
            grids = ([0] + [j for j in range(1, length) if mask & (1 << (j-1))]
                     + [length] for mask in range(1 << (length-1)))
        else:
            grids = ([*range(0, length, stride), length] for stride in range(1, length+1))
        for grid in grids:
            src = states[0]
            x = clean
            for index in grid[1:] + grid[-2::-1]:
                dst = states[index]
                a, b = src['a'], src['b']
                if a:
                    x0, eps = (x - b*noise)/a, noise
                else:
                    x0, eps = -src['v'], x
                x = dst['a']*x0 + dst['b']*eps
                require(x == dst['x'], 'subsequence residual')
                src = dst
            require(x == clean, 'round trip')
            trips += 1
    return mutations, pairs, trips


def check_terminal(rows):
    def check(case, row):
        require(row['case'] == case, 'terminal case')
        a, b, var = row['a'], row['b'], row['noise2']
        squared_only = case in ('1/16', '1/10')
        missing = {'b', 'optimal_mse', 'eps_gain'} if squared_only else set()
        if case == 'zero':
            missing = {'eps_gain', 'eps_gain2'}
        require({k for k in row if row[k] is None} == missing, 'terminal domains')
        require(0 <= a < 1 and var == 1-a*a, 'terminal variance')
        require(row['snr']*var == a*a, 'terminal SNR')
        require(row['v_gain2'] == var <= 1, 'v amplification')
        if squared_only:
            require(a == Q(case), 'variance example')
        elif case == 'zero':
            require(a == 0 and b == 1, 'zero terminal SNR')
        else:
            n = 2**int(case[2:])
            require(n*b == (n-1)*(1+a), 'limiting family')
            require(a > 0 and b == a*row['eps_gain'] and row['eps_gain'] > n-1,
                    'unbounded epsilon amplification')
        if a:
            require(row['eps_gain2']*a*a == var, 'squared amplification')

        x0 = (1, -2, 3)
        shift = row['shift']
        bound = sum((a*x)**2 for x in x0)
        require(2*shift == -3*a and row['bound'] == bound, 'mean shift')
        require((shift != 0) == (bound > 0) == (a > 0), 'leak sign')
        require(2*row['prior_constant'] + 3 == 3*var + bound, 'prior KL trace')
        require(row['prior_log_arg']*var == 1, 'prior KL determinant')
        if squared_only:
            return

        require(b >= 0 and b*b == var, 'noise scale')
        # Two-point quadrature integrates this quadratic exactly for a
        # centered unit-variance noise coordinate, including Gaussian noise.
        mse = sum((a*x+b*z-z)**2 for x in x0 for z in (-1, 1)) / 2
        require(mse == row['optimal_mse'] == bound+3*(1-b)**2, 'optimal coupling')
        if not a:
            require(mse == shift == 0, 'terminal distribution mismatch')

        for x, eps, err in zip(x0, (Q(1, 3), Q(-1, 4), Q(2)), (Q(1, 7), Q(-2), Q(4, 9))):
            xt, v = a*x+b*eps, a*eps-b*x
            v_estimate = a*xt - b*(v+err)
            require(v_estimate-x == -b*err and abs(v_estimate-x) <= abs(err), 'v error')
            if a:
                eps_estimate = (xt-b*(eps+err))/a
                require(eps_estimate-x == -err*row['eps_gain'], 'epsilon error')
            else:
                require(xt == eps and -v == x and xt == a*(x+1)+b*eps, 'noninjectivity')
                require(xt-b*eps == 0, 'zero numerator')
                try:
                    (xt-b*eps)/a
                except ZeroDivisionError:
                    continue
                raise Invalid('singular inversion accepted')

    return validate(rows, check)


def main():
    steps = [(name, t) for name, size in LENGTHS.items() for t in range(1, size+1)]
    states = [(name, t) for name, size in {**LENGTHS, 'unit': 3, 'lin': 3}.items()
              for t in range(size+1)]
    cases = ['1/16', '1/10', '2^1', '2^2', '2^3', '2^4', '2^8', '2^12',
             '2^16', '2^24', '2^32', '2^64', '2^128', 'zero']
    schedules = load('ddpm', SCHEDULE, steps)
    mutations = check_schedule(schedules)
    paths = load('ddim', TRAJECTORY, states)
    changed, pairs, trips = check_trajectories(paths, schedules)
    mutations += changed + check_terminal(load('terminal', TERMINAL, cases))
    print(f'ddpm={len(steps)} finite_kl={len(steps)-len(LENGTHS)} '
          f'ddim={len(states)} pairs={pairs} round_trips={trips} '
          f'terminal={len(cases)} mutations_rejected={mutations}')


if __name__ == '__main__':
    main()
