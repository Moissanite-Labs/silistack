"""Produce rational schedule and trajectory witnesses. No verifier imports."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data'


def circle(u):
    return (1 - u*u) / (1 + u*u), 2*u / (1 + u*u)


def parameters():
    yield 'bridge', [F(8, 49), F(8, 31), F(8, 9)]
    yield 'grid', [F(t, 9) for t in range(1, 9)]
    yield 'quadratic', [F(t*t, 121) for t in range(1, 11)]
    yield 'edge', [1 - F(1, 2**t) for t in range(1, 10)]
    yield 'long', [F(t, 65) for t in range(1, 65)]


def schedule(name, us):
    first = circle(us[0])[0]
    last = circle(us[-1])[0]
    prev, old_var = F(1), F(0)
    for t, u in enumerate(us, 1):
        a, b = circle(u)
        root = a / prev
        alpha = root**2
        beta = 1 - alpha
        var = 1 - a*a
        post = beta * old_var / var
        unit = (a - last) / (first - last)
        lin = first * unit
        # Per coordinate KL(q || p). The reverse variance is beta or post.
        yield dict(
            path=name, t=t, u=u, a=a, b=b, alpha=alpha, root=root, beta=beta,
            signal2=a*a, noise2=var, snr=a*a/var,
            w0=prev*beta/var, wt=root*old_var/var, post=post,
            precision=1/post if post else None,
            kl_ratio=post/beta if post else None,
            kl_log_arg=beta/post if post else None,
            kl_constant=(post/beta - 1)/2 if post else None,
            kl_eps=beta/(2*alpha*var) if post else None,
            matched_eps=beta**2/(2*alpha*var*post) if post else None,
            unit_a=unit, unit_noise2=1-unit**2,
            lin_a=lin, lin_noise2=1-lin**2,
        )
        prev, old_var = a, var


def trajectory(name, us):
    clean, noise = F(-7, 3), F(11, 5)
    for t, u in enumerate([F(0), *us]):
        a, b = circle(u)
        yield dict(path=name, t=t, a=a, b=b,
                   x=a*clean + b*noise, v=a*noise - b*clean)


def terminal():
    # The two variance-only examples have irrational noise amplitudes.
    cases = [('1/16', F(1, 16), None), ('1/10', F(1, 10), None)]
    for k in (1, 2, 3, 4, 8, 12, 16, 24, 32, 64, 128):
        cases.append((f'2^{k}', *circle(1 - F(1, 2**k))))
    cases.append(('zero', F(0), F(1)))
    for case, a, b in cases:
        # x0 = (1, -2, 3), population mean in the observed coordinate = -3/2.
        bound = 14*a*a
        var = 1 - a*a
        yield dict(case=case, a=a, b=b, noise2=var, snr=a*a/var,
                   shift=-3*a/2, bound=bound,
                   optimal_mse=bound + 3*(1-b)**2 if b is not None else None,
                   prior_constant=(bound + 3*(var-1))/2, prior_log_arg=1/var,
                   eps_gain2=var/(a*a) if a else None, v_gain2=var,
                   eps_gain=b/a if a and b is not None else None)


def files():
    ddpm, ddim = [], []
    for name, us in parameters():
        ddpm.extend(schedule(name, us))
        ddim.extend(trajectory(name, us))
    # These circle parameters realize both affine changes of the bridge.
    ddim.extend(trajectory('unit', [F(0), F(3, 14), F(1)]))
    ddim.extend(trajectory('lin', [F(8, 49), F(7, 26), F(1)]))
    return {'ddpm': ddpm, 'ddim': ddim, 'terminal': list(terminal())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    for name, rows in files().items():
        path = DATA / (name + '.jsonl')
        blob = ''.join(json.dumps(row, default=str, sort_keys=True, separators=(',', ':'))
                       + '\n' for row in rows).encode('ascii')
        if args.check:
            if path.read_bytes() != blob:
                raise SystemExit(f'non-reproducible data: {path.name}')
        else:
            path.write_bytes(blob)
        print(f'{path.name} rows={len(rows)}')


if __name__ == '__main__':
    main()
