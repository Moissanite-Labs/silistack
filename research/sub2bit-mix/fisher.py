"""Calibration-only gradient estimates with one transformer block in memory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CACHE, MODEL, RESULTS, SHA, SHAPES, check, original, path,
                    rss, sha, weight, writejson)
from rotation import basis

CAL = '3ad26b10d6cbc5fd34818a16a10a3be0c6c076e013fb9fc5e7378ead0d06f8ac'
STREAMS = ('p-half', 'p64', 'e3', 's-half', 's64', 's3')
LABELS = 32 * 127


def normalize(x, scale):
    root = np.sqrt(np.mean(x*x, axis=1, keepdims=True) + 1e-5)
    u = x / root

    def backward(grad):
        v = grad * scale
        return (v - u * (v*u).mean(axis=1, keepdims=True)) / root

    return u * scale, backward


def attend(q, k, v, length):
    """Causal attention and its vector-Jacobian product, with tied KV heads."""
    frequencies = 1 / (np.float32(100000.) ** (np.arange(32, dtype='f4') / 32))
    angle = np.arange(length, dtype='f4')[:, None] * frequencies
    c, s = np.cos(angle), np.sin(angle)

    def rotate(u, sn):
        a, b = np.split(u, 2, axis=-1)
        return np.concatenate((a*c - b*sn, a*sn + b*c), axis=-1)

    def heads(u):
        return u.reshape(-1, length, u.shape[1] // 64, 64).swapaxes(1, 2)

    def flat(u):
        return u.swapaxes(1, 2).reshape(-1, u.shape[1] * 64)

    def combine(u):
        return u.reshape(-1, 3, 3, length, 64).sum(2)

    qh = rotate(heads(q), s)
    kh = rotate(heads(k), s).repeat(3, axis=1)
    vh = heads(v).repeat(3, axis=1)
    p = qh @ kh.swapaxes(-2, -1)
    p *= 0.125
    p += np.triu(np.full((length, length), -np.inf, dtype='f4'), 1)
    p -= p.max(axis=-1, keepdims=True)
    np.exp(p, out=p)
    p /= p.sum(axis=-1, keepdims=True)

    def backward(grad):
        dh = heads(grad)
        dv = combine(p.swapaxes(-2, -1) @ dh)
        dp = dh @ vh.swapaxes(-2, -1)
        dp -= (dp*p).sum(axis=-1, keepdims=True)
        dp *= p
        dp *= 0.125
        dq = dp @ kh
        dk = combine(dp.swapaxes(-2, -1) @ qh)
        return flat(rotate(dq, -s)), flat(rotate(dk, -s)), flat(dv)

    return flat(p @ vh), backward


def block(x, layer, length, grad=None, observe=None):
    """Forward pass or rematerialization plus reverse pass."""
    prefix = f'model.layers.{layer}.'
    w = {name: original(layer, name) for name in SHAPES}
    u, pre = normalize(x, weight(prefix + 'input_layernorm.weight'))
    att, attention_back = attend(*(u @ w[n].T for n in 'qkv'), length)
    mid = x + att @ w['o'].T
    h, post = normalize(mid, weight(prefix + 'post_attention_layernorm.weight'))
    gate = h @ w['gate'].T
    up = h @ w['up'].T
    with np.errstate(over='ignore'):
        denom = 1 + np.exp(-gate)
    active = gate / denom
    product = active * up
    if grad is None:
        return mid + product @ w['down'].T

    def reverse(name, inputs, dz, **extra):
        if observe is not None:
            observe(layer, name, inputs, dz, w[name], **extra)
        return dz @ w[name]

    dp = reverse('down', product, grad, skip=mid, active=active, up=up)
    dh = reverse('gate', h, dp * up * (1 + gate - active) / denom)
    dh += reverse('up', h, dp * active)
    dm = grad + post(dh)
    da = reverse('o', att, dm, skip=x)
    dq, dk, dv = attention_back(da)
    du = reverse('q', u, dq)
    du += reverse('k', u, dk)
    du += reverse('v', u, dv)
    return dm + pre(du)


def output_gradient(ids, residual, embedding):
    """Unaveraged sum of label losses. Discard the last logit of each window."""
    h, back = normalize(residual, weight('model.norm.weight'))
    grad = np.zeros_like(h)
    loss = 0.
    for i, window in enumerate(ids):
        section = slice(i * len(window), (i+1) * len(window) - 1)
        target = (np.arange(len(window)-1), window[1:])
        prob = h[section] @ embedding.T
        prob -= prob.max(axis=1, keepdims=True)
        loss -= prob[target].sum(dtype='f8')
        np.exp(prob, out=prob)
        total = prob.sum(axis=1, keepdims=True, dtype='f8')
        loss += np.log(total).sum()
        prob /= total
        prob[target] -= 1
        grad[section] = prob @ embedding
    return back(grad), float(loss/LABELS)


def derivative_checks():
    """Independent centered difference of a projected full-width block output."""
    rng = np.random.default_rng(183)
    errors = []
    for layer in (0, 15, 29):
        x, cotangent, direction = rng.normal(size=(3, 7, 576))
        eps = 1e-5
        analytic = np.sum(block(x, layer, len(x), cotangent) * direction)
        change = (block(x + eps*direction, layer, len(x))
                  - block(x - eps*direction, layer, len(x)))
        finite = np.sum(change * cotangent) / (2*eps)
        error = float(abs(analytic - finite) / max(abs(finite), 1.))
        check(error < 1e-6, 'block derivative')
        errors.append(dict(layer=layer, relative_error=error))
    return errors


def kurtosis(x):
    centered = x - np.float32(x.mean(dtype='f8'))
    centered *= centered
    return float((centered*centered).mean(dtype='f8') / centered.mean(dtype='f8')**2)


def tails(x):
    """Energy in the largest 0.1% of entries, pooled before rotation."""
    values = np.abs(x).ravel()
    count = (len(values)+999)//1000
    values.partition(-count)
    energy = (values*values).sum(dtype='f8')
    top = values[-count:]
    return (float(values[-count]), float((top*top).sum(dtype='f8') / energy),
            float(energy/len(values)))


def measure(layer, name, x, grad, w, skip=None, active=None, up=None):
    from core import unpack
    cap, share, energy = tails(x)
    gsq = np.square(grad)
    grad_energy = gsq.sum(axis=0, dtype='f8') / LABELS
    row = dict(layer=layer, name=name, kurtosis=kurtosis(x), input_energy=energy,
               top_permille_energy=share, grad_trace=float(grad_energy.sum()))
    if active is not None:
        row.update(silu_kurtosis=kurtosis(active), up_kurtosis=kurtosis(up))
    if skip is not None:
        row['skip_energy'] = float((skip*skip).mean(dtype='f8'))
    xx = basis(x, layer, name, 'r', 128)
    ww = basis(w, layer, name, 'r', 128)
    xdiag = np.square(xx).mean(axis=0, dtype='f8')

    for method in STREAMS:
        delta = unpack(method, layer, name) - ww
        check(delta.shape == w.shape and delta.dtype == np.float32, 'perturbation type')
        sq = xx @ delta.T
        np.square(sq, out=sq)
        mse = sq.mean(axis=0, dtype='f8')
        scores = dict(fisher=.5 * (grad_energy @ mse),
                      diagonal=.5 * (grad_energy @ (np.square(delta) @ xdiag)),
                      coupled=.5 * (gsq * sq).sum(dtype='f8') / LABELS,
                      mse=mse.mean())
        for metric, value in scores.items():
            check(np.isfinite(value) and value > 0, 'invalid sensitivity')
            key = ('scalar_' if method.startswith('s') else '') + metric
            row.setdefault(key, []).append(float(value))
        if method == 'p-half' and skip is not None:
            clipped = basis(np.clip(x, -cap, cap), layer, name, 'r', 128)
            clipped_sq = np.square(clipped @ delta.T)
            row['clipped_coupled'] = float(.5 * (gsq*clipped_sq).sum(dtype='f8') / LABELS)
            row['clipped_mse'] = float(clipped_sq.mean(dtype='f8'))
    return row


def run():
    start = time.monotonic()
    check(sha(MODEL) == SHA, 'checkpoint')
    ids = np.load(CACHE/'cal.npy', allow_pickle=False)
    check(ids.shape == (32, 128) and ids.dtype == '<u4'
          and hashlib.sha256(ids.tobytes()).hexdigest() == CAL, 'calibration')
    packs = {name: sha(path(name)) for name in STREAMS}
    errors = derivative_checks()
    rows = {}

    def collect(layer, name, *args, **kwargs):
        rows[layer, name] = measure(layer, name, *args, **kwargs)

    with TemporaryDirectory(dir=CACHE) as tmp:
        embedding = weight('model.embed_tokens.weight')
        x = embedding[ids.ravel()]
        for layer in range(30):
            np.save(Path(tmp)/f'{layer}.npy', x)
            x = block(x, layer, 128)
        grad, loss = output_gradient(ids, x, embedding)
        del embedding, x
        for layer in reversed(range(30)):
            x = np.load(Path(tmp)/f'{layer}.npy', allow_pickle=False)
            grad = block(x, layer, 128, grad, collect)
            print(layer, rss(), round(time.monotonic()-start, 1), flush=True)
    check(len(rows) == 210 and np.isfinite(grad).all() and np.isfinite(loss), 'profile')
    ordered = [rows[i, n] for i in range(30) for n in SHAPES]
    writejson(RESULTS/'fisher.json', dict(cal_sha256=CAL, packs=packs, cal_nll=loss,
                                        derivative_checks=errors, rss_kib=rss(), rows=ordered))


if __name__ == '__main__':
    run()
