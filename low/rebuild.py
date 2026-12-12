"""Recreate calibration moments, teacher states and both low-rate pairs."""
# SPDX-License-Identifier: Apache-2.0
# Adapted from the streaming model and block feedback fitter.
import argparse
from contextlib import ExitStack
import ctypes as ct
import functools
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CACHE, MODEL, ROOT, SHA, SHAPES, check, original, ptr, rss, sha, weight
from core import attention, gain, norm
from high.fit import init, metric, scale_fit
from rotation import SOURCES, basis
import polar

CAL = '2da41610d7ef274e0f8552407bbe3ff43f9b69539a1ab7d2a737e09c0012c5e5'
TEACHER = '12b5c1422ebd8140331a59b8c6057c41ffe83efde76492222d74b29740753c3f'
GRAMS = '5f1de4903ba8f7d9d7744a942db829c4b91d7b7f27f8f2ff8a72c62c0ea070fb'
STREAMS = {
    'p-half': '03b084ed354e322f30862e7cd90c5c807880a8db5f7515b4b7206687caf69095',
    'p64': '28fd180df73fd6a7cb7e1d65ce32f1166671670ac87593976b401934565c22a5',
    's-half': 'ca9577fd8f35ce9ff4593d830b9b606d016ab9b2a988278b6412d2198c990509',
    's64': 'd0a44d4d211efb25bb1bcaa93250d3bfd274db6e4958c899be29034001ea48e1',
}


def verify_grams(directory):
    digest = hashlib.sha256()
    for file in sorted(directory.glob('cal.*.npy')):
        digest.update(file.read_bytes())
    check(digest.hexdigest() == GRAMS, 'calibration gram digest')


def install(file, target):
    """Compare existing content, otherwise create a new directory entry atomically."""
    if target.exists() or target.is_symlink():
        check(target.is_file() and sha(target) == sha(file), f'cache conflict {target.name}')
        return
    check(not CACHE.is_symlink() and not target.parent.is_symlink(), 'linked cache directory')
    target.parent.mkdir(exist_ok=True)
    target.hardlink_to(file)


def capture(tmp):
    ids = np.load(CACHE/'cal.npy')
    x = weight('model.embed_tokens.weight')[ids.reshape(-1)]
    grams = tmp/'grams'
    grams.mkdir()
    for layer in range(30):
        def project(u, name):
            if name == SOURCES[name]:
                h = u.T @ u / len(u)
                h = (h+h.T)*.5
                mean = u.mean(axis=0, dtype='f8').astype('f4')
                np.save(grams/f'cal.{layer}.{name}.npy', np.vstack([h, mean]))
            return u @ original(layer, name).T

        h = norm(x, gain(layer, 'input'))
        a = attention(project(h, 'q'), project(h, 'k'), project(h, 'v'), 128)
        x += project(a, 'o')
        h = norm(x, gain(layer, 'post_attention'))
        g = project(h, 'gate')
        with np.errstate(over='ignore'):
            g /= 1+np.exp(-g)
        g *= project(h, 'up')
        x += project(g, 'down')
        check(np.isfinite(x).all(), f'nonfinite state {layer}')
    teacher = tmp/'cal.teacher.npy'
    np.save(teacher, norm(x, weight('model.norm.weight')))
    verify_grams(grams)
    check(sha(teacher) == TEACHER, 'calibration teacher digest')
    for file in sorted(grams.glob('cal.*.npy')):
        install(file, CACHE/'grams'/file.name)
    install(teacher, CACHE/teacher.name)


@functools.cache
def kernel():
    lib = ct.CDLL(str(ROOT/'build/low.so'))
    check(lib.init_p(ptr(polar.table())) == 1, 'magnitude patterns')
    return lib


def encode(method, w, h, wh, triangular, conditional):
    m, k = w.shape
    scalar = method.startswith('s')
    group = polar.group(method, k)
    steps = init(w, group, .5 if scalar else .26)
    y = np.empty_like(w, dtype='i1')
    ids = np.empty((m, k//8), 'u2')
    for f, local in ((triangular, None), (conditional, ptr(h))):
        ok = kernel().encode(m, k, group, int(scalar), ptr(w), ptr(steps),
                             ptr(f), 8, ptr(y), ptr(ids), local)
        check(ok == 1, 'feedback sweep')
        steps = scale_fit(w, y, h, wh, steps)
    if scalar:
        c = (y+3)//2
        packed = (c.reshape(m, -1, 4) @ np.array([1, 4, 16, 64], 'u1')).astype('u1')
    else:
        packed = polar.packets(ids)
    check(np.array_equal(y, polar.decode(packed, scalar)), 'roundtrip')
    scales = (steps*32).astype('<f2')
    check(np.isfinite(scales).all() and scales.min() > 0, 'scale range')
    return packed, scales


def fit(tmp, smoke):
    verify_grams(CACHE/'grams')
    paths = {method: tmp/(method+'.bin') for method in STREAMS}
    with ExitStack() as stack:
        files = {key: stack.enter_context(file.open('xb')) for key, file in paths.items()}
        for layer in range(1 if smoke else 30):
            for name, shape in SHAPES.items():
                w = basis(original(layer, name), layer, name, 'r', 128)
                check(w.shape == shape and w.dtype == np.float32, 'model shape')
                if name == SOURCES[name]:
                    h, f, conditional = metric(layer, name)
                wh = w @ h
                for method, file in files.items():
                    data, sc = encode(method, w, h, wh, f, conditional)
                    data.tofile(file)
                    sc.tofile(file)
                if smoke:
                    break
            print(layer, rss(), flush=True)
    for method, file in paths.items():
        if smoke:
            with (CACHE/file.name).open('rb') as ref:
                check(ref.read(polar.size(method, 'q')) == file.read_bytes(), method)
        else:
            check(sha(file) == STREAMS[method], f'digest mismatch {method}')
    if not smoke:
        for file in paths.values():
            install(file, CACHE/file.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('capture', 'check', 'fit'))
    action = parser.parse_args().action
    check(sha(MODEL) == SHA and sha(CACHE/'cal.npy') == CAL, 'input digest')
    build = ROOT/'build'
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        if action == 'capture':
            capture(Path(tmp))
        else:
            fit(Path(tmp), action == 'check')
    print(action, 'passed', rss(), 'KiB')


if __name__ == '__main__':
    main()
