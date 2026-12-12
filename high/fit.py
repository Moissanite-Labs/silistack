"""Three-bit, parity-punctured E8 and a rate-matched scalar control."""
# SPDX-License-Identifier: Apache-2.0
# Adapted from the block feedback fitter. Both arms share all metric updates.
import ctypes as ct
import functools
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CACHE, MODEL, RESULTS, ROOT, SHA, SHAPES, check, original, ptr, rss, sha, writejson
from rotation import SOURCES, basis, gram


def decode(raw, scalar=False):
    """Decode little-endian triples directly, without a dictionary."""
    packet = np.frombuffer(raw, 'u1').reshape(-1, 3).astype('u4')
    word = packet[:, 0] | (packet[:, 1] << 8) | (packet[:, 2] << 16)
    n = ((word[:, None] >> (3*np.arange(8, dtype='u4'))) & 7).astype('i1')
    if scalar:
        return (2*n - 7).ravel()
    c = n[:, 7:8] & 1
    n[:, 7] ^= np.bitwise_xor.reduce(n, axis=1) & 1
    return (4*n + 2*c - 15).ravel()


def pack(y, scalar=False):
    v = y.reshape(-1, 8)
    if scalar:
        n = (v+7)//2
    else:
        n = (v+15)//4
        check(not np.any(n.sum(axis=1) & 1), 'even coordinate sum')
        n[:, 7] |= 1
        n[:, 7] -= 1 - (((v[:, 0]+15)//2) & 1)
    word = (n.astype('u4') << (3*np.arange(8, dtype='u4'))).sum(1, dtype='<u4')
    raw = word.view('u1').reshape(-1, 4)[:, :3].copy()
    check(np.array_equal(decode(raw, scalar), y.ravel()), 'code roundtrip')
    return raw


@functools.cache
def dll():
    lib = ct.CDLL(str(ROOT/'build/high.so'))
    lib.normal.restype = None
    return lib


def factors(h,block=8,conditional=False):
    k=len(h)
    c=h if conditional else np.linalg.cholesky(h)
    idx=np.arange(k//block)
    v=c.reshape(k//block,block,k//block,block)
    diag=v[idx,:,idx,:]
    inv=np.linalg.inv(diag)
    f=np.empty((k//8,k,8),'f4')
    for j in idx:
        sl=slice(j*block,(j+1)*block)
        tile=c[:,sl]@inv[j]
        tile[sl]=0
        f[j*block//8:(j+1)*block//8]=tile.reshape(k,-1,8).transpose(1,0,2)
    return f

def scale_fit(w,y,h,wh,initial):
    m,k=w.shape
    n=initial.shape[1]
    g=k//n
    lhs=np.empty((n,n,m),'f4')
    yt=np.ascontiguousarray(y.T,'f4')
    dll().normal(m,k,g,ptr(h),ptr(yt),ptr(lhs))
    lhs=np.ascontiguousarray(lhs.transpose(2,0,1),'f8')
    rhs=(wh*y).reshape(m,n,g).sum(axis=2,dtype='f8')
    # Small proximal term protects near-singular scale directions.
    idx=np.arange(n)
    eps=1e-5*lhs[:,idx,idx].mean(axis=1,keepdims=True)
    lhs[:,idx,idx]+=eps
    opt=np.linalg.solve(lhs,(rhs+eps*initial)[:,:,None])[:,:,0]
    opt=np.clip(opt,initial*.25,initial*2)
    prev=initial.astype('f8')
    delta=np.einsum('ij,ij->i',opt-prev,np.einsum('ijk,ik->ij',lhs,opt+prev)-2*(rhs+eps*prev))
    return np.where((delta<0)[:,None],opt,prev).astype('f4')

def init(w,g,factor):
    rms=np.sqrt(np.mean(w.reshape(len(w),-1,g)**2,axis=-1,dtype='f8'))
    return np.maximum(rms*factor,2.**-28).astype('f4')

def metric(layer, name):
    file = CACHE/'grams'/f'cal.{layer}.{SOURCES[name]}.npy'
    a = gram(np.load(file)[:-1].astype('f8'), layer, name, 'r', 128)
    a = (a+a.T)*.5
    a.flat[::len(a)+1] += 1e-4
    return a.astype('f4'), factors(a), factors(a, conditional=True)


def solve(w, h, wh, f, conditional, scalar):
    y = np.empty_like(w, dtype='i1')
    s = init(w, 64, .296 if scalar else .15)
    for revisit in (False, True, True):
        ok = dll().encode(*w.shape, 64, int(scalar), ptr(w), ptr(s),
                          ptr(conditional if revisit else f), ptr(y),
                          ptr(h) if revisit else None)
        check(ok == 1, 'block geometry')
        s = scale_fit(w, y, h, wh, s)
    sc = (32*s).astype('<f2')
    check(np.all(np.isfinite(sc)) and sc.min() > 0, 'scale range')
    return pack(y, scalar), sc


def fit():
    start = time.monotonic()
    check(sha(MODEL) == SHA, 'checkpoint digest')
    digest = hashlib.sha256()
    for file in sorted((CACHE/'grams').glob('cal.*.npy')):
        digest.update(file.read_bytes())
    check(digest.hexdigest() == '5f1de4903ba8f7d9d7744a942db829c4b91d7b7f27f8f2ff8a72c62c0ea070fb',
          'calibration digest')
    paths = [CACHE/'e3.bin', CACHE/'s3.bin']
    with paths[0].with_suffix('.part').open('wb') as e, paths[1].with_suffix('.part').open('wb') as s:
        for layer in range(30):
            for name, shape in SHAPES.items():
                w = basis(original(layer, name), layer, name, 'r', 128)
                check(w.shape == shape and w.dtype == np.float32, 'model shape')
                if name == SOURCES[name]:
                    h, f, conditional = metric(layer, name)
                wh = w@h
                for file, scalar in [(e, False), (s, True)]:
                    data, scales = solve(w, h, wh, f, conditional, scalar)
                    data.tofile(file)
                    scales.tofile(file)
            print(layer, round(time.monotonic()-start, 1), rss(), flush=True)
    record = {'rss_kib': rss(), 'cal_gram_sha256': digest.hexdigest()}
    for path in paths:
        temp = path.with_suffix('.part')
        check(temp.stat().st_size == 30*sum(m*k for m, k in SHAPES.values())*13//32,
              'stream length')
        temp.replace(path)
        record[path.stem] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
    writejson(RESULTS/'high.json', record)


if __name__ == '__main__':
    fit()
