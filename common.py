# SPDX-License-Identifier: Apache-2.0
# Offline mixed-format edition. See NOTICE.
"""Fixed, headerless payload layout for the pinned checkpoint."""
import ctypes as ct
from solver import SHAPES
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'cache'
MODEL = CACHE/'model.safetensors'
RESULTS = ROOT/'results'
SHA = '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'

def check(cond, msg):
    if not cond:
        raise ValueError(msg)

check(os.environ.get('HF_HUB_OFFLINE')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and sys.flags.isolated and
      sys.dont_write_bytecode, 'use CUDA_VISIBLE_DEVICES="" and -I -B')

def rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    check(peak < 1258291, 'RSS exceeded')
    return peak

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def writejson(path, info):
    path.write_text(json.dumps(info, sort_keys=True, indent=2, allow_nan=False)+'\n')

with MODEL.open('rb') as f:
    HEADER = json.loads(f.read(struct.unpack('<Q',f.read(8))[0]))
    OFFSET = f.tell()

def weight(key):
    h = HEADER[key]
    check(h['dtype']=='BF16', key)
    with MODEL.open('rb') as f:
        f.seek(OFFSET+h['data_offsets'][0])
        w = np.fromfile(f,'<u2', np.prod(h['shape'])).reshape(h['shape']).astype('<u4')
    w <<= 16
    return w.view('<f4')

def original(layer, name):
    group = 'self_attn' if name in ('q','k','v','o') else 'mlp'
    return weight(f'model.layers.{layer}.{group}.{name}_proj.weight')

def path(method):
    return CACHE/(method+'.bin')

def projection(method,layer,name):
    check(method in ('int2ws','q2k'),'control type')
    def shape(m,k):
        return (m,k//4,m) if method=='int2ws' else (m,84*((k+255)//256),0)
    sizes=[r*(s+4*(n>0)) for r,s,n in map(lambda z:shape(*z),SHAPES.values())]
    m,s,r=shape(*SHAPES[name])
    with path(method).open('rb') as f:
        f.seek(layer*sum(sizes)+sum(sizes[:list(SHAPES).index(name)]))
        data=np.fromfile(f,'u1',m*s).reshape(m,s)
        scales=np.fromfile(f,'<f4',r)
    check(scales.size==r,'short read')
    return data,scales

def ptr(x):
    check(x.flags.c_contiguous, 'array layout')
    return ct.c_void_p(x.ctypes.data)
