"""Batched single-intervention validation. Use the NumPy ILP64 BLAS ABI."""
import ctypes as ct
import hashlib
from common import ROOT, ptr, weight, check, original, np
from core import gain, NAMES, rotate, signs, unpack

def start():
    global dll,cs
    blas=ct.CDLL(str(next((__import__('pathlib').Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas*.so'))))
    dll=ct.CDLL(str(ROOT/'build/sweep.so'))
    check(dll.setup(blas.scipy_cblas_sgemm64_,8)==1,'oracle storage')
    angle=np.arange(128,dtype='f4')[:,None]*(1/(np.float32(100000)**(np.arange(32,dtype='f4')/32)))
    cs=np.concatenate([np.cos(angle),np.sin(angle)],axis=1)

def layer(x,l,method=None,selected=None):
    w=[rotate(unpack(method,l,n),signs(l,n),True) if n==selected else original(l,n) for n in NAMES]
    dll.block(ptr(x),ptr(cs),ptr(gain(l,'input')),ptr(gain(l,'post_attention')),*map(ptr,w))
    return x

def score(x,ids,e):
    loss=np.empty((32,127),'f8')
    g=weight('model.norm.weight')
    dll.losses(ptr(x),ptr(e),ptr(g),ptr(ids),ptr(loss))
    check(np.isfinite(loss).all(),'intervention NLL')
    return dict(ppl=np.exp(loss.mean()),nll=loss.mean(),seq_nll=loss.mean(axis=1).tolist(),
                tokens=loss.size,token_loss_sha256=hashlib.sha256(loss).hexdigest())

def bind_worker(i):
    check(0<=i<8,'worker slot')
    dll.bind_worker(i)
