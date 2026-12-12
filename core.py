# SPDX-License-Identifier: Apache-2.0
# Offline mixed-format edition. See NOTICE.
"""Streaming evaluation. All activations for likelihoods are FP32."""
import ctypes as ct
import hashlib
from functools import cache
from common import ROOT, CACHE, SHAPES, weight, path, original, check, ptr, np, projection
from rotation import signs
import polar
import q2

from solver import E, S, NAMES, W, N, size

def offset(tier,l,n):
    sizes = [size(tier,key) for key in SHAPES]
    return sum(sizes)*l + sum(sizes[:NAMES.index(n)])

def codes(f,tier,n,scalar):
    m,k=SHAPES[n]
    count=m*k*(2+(tier==2))//8
    buf=np.fromfile(f,'u1',count)
    sc=np.fromfile(f,'<f2',(size(tier,n)-count)//2).reshape(m,-1)
    check(np.isfinite(sc).all() and sc.min()>0,'scales')
    if tier==2:
        raw=buf.reshape(-1,3).astype('u4')
        word=raw[:,0]+256*raw[:,1]+65536*raw[:,2]
        y=((word[:,None]>>(3*np.arange(8,dtype='u4')))&7).astype('i1')
        if scalar:
            y=y*2-7
        else:
            c=y[:,7:8]&1
            y[:,7]^=y.sum(axis=1,dtype='i1')&1
            y=y*4+2*c-15
    else:
        y=polar.decode(buf.reshape(m,-1),scalar)
    return y.reshape(*sc.shape,-1),sc.astype('f4')/32

def unpack(method,l,n):
    if method=='int2ws':
        buf,s=projection(method,l,n)
        return polar.decode(buf,True)*(s[:,None]/32)
    if method=='q2k':
        return q2.unpack(projection(method,l,n)[0],SHAPES[n][1])
    if method in ('p-tuned-64','p-small-32'):
        return polar.weights(method,l,n)
    if method in E+S:
        tier=(E+S).index(method)%3
        pos=offset(tier,l,n)
        scalar=method in S
    else:
        tiers,positions=mapping(method)
        j=l*7+NAMES.index(n)
        tier,pos=tiers[j],positions[j]
        scalar=method.startswith('s')
    with path(method).open('rb') as f:
        f.seek(pos)
        y,s=codes(f,tier,n,scalar)
    return (y*s[:,:,None]).reshape(SHAPES[n])

@cache
def mapping(method):
    with path(method).open('rb') as f:
        tags=f.read(N)
    check(len(tags)==N and max(tags)<3,'tags')
    p=N
    positions=[]
    for t,n in zip(tags,NAMES*30,strict=True):
        positions.append(p)
        p+=size(t,n)
    check(path(method).stat().st_size==p,'wire size')
    return tags,positions

@cache
def rotlib():
    return ct.CDLL(str(ROOT/'build/batch.so'))

def rotate(x,s,inverse=False):
    x=np.ascontiguousarray(x)
    out=np.empty_like(x)
    rotlib().transform(*x.shape,128,ptr(x),ptr(s),int(inverse),ptr(out))
    return out

def norm(x,w):
    return (x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-5))*w

def attention(q,k,v,length):
    theta=1/(np.float32(100000.)**(np.arange(0,64,2,dtype='f4')/64))
    theta=np.arange(length,dtype='f4')[:,None]*theta
    c,s=np.cos(theta),np.sin(theta)
    def heads(x,h):
        return x.reshape(-1,length,h,64).transpose(0,2,1,3)
    def rope(x):
        a,b=x[:,:,:,:32],x[:,:,:,32:]
        return np.concatenate([a*c-b*s,b*c+a*s],axis=-1)
    q=rope(heads(q,9))
    k=np.repeat(rope(heads(k,3)),3,axis=1)
    v=np.repeat(heads(v,3),3,axis=1)
    z=q@k.swapaxes(-1,-2)
    z*=0.125
    z+=np.triu(np.full((length,length),-np.inf,'f4'),1)
    z-=z.max(axis=-1,keepdims=True)
    np.exp(z,out=z)
    z/=z.sum(axis=-1,keepdims=True)
    return (z@v).transpose(0,2,1,3).reshape(-1,576)


@cache
def gain(l,which):
    return weight(f'model.layers.{l}.{which}_layernorm.weight')

def layer(x,l,method='fp32',selected=None):
    def linear(u,n):
        if method=='fp32' or (selected is not None and n!=selected):
            return u@original(l,n).T
        if method not in ('q2k','int2ws'):
            u=rotate(u,signs(l,n))
        return u@unpack(method,l,n).T
    h=norm(x,gain(l,'input'))
    a=attention(linear(h,'q'),linear(h,'k'),linear(h,'v'),128)
    x+=linear(a,'o')
    h=norm(x,gain(l,'post_attention'))
    g=linear(h,'gate')
    with np.errstate(over='ignore'):
        g/=1+np.exp(-g)
    g*=linear(h,'up')
    x+=linear(g,'down')
    check(np.isfinite(x).all(),f'nonfinite state {l}')
    return x

def forward(ids,embedding,method='fp32',selected=None):
    x=embedding[ids.reshape(-1)]
    for l in range(30):
        x=layer(x,l,method,selected)
    return norm(x,weight('model.norm.weight'))

def score(h,ids,embedding,teacher=None):
    losses=[]
    kl=[]
    for i,row in enumerate(ids):
        sl=slice(i*len(row),(i+1)*len(row))
        logits=h[sl]@embedding.T
        z=logits[:-1]
        z-=z.max(axis=1,keepdims=True)
        true=z[np.arange(len(row)-1),row[1:]].astype('f8')
        if teacher is not None:
            t=(teacher[sl]@embedding.T)[:-1]
            t-=t.max(axis=1,keepdims=True)
            # KL(P||Q) = E_P[t-z] + log Z_q - log Z_p.
            delta=t-z
            np.exp(t,out=t)
            norm_t=t.sum(axis=1,dtype='f8')
            part=(delta*t).sum(axis=1,dtype='f8')/norm_t-np.log(norm_t)
        np.exp(z,out=z)
        lz=np.log(z.sum(axis=1,dtype='f8'))
        losses.append(lz-true)
        if teacher is not None:
            kl.append(part+lz)
    loss=np.array(losses)
    check(np.isfinite(loss).all() and loss.shape==(32,127),'nll')
    return dict(nll=loss.mean(),ppl=np.exp(loss.mean()),tokens=loss.size,
                kl=float(np.mean(kl)) if kl else 0.,
                seq_nll=loss.mean(axis=1).tolist(),token_loss_sha256=hashlib.sha256(loss).hexdigest())

