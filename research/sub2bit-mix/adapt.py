"""End-to-end scale fitting using the calibration windows only.

Each matrix is expanded for one multiplication. The reverse pass rematerializes
it from integer codes just before taking its scale gradient.
"""
import sys
import time
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import CACHE, RESULTS, MODEL, SHA, weight, check, path, sha, rss, writejson, np
from core import codes, offset, gain, rotate, signs
from solver import W, NAMES, E, S, size, make_plans, SHAPES
from fisher import normalize, attend

def plans(oracle):
    name='oracle' if oracle else 'fisher'
    source=RESULTS/(name+'.json')
    profile=json.loads(source.read_text())
    for method in E if oracle else E+S:
        check(profile['packs'][method]==sha(path(method)),method)
    data=make_plans(profile,oracle)
    writejson(RESULTS/(name+'_plans.json'),data)
    return data

def pack(name,plan):
    tags=plan['tags']
    streams=S if name.startswith('s') else E
    raw=path(name).with_suffix('.base')
    with raw.open('xb') as f:
        f.write(bytes(tags))
        for j,t in enumerate(tags):
            n=NAMES[j%7]
            with path(streams[t]).open('rb') as src:
                src.seek(offset(t,j//7,n))
                f.write(src.read(size(t,n)))
    check(raw.stat().st_size==plan['wire']['linear'],'size')
    return raw

class Projection:
    def __init__(self,f,j,t,scalar):
        n=NAMES[j%7]
        self.sign=signs(j//7,n)
        self.y,self.initial=codes(f,t,n,scalar)
        self.step=self.initial.copy()
        self.m,self.v,self.change=np.zeros((3,*self.step.shape),'f4')
        self.code_bytes=self.y.size*(2+(t==2))//8
        self.rate=(.007,.0045,.003)[t]

    def matrix(self):
        return (self.y*self.step[:,:,None]).reshape(len(self.y),-1)

    def forward(self,x):
        self.x=rotate(x,self.sign)
        return self.x@self.matrix().T

    def backward(self,dz,it):
        dx=rotate(dz@self.matrix(),self.sign,True)
        gw=(dz.T@self.x).reshape(self.y.shape)
        self.x=None
        gw*=self.y
        grad=gw.sum(axis=-1)*self.initial
        self.m*=.9
        self.m+=.1*grad
        self.v*=.98
        self.v+=.02*(grad*grad)
        rate=self.rate*(.1+.45*(1+np.cos(np.pi*(it-1)/32)))
        self.change-=np.float32(rate/(1-.9**it))*self.m/(np.sqrt(self.v/(1-.98**it))+1e-8)
        np.clip(self.change,-.12,.12,out=self.change)
        self.step=self.initial*(1+self.change)
        return dx

def block(x,l,p):
    u,before=normalize(x,gain(l,'input'))
    a,att=attend(*(p[n].forward(u) for n in 'qkv'),128)
    mid=x+p['o'].forward(a)
    h,after=normalize(mid,gain(l,'post_attention'))
    gate=p['gate'].forward(h)
    up=p['up'].forward(h)
    with np.errstate(over='ignore'):
        denom=1+np.exp(-gate)
    active=gate/denom
    out=mid+p['down'].forward(active*up)

    def reverse(grad,it):
        dp=p['down'].backward(grad,it)
        dh=p['gate'].backward(dp*up*(1+gate-active)/denom,it)
        dh+=p['up'].backward(dp*active,it)
        dm=grad+after(dh)
        da=p['o'].backward(dm,it)
        dq,dk,dv=att(da)
        du=p['q'].backward(dq,it)
        du+=p['k'].backward(dk,it)
        du+=p['v'].backward(dv,it)
        return dm+before(du)
    return out,reverse

def distill(x,target,table,last):
    x,back=normalize(x,last)
    loss=0.
    grad=np.empty_like(x)
    for i in range(0,128,32):
        sl=slice(i,i+32)
        z=x[sl]@table.T
        t=target[sl]@table.T
        t-=t.max(axis=1,keepdims=True)
        z-=z.max(axis=1,keepdims=True)
        diff=t-z
        np.exp(t,out=t)
        np.exp(z,out=z)
        a,b=t.sum(axis=1,keepdims=True),z.sum(axis=1,keepdims=True)
        t/=a
        z/=b
        loss+=np.sum(np.log(b)-np.log(a),dtype='f8')+np.sum(t*diff,dtype='f8')
        z-=t
        grad[sl]=z@table
    check(np.isfinite(loss) and loss>0,'teacher divergence')
    return loss/128,back(grad/128)

def fit(name,plan):
    start=time.monotonic()
    raw=pack(name,plan)
    tags=plan['tags']
    with raw.open('rb') as f:
        check(f.read(210)==bytes(tags),'tags')
        matrices=[Projection(f,j,t,name.startswith('s')) for j,t in enumerate(tags)]
        check(f.read(1)==b'','trailing data')
    if name=="r225":
        for matrix in matrices:
            matrix.rate*=.5
    layers=[dict(zip(NAMES,matrices[j:j+7],strict=True)) for j in range(0,210,7)]
    targets=np.load(CACHE/'cal.teacher.npy').reshape(32,128,576)
    table=weight('model.embed_tokens.weight')
    last=weight('model.norm.weight')
    ids=np.load(CACHE/'cal.npy')
    losses=[]
    for it,i in enumerate(np.random.default_rng(37).permutation(32),1):
        stack=[]
        x=table[ids[i]]
        for l,p in enumerate(layers):
            x,reverse=block(x,l,p)
            stack.append(reverse)
        kl,grad=distill(x,targets[i],table,last)
        losses.append(kl)
        while stack:
            grad=stack.pop()(grad,it)
        print(name,it,round(kl,6),rss(),round(time.monotonic()-start,1),flush=True)
    dest=path(name)
    with raw.open('rb') as f, dest.open('xb') as out:
        out.write(f.read(210))
        for p in matrices:
            out.write(f.read(p.code_bytes))
            count=p.step.size*2
            check(len(f.read(count))==count,'scale truncation')
            sc=(p.step*32).astype('<f2')
            check(np.isfinite(sc).all() and sc.min()>0,'scale overflow')
            sc.tofile(out)
        check(f.read(1)==b'' and out.tell()==plan['wire']['linear'],'store')
    writejson(RESULTS/(name+'.fit.json'),dict(sha256=sha(dest),base_sha256=sha(raw),
              bytes=dest.stat().st_size,calibration_kl=losses,rss_kib=rss()))

if __name__=='__main__':
    check(sha(MODEL)==SHA,'weights')
    check(sha(CACHE/'cal.npy')=='2da41610d7ef274e0f8552407bbe3ff43f9b69539a1ab7d2a737e09c0012c5e5','calibration')
    check(sha(CACHE/'cal.teacher.npy')=='12b5c1422ebd8140331a59b8c6057c41ffe83efde76492222d74b29740753c3f','teacher')
    data=plans(sys.argv[1].startswith('o'))
    if "r225" in sys.argv[1:]:
        data["r225"]=data["f225"]
    for arm in sys.argv[1:]:
        fit(arm,data[arm])
