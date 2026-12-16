"""Exact multiple-choice knapsack on byte increments, with a dual bound."""
import math
import numpy as np

SHAPES = dict(q=(576,576), k=(192,576), v=(192,576), o=(576,576),
              gate=(1536,576), up=(1536,576), down=(576,1536))
NAMES=list(SHAPES)
N=210
W=30*sum(m*k for m,k in SHAPES.values())
E=('p-half','p64','e3')
S=('s-half','s64','s3')
BUDGETS=(205,225,235,250,275)
UNIT=10**15
COMMON=4*(49152+61)*576

def size(tier,n):
    m,k=SHAPES[n]
    return m*k*(2+(tier==2))//8+2*m*(2 if tier==0 else k//64)

COST=np.array([[size(t,n) for t in range(3)] for n in NAMES]*30)
BASE=int(COST[:,0].sum())+N
STEP=math.gcd(*(COST-COST[:,0:1]).ravel())

def account(tags):
    if len(tags)!=N or any(type(t)!=int or not 0<=t<=2 for t in tags):
        raise ValueError('invalid tags')
    codes=scales=0
    for n,t in zip(NAMES*30,tags,strict=True):
        m,k=SHAPES[n]
        codes+=m*k*(2+(t==2))//8
        scales+=2*m*(2 if t==0 else k//64)
    linear=codes+scales+N
    return dict(code_bytes=codes,scale_bytes=scales,header=N,linear=linear,
                bpw=linear*8/W,total=linear+COMMON,counts=[tags.count(t) for t in range(3)])

def dual(scores,limit):
    """Evaluate the lower envelope at the capacity crossing."""
    def point(lam):
        y=scores+lam*COST
        idx=y.argmin(axis=1)
        return int(COST[np.arange(N),idx].sum())+N,float(y.min(1).sum()+lam*(N-limit))
    lo,hi=0.,1.
    for _ in range(90):
        mid=(lo+hi)/2
        if point(mid)[0]>limit:
            lo=mid
        else:
            hi=mid
    return dict(price=lo,lower_bound=point(lo)[1],left_bytes=point(lo)[0],right_bytes=point(hi)[0])

def optimize(values,limits,exact=False):
    scores=np.asarray(values,'f8')
    if scores.shape!=(N,3) or not np.isfinite(scores).all() or np.abs(scores).max(axis=1).sum()>2000:
        raise ValueError('invalid distortions')
    if min(limits)<BASE or max(limits)>int(COST[:,2].sum())+N:
        raise ValueError('budget')
    costs=(COST-COST[:,0:1])//STEP
    ub=(max(limits)-BASE)//STEP
    inf=2**62
    v=np.full(ub+1,inf,dtype='i8')
    v[0]=0
    choices=np.zeros((N,ub+1),'u1')
    obj=np.rint(scores*UNIT).astype('i8')
    for j,(row,price) in enumerate(zip(obj,costs,strict=True)):
        w=v+row[0]
        for t in (1,2):
            c=price[t]
            if c>ub:
                continue
            trial=v[:-c]+row[t]
            improve=trial<w[c:]
            choices[j,c:][improve]=t
            np.minimum(w[c:],trial,out=w[c:])
        v=w
    results=[]
    for limit in limits:
        cap=(limit-BASE)//STEP
        key=cap if exact else int(v[:cap+1].argmin())
        if v[key]>inf//2 or (exact and BASE+STEP*key!=limit):
            raise ValueError('unreachable budget')
        tags=[0]*N
        k=key
        for j in reversed(range(N)):
            tags[j]=int(choices[j,k])
            k-=costs[j,tags[j]]
        wire=account(tags)
        if k or wire['linear']!=BASE+STEP*key or int(obj[np.arange(N),tags].sum())!=v[key]:
            raise ValueError('traceback')
        cert=dual(scores,limit)
        if v[key]/UNIT+1e-10<cert['lower_bound']:
            raise ValueError('dual gap')
        results.append(dict(tags=tags,limit=limit,objective=int(v[key]),dual=cert,wire=wire))
    return results

def make_plans(data,oracle=False):
    if oracle:
        lookup={(r['layer'],r['name'],r['method']):r['delta'] for r in data['rows']}
        if len(lookup)!=N*3:
            raise ValueError('incomplete interventions')
        values=[[lookup[l,n,m] for m in E] for l in range(30) for n in NAMES]
    else:
        if [(r['layer'],r['name']) for r in data['rows']]!=[(l,n) for l in range(30) for n in NAMES]:
            raise ValueError('profile order')
        values=[r['coupled'] for r in data['rows']]
    bounds=[W*b//800 for b in BUDGETS]
    result={}
    fitted=optimize(values,bounds)
    for b,p in zip(BUDGETS,fitted,strict=True):
        result[('o' if oracle else 'f')+str(b)]=p
    if not oracle:
        matched=[p['wire']['linear'] for p in fitted]
        controls=optimize([r['scalar_coupled'] for r in data['rows']],matched,exact=True)
        for b,p in zip(BUDGETS,controls,strict=True):
            result['s'+str(b)]=p
        result['d235']=optimize([r['diagonal'] for r in data['rows']],[W*235//800])[0]
    return result
