"""Independent dynamic program and structural checks. No weights needed."""
import numpy as np
import math
import re

NAMES=['q','k','v','o','gate','up','down']
ROWS=[576,192,192,576,1536,1536,576]*30
COLS=[576]*6+[1536]
COLS*=30
W=106168320
CAPS=[205,225,235,250,275]
E=['p-half','p64','e3']

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def digest(x):
    check(type(x)==str and re.fullmatch('[0-9a-f]{64}',x),'digest')

def peak(row):
    value=row['rss_kib']
    check(type(value)==int and 0<value<1258291,'memory')

def validate_profile(f):
    peak(f)
    check(len(f['rows'])==210 and f['cal_sha256']=='3ad26b10d6cbc5fd34818a16a10a3be0c6c076e013fb9fc5e7378ead0d06f8ac','cal')
    check([x['layer'] for x in f['derivative_checks']]==[0,15,29] and
          all(0<=x['relative_error']<1e-6 for x in f['derivative_checks']),'derivatives')
    check(set(f['packs'])==set(E+['s-half','s64','s3']),'tier set')
    for s in f['packs'].values():
        digest(s)
    for j,row in enumerate(f['rows']):
        check((row['layer'],row['name'])==(j//7,NAMES[j%7]),'order')
        check(row['kurtosis']>=1 and 0<row['top_permille_energy']<=1,'tail')
        for prefix in ['','scalar_']:
            for key in ['diagonal','coupled','fisher','mse']:
                v=row[prefix+key]
                check(len(v)==3 and all(math.isfinite(z) and z>0 for z in v),'proxy')

def scores_from_oracle(o,f):
    peak(o)
    check(o['packs']=={s:f['packs'][s] for s in E},'oracle tiers')
    ref=o['reference']
    check(ref['tokens']==4064 and abs(ref['ppl']-36.907416)<1e-4,'reference')
    check(len(ref['seq_nll'])==32 and abs(np.mean(ref['seq_nll'])-ref['nll'])<1e-12,'reference mean')
    check(len(o['rows'])==630,'sweep size')
    values=[]
    for j,row in enumerate(o['rows']):
        check((row['layer'],row['name'],row['method'])==(j//21,NAMES[(j//3)%7],E[j%3]),'sweep order')
        digest(row['token_loss_sha256'])
        check(len(row['seq_nll'])==32 and min(row['seq_nll'])>=0,'sweep labels')
        check(abs(np.mean(row['seq_nll'])-ref['nll']-row['delta'])<1e-12,'signed sensitivity')
        values.append(row['delta'])
    return np.reshape(values,(210,3))

def costs():
    # Bytes, derived from packet counts.
    return np.array([[16*m*(k//64)+4*m,18*m*(k//64),26*m*(k//64)]
                     for m,k in zip(ROWS,COLS,strict=True)])

def verify_plan(p,scores,budget,exact=None):
    tags=p['tags']
    check(len(tags)==210 and all(type(t)==int and 0<=t<=2 for t in tags),'tier range')
    c=costs()
    wire=p['wire']
    total=210+int(c[np.arange(210),tags].sum())
    check(total==wire['linear'] and total<=budget*W//800,'size')
    check(p['limit']==(budget*W//800 if exact is None else exact),'limit')
    check(exact is None or exact==total,'scalar budget')
    code=sum(m*k*(3 if t==2 else 2)//8 for m,k,t in zip(ROWS,COLS,tags,strict=True))
    check(wire['code_bytes']==code and wire['scale_bytes']==total-210-code and wire['header']==210,'component lengths')
    check(wire['counts']==[tags.count(t) for t in range(3)],'counts')
    check(wire['bpw']==8*total/W and wire['total']==total+113386752,'total')
    obj=sum(int(np.rint(scores[j,t]*1.e15)) for j,t in enumerate(tags))
    check(type(p['objective'])==int and obj==p['objective'],'primal')
    d=p['dual']
    price=d['price']
    check(math.isfinite(price) and price>=0,'price')
    lower=np.min(scores+price*c,axis=1).sum()+price*(210-p['limit'])
    check(abs(d['lower_bound']-lower)<1e-11 and lower<=obj/1.e15+1e-10,'dual')
    check(d['right_bytes']<=p['limit'] and (price==0 or d['left_bytes']>p['limit']),'bracket')

def verify_optima(plans,values,exact=False):
    """Reverse matrix order. Keep min cost only, no witnesses or backpointers."""
    c=costs()//384
    delta=c-c[:,0:1]
    base=int(costs()[:,0].sum())+210
    cap=max(p['limit'] for p in plans)
    length=(cap-base)//384+1
    prev=np.full(length,2**62,'i8')
    prev[0]=0
    for k in reversed(range(210)):
        tmp=np.full((3,length),2**62,'i8')
        for t,shift in enumerate(delta[k]):
            if shift<length:
                tmp[t,shift:]=prev[:length-shift]+int(np.rint(values[k,t]*1.e15))
        prev=tmp.min(axis=0)
    for p in plans:
        stop=(p['limit']-base)//384
        target=prev[stop] if exact else prev[:stop+1].min()
        check(int(target)==p['objective'],'independent optimum')

def all_plans(f,o,fp,op):
    validate_profile(f)
    values=scores_from_oracle(o,f)
    check(set(fp)=={a+str(b) for b in CAPS for a in 'fs'}|{'d235'},'F arms')
    check(set(op)=={'o'+str(b) for b in CAPS},'O arms')
    for prefix,key in [('f','coupled'),('s','scalar_coupled'),('d','diagonal'),('o',None)]:
        mat=values if key is None else np.array([r[key] for r in f['rows']])
        group=[]
        for budget in ([235] if prefix=='d' else CAPS):
            p=(op if prefix=='o' else fp)[prefix+str(budget)]
            exact=fp['f'+str(budget)]['wire']['linear'] if prefix=='s' else None
            verify_plan(p,mat,budget,exact)
            group.append(p)
        verify_optima(group,mat,prefix=='s')

def verify_loss(r,expected,name,selected=None):
    peak(r)
    check(r['name']==name and r['selected']==selected and r['sha256']==expected,'method identity')
    digest(r['token_loss_sha256'])
    a=r['seq_nll']
    check(len(a)==32 and r['tokens']==4064 and all(math.isfinite(v) and v>=0 for v in a),'labels')
    check(abs(math.fsum(a)/32-r['nll'])<1e-12,'mean')
    check(math.isclose(math.exp(r['nll']),r['ppl'],rel_tol=1e-12),'perplexity')
