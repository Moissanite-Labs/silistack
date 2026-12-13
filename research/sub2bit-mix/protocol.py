"""Bind model bytes, algorithms and data before a single test traversal."""
import json
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import CACHE, MODEL, ROOT, RESULTS, check, np, path, weight, sha, rss, writejson
from inputs import BASELINES, FILES, inputs
from core import forward,score,mapping,offset
from solver import SHAPES, BUDGETS, NAMES, E, S, W, COMMON, make_plans, account, size

LOCK=ROOT/'registration.json'
VAL=RESULTS/'validation'
TEST=RESULTS/'test'
FIXED=['fp32',*BASELINES]
MIX=[letter+str(b) for letter in 'fso' for b in BUDGETS]+['d235','r225']
ALL=FIXED+MIX
SOURCES=['DESIGN.md','common.py','solver.py','adapt.py','core.py','inputs.py','protocol.py',
         'fisher.py','fast.py','fast.c','oracle.py','polar.py','q2.py','rotation.py','rotate.c',
         'high/fit.c','high/fit.py','low/encode.c','low/rebuild.py','statistics_mix.py','Makefile']

def read(p):
    return json.loads(p.read_text())

def stream(name):
    return MODEL if name=='fp32' else path(name)

def evaluate(folder,name,ids,emb,teacher=None,selected=None):
    label=name if selected is None else name+'-'+selected
    dest=folder/(label+'.json')
    check(not dest.exists(),label+' already scored')
    start=time.monotonic()
    h=forward(ids,emb,name,selected)
    obs=score(h,ids,emb,teacher)
    if teacher is None:
        del obs['kl']
    obs.update(name=name,selected=selected,sha256=sha(stream(name)),rss_kib=rss())
    if name=='fp32':
        check(round(obs['ppl'],5)==(37.89682 if folder==TEST else 36.90742),'teacher likelihood')
    writejson(dest,obs)
    print(folder.name,label,round(obs['ppl'],6),rss(),round(time.monotonic()-start,2),flush=True)
    return h

def validate(names):
    check(not LOCK.exists() and not TEST.exists(),'already registered')
    check(sha(CACHE/'val.npy')==FILES['val'],'val file')
    ids=np.load(CACHE/'val.npy')
    emb=weight('model.embed_tokens.weight')
    VAL.mkdir(exist_ok=True)
    teacher_file=CACHE/'validation-hidden.npy'
    if not (VAL/'fp32.json').exists():
        teacher=evaluate(VAL,'fp32',ids,emb)
        np.save(teacher_file,teacher)
    else:
        teacher=np.load(teacher_file)
    for name in names:
        if name=='families':
            for n in NAMES:
                evaluate(VAL,'f235',ids,emb,teacher,n)
        elif name!='fp32':
            check(name in ALL,name)
            evaluate(VAL,name,ids,emb,teacher)

def wire_for(method):
    if method in MIX:
        tags,_=mapping(method)
        return account(list(tags))
    if method=='q2k':
        blocks=sum(m*((k+255)//256) for m,k in SHAPES.values())*30
        code,scale=64*blocks,20*blocks
    elif method=='fp32':
        code,scale=4*W,0
    else:
        code=W//4
        scale={'p-small-32':W//16,'p-tuned-64':W//32,'int2ws':622080}[method]
    return dict(linear=code+scale,total=code+scale+COMMON,code_bytes=code,scale_bytes=scale,
                header=0,bpw=8*(code+scale)/W)

def validate_mixed(name,plan):
    tags,positions=mapping(name)
    check(list(tags)==plan['tags'] and wire_for(name)==plan['wire'],'allocation mismatch')
    pack=read(RESULTS/(name+'.fit.json'))
    base=path(name).with_suffix('.base')
    check(pack['sha256']==sha(path(name)) and pack['base_sha256']==sha(base),'fit identity')
    with path(name).open('rb') as f, base.open('rb') as b:
        check(f.read(210)==b.read(210),'tags')
        for j,(t,pos) in enumerate(zip(tags,positions,strict=True)):
            n=NAMES[j%7]
            m,k=SHAPES[n]
            count=m*k*(2+(t==2))//8
            check(f.tell()==b.tell()==pos,'mixed position')
            with path((S if name.startswith('s') else E)[t]).open('rb') as src:
                src.seek(offset(t,j//7,n))
                check(src.read(count)==b.read(count)==f.read(count),'codes changed')
                nb=size(t,n)-count
                check(src.read(nb)==b.read(nb),'initial scales changed')
            sc=np.frombuffer(f.read(nb),'<f2')
            check(np.isfinite(sc).all() and sc.min()>0,'stored scale')
        check(f.read(1)==b.read(1)==b'','mixed length')

def manifest():
    check(read(RESULTS/'inputs.json')==inputs(),'input drift')
    plans={}
    for method in ('fisher','oracle'):
        raw=read(RESULTS/(method+'.json'))
        for name,h in raw['packs'].items():
            check(h==sha(path(name)),name)
        ref=make_plans(raw,method=='oracle')
        check(ref==read(RESULTS/(method+'_plans.json')),'plan drift')
        plans.update(ref)
    plans['r225']=plans['f225']
    check(read(RESULTS/'r225.fit.json')['base_sha256']==read(RESULTS/'f225.fit.json')['base_sha256'],'step ablation')
    check(set(plans)==set(MIX),'incomplete plans')
    arms={}
    for name in ALL:
        if name in MIX:
            validate_mixed(name,plans[name])
        obs=read(VAL/(name+'.json'))
        check(obs['sha256']==sha(stream(name)) and obs['tokens']==4064,'validation drift')
        wire=wire_for(name)
        check(name=='fp32' or wire['linear']==path(name).stat().st_size,'wire length')
        arms[name]=dict(wire=wire,sha256=obs['sha256'],val=obs['ppl'])
    for n in NAMES:
        check(read(VAL/('f235-'+n+'.json'))['sha256']==arms['f235']['sha256'],'intervention')
    return dict(primary='f235',relaxed='f250',arms=arms,order=ALL,
                gate='PPL < 55 at the stated cap and 32 strict paired wins over both uniform distilled controls, rate-matched scalar and Q2_K.',
                likelihood='FP32 activations, 32 disjoint 128-token windows, 127 causal labels each',
                interval='Paired log-ratio percentile bootstrap, 10000 window resamples, seed 812',
                sources={name:sha(ROOT/name) for name in SOURCES},
                observations={str(p.relative_to(ROOT)):sha(p) for p in
                              [*sorted(VAL.glob('*.json')),*[RESULTS/(s+'.json') for s in
                               ('inputs','high','oracle','fisher','oracle_plans','fisher_plans')],
                               *[RESULTS/(m+'.fit.json') for m in MIX]]})

def freeze():
    check(not LOCK.exists() and not TEST.exists(),'already locked')
    writejson(LOCK,manifest())
    print('Registration',sha(LOCK))

def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args])

def test():
    check(not TEST.exists(),'test traversal already started')
    info=read(LOCK)
    check(info==manifest(),'registration drift')
    commit=git('log','-1','--format=%H','--','registration.json').decode().strip()
    for name in [*info['sources'],*info['observations'],'registration.json']:
        check(git('show',commit+':'+name)==(ROOT/name).read_bytes(),'uncommitted '+name)
    TEST.mkdir()
    writejson(TEST/'seal.json',dict(registration=sha(LOCK),commit=commit))
    ids=np.load(CACHE/'eval.npy')
    emb=weight('model.embed_tokens.weight')
    from concurrent.futures import ThreadPoolExecutor
    def once(name):
        check(sha(stream(name))==info['arms'][name]['sha256'],'changed after sealing')
        evaluate(TEST,name,ids,emb)
    once(info['order'][0])
    # Independent jobs share only immutable inputs. The output files are
    # disjoint and each listed model is submitted exactly once.
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(once,info['order'][1:]))
    print('Complete',rss())

if __name__=='__main__':
    if sys.argv[1]=='val':
        validate(sys.argv[2:] or [*ALL,'families'])
    else:
        {'freeze':freeze,'test':test}[sys.argv[1]]()
