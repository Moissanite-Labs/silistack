"""Verify the full public evidence package without model or dataset access."""
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from certify import check,digest,peak,all_plans,verify_loss,NAMES,CAPS,W
from report import observations,report,diagnosis,read,R
from mutations import run
from figure import render

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def pinned(reg):
    doc=read(R/'inputs.json')
    check(len(set().union(*doc['windows'].values()))==96 and all(len(x)==32 for x in doc['windows'].values()),'windows')
    check(doc['shared_spans']==0 and doc['distinct_spans']==10845,'overlap')
    check([doc['tokens'][s][:8] for s in ('cal','val','eval')]==['3ad26b10','327bcc47','1d570a1d'],'splits')
    check(doc['checkpoint']==reg['arms']['fp32']['sha256'],'reference digest')
    for group in ('sources','observations'):
        for name,d in reg[group].items():
            check(sha(ROOT/name)==d,'preregistered '+name)
    seal=read(R/'test/seal.json')
    check(seal['registration']==sha(ROOT/'registration.json') and len(bytes.fromhex(seal['commit']))==20,'preregistration')
    check(reg['primary']=='f235' and reg['relaxed']=='f250','gate')
    return seal

def verify():
    for p in ROOT.rglob('*.py'):
        if p.relative_to(ROOT).parts[0] in ('cache','build'):
            continue
        tree=ast.parse(p.read_text())
        check(not any(isinstance(n,ast.Assert) for n in ast.walk(tree)),'disabled check')
    reg,val,test=observations()
    seal=pinned(reg)
    f,o,fp,op=[read(R/(key+'.json')) for key in ('fisher','oracle','fisher_plans','oracle_plans')]
    all_plans(f,o,fp,op)
    high=read(R/'high.json')
    for k in ['e3','s3']:
        check(high[k]['sha256']==f['packs'][k] and high[k]['bytes']==43130880,'high stream')
    cross=read(R/'crosscheck.json')
    check(len(cross['rows'])==3,'cross-check')
    for c in cross['rows']:
        entry=next(z for z in o['rows'] if all(z[a]==c[a] for a in ['name','method','layer']))
        gap=float(np.max(np.abs(np.array(c['seq_nll'])-entry['seq_nll'])))
        check(gap==c['max_abs_window_nll'] and gap<1e-4,'arithmetic')
    plans=fp|op|{"r225":fp["f225"]}
    check(read(R/"r225.fit.json")["base_sha256"]==read(R/"f225.fit.json")["base_sha256"],"retry payload")
    native=read(R/'native.json')
    check(native['methods']['f235']['sha256']==reg['arms']['f235']['sha256'],'runtime model')
    fixed={'fp32':424673280,'p-tuned-64':29859840,'p-small-32':33177600,'int2ws':27164160,'q2k':43545600}
    names=set(fixed)|set(plans)
    check(len(reg['order'])==len(names) and names==set(reg['order'])==set(reg['arms']),'registered set')
    check({p.stem for p in (R/'test').glob('*.json')}==names|{'seal'},'single test set')
    for name in sorted(names):
        arm=reg['arms'][name]
        digest(arm['sha256'])
        if name in fixed:
            check(arm['wire']['linear']==fixed[name],'fixed payload')
        else:
            fit=read(R/(name+'.fit.json'))
            peak(fit)
            check(arm['wire']==plans[name]['wire'] and fit['bytes']==arm['wire']['linear'],'declared size')
            check(fit['sha256']==arm['sha256'] and len(fit['calibration_kl'])==32 and
                  all(math.isfinite(y) and y>0 for y in fit['calibration_kl']),'calibration')
        check(arm['wire']['bpw']==8*arm['wire']['linear']/W,'rate')
        for split in (val,test):
            verify_loss(split[name],arm['sha256'],name)
        check(arm['val']==val[name]['ppl'],'registered validation')
    check(round(test['fp32']['ppl'],5)==37.89682 and round(val['fp32']['ppl'],5)==36.90742,'baseline')
    for name,ppl in [('p-tuned-64',87.67),('p-small-32',82.12),('q2k',9050.78)]:
        check(abs(test[name]['ppl']-ppl)<.01,'control drift')
    for n in NAMES:
        y=read(R/'validation'/('f235-'+n+'.json'))
        verify_loss(y,reg['arms']['f235']['sha256'],'f235',n)
        check(y['kl']>=0,'family divergence')
    data,table=report()
    check((R/"frontier.svg").read_text()==render(),"plot data")
    for k,v in data.items():
        check(v==read(R/(k+'.json')),'comparison '+k)
    for b in CAPS:
        name='f'+str(b)
        expected=True
        for other in ['s'+str(b),'p-tuned-64','p-small-32','q2k']:
            wins=sum(u<v for u,v in zip(test[name]['seq_nll'],test[other]['seq_nll'],strict=True))
            check(data['decisions'][name]['wins'][other]==wins,'paired comparison')
            expected=expected and wins==32
        check(data['decisions'][name]['passed']==(expected and test[name]['ppl']<55),'gate')
    check((ROOT/'ACCURACY.md').read_text()==table and (ROOT/'DIAGNOSIS.md').read_text()==diagnosis(),'report replay')
    peaks=[]
    for file in R.rglob('*.json'):
        row=read(file)
        if 'rss_kib' in row:
            peak(row)
            peaks.append(row['rss_kib'])
    killed=run()
    check(read(R/'mutations.json')==killed,'semantic mutants')
    print('Allocation optima and score replay passed for',len(names),'registered models')
    print('Registration',seal['registration'])
    print('Rejected evidence mutations',len(killed),'Peak KiB',max(peaks))

if __name__=='__main__':
    verify()
