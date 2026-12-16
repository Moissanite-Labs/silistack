"""Offline audit of both native traces, source mutations and raw stage timings."""
# SPDX-License-Identifier: Apache-2.0
# Adapted for direct ranks and asset-free replay.
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from report import DEST, METHODS, THREADS, render

RESULTS=HERE.parent/'results'
WEIGHTS_SHA='80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'
CONTROLS={
    'p-tuned-64':'44a3a2e40ea52354bae1cf241fcb87a5e7dbef17dd64a4349f35fa49640389be',
    'q2k':'ae6771d67d5337c7f6b29149522fdfbf7a391e57dd8756bc8d841deac25d2ad1',
    'int2ws':'88b32531c0e70bc49525656e651c4b48b44a45d6e1614211d3a710cd14112b02',
}


def check(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def summary(ns):
    def quartiles(x):
        v=np.sort(x)
        q1=v[1]+(v[2]-v[1])/2
        q3=v[5]-(v[5]-v[4])/2
        return dict(median=v[3],q1=q1,q3=q3,iqr=q3-q1)
    ms=ns/1e6
    return dict(ms_per_token=quartiles(ms),tokens_per_second=quartiles(1000/ms))


def report(name):
    data=json.loads((RESULTS/(name+'.json')).read_text())
    check(0<data['rss_kib']<1258291,name+' peak RSS')
    if 'methods' in data:
        check(data['checkpoint_sha256']==WEIGHTS_SHA and set(data['methods'])==set(METHODS),name)
        check(data['prompt']==[1116,446],name+' prompt')
    return data


def verify_traces(assets):
    plain,san=report('native'),report('native_san')
    check(plain['asan_ubsan'] is False and san['asan_ubsan'] is True,'sanitizers')
    check(plain['methods']==san['methods'],'instrumented trace parity')
    counts=dict(raw=466560,rotated=293760,ticks=293760,step=360,logits=147456,ids=3)
    for name,row in plain['methods'].items():
        check(len(bytes.fromhex(row['sha256']))==32,name+' payload digest')
        if name in CONTROLS:
            check(row['sha256']==CONTROLS[name],name+' control')
        else:
            check(name=='f235' and row['sha256']==json.loads(
                (RESULTS/'f235.fit.json').read_text())['sha256'],'mixed payload')
        if assets:
            check(sha(HERE.parent/'cache'/(name+'.bin'))==row['sha256'],name+' payload')
        check(row['steps']==3 and row['projections']==210 and row['threads']==[1,8],name)
        check(row['compared_per_thread']==counts and set(row['hashes'])==set(counts),name)
        check(all(len(bytes.fromhex(x))==32 for x in row['hashes'].values()),name+' trace')
        check(row['max_ulp']==row['mismatches']==0,name+' parity')
    check((RESULTS/'native_sanity.txt').read_text()==
          'Shifted 65536, direct 110592, widths 576/1536, 3 tiers, 34560 dots, 0 mismatches\n',
          'sanitized C harness')
    return plain['methods']


def verify_mutants(traces):
    path=RESULTS/'native_mutants.json'
    data=json.loads(path.read_text())
    check(data['method']=='f235' and data['sha256']==traces['f235']['sha256'],'mutated payload')
    check(data['steps']==2 and data['threads']==[1,8],'mutant coverage')
    tree=ast.parse((HERE/'mutants.py').read_text())
    spec,=[ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
           and getattr(node.targets[0],'id',None)=='MUTATIONS']
    labels=set(spec)
    source=(HERE/'decode.c').read_text().replace('#include "planes.h"',(HERE/'planes.h').read_text())
    check(all(source.count(old)==1 and old!=new for old,new in spec.values()),'mutation sites')
    check(labels==set(data['killed']) and len(labels)==data['total']>=30,'mutant inventory')
    for label,outcome in data['killed'].items():
        check(set(outcome)=={'1','8'} and outcome['1']==outcome['8'],label)
        if label=='lost_publication':
            check(outcome['1']=='rejected unowned tile',label)
        else:
            check(outcome['1'] in ('raw','rotated','ticks','step','logits','ids'),label)
    modes=['-I -B','-I -O -B','-I -B -W error']
    lines=[f'{m} Native mutants killed {len(labels)} at 1T and 8T {sha(path)}' for m in modes]
    check((RESULTS/'native_mutation_modes.txt').read_text().splitlines()==lines,'mutant modes')


def verify_time(traces):
    data=report('native_time')
    rounds=data['measured_trials']
    tokens=data['measured_tokens']
    check(rounds==7 and tokens==12 and data['warmup_trials']==1,'trials')
    rng=np.random.default_rng(20261211)
    cases=[[m,t] for m in METHODS for t in THREADS]
    check(len(data['rounds'])==rounds+1 and data['seed']==20261211,'order')
    for r in data['rounds']:
        check(r['order']==[cases[i] for i in rng.permutation(len(cases))],'case schedule')
    for name,row in data['methods'].items():
        check(row['sha256']==traces[name]['sha256'],name+' timed bytes')
        check(row['prefix3_sha256']==traces[name]['hashes']['logits'],name+' timed logits')
        check(hashlib.sha256(np.array(row['ids'][:3],dtype='<i4')).hexdigest()==
              traces[name]['hashes']['ids'],name+' greedy prefix')
        check(all(type(x)==int and 0<=x<49152 for x in row['ids']),name+' token range')
        check(len(row['ids'])==tokens+2 and set(row['threads'])=={'1','4','8'},name)
        for count,trial in row['threads'].items():
            raw=np.asarray(trial['ns'])
            check(raw.shape==(rounds,5) and (raw>0).all(),name+' timer')
            linear,full,act,dispatch,head=raw.T
            check((linear>=act+dispatch).all() and (full>=linear+head).all(),name+' nesting')
            tiles=np.asarray(trial['rescue_and_worker_tiles'])
            check(tiles.shape==(rounds,int(count)+1) and (tiles>=0).all(),name+' workers')
            check((tiles[:,1:].sum(axis=1)-tiles[:,0]==(tokens+2)*2892).all(),name+' ownership')
            for metric,vals in zip(('linear','full','activation','dispatch','head'),raw.T):
                check(trial[metric]==summary(vals/tokens),name+' '+count+' '+metric)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--assets',action='store_true')
    args=parser.parse_args()
    traces=verify_traces(args.assets)
    verify_mutants(traces)
    verify_time(traces)
    check(DEST.read_text()==render(),"native report")
    print('Verified native traces, mutations, timer arithmetic and replay consistency')
