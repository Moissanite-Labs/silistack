"""Perturb evidence before checking its semantics, without a checksum shortcut."""
import copy
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from certify import check, verify_loss, verify_plan, validate_profile, np

ROOT=Path(__file__).resolve().parent
def load(name):
    return json.loads((ROOT/'results'/(name+'.json')).read_text())

def run():
    f=load('fisher')
    scores=np.array([row['coupled'] for row in f['rows']])
    p=load('fisher_plans')['f235']
    r=load('test/f235')
    expected=p['wire']['linear']
    validators={
        'profile':(f,validate_profile),
        'plan':(p,lambda x:verify_plan(x,scores,235,expected)),
        'observation':(r,lambda x:verify_loss(x,r['sha256'],'f235'))}
    for obj,verify in validators.values():
        verify(obj)
    faults={
        'profile':[
          (['cal_sha256'],'0'*64),(['rss_kib'],1258292),(['derivative_checks',1,'relative_error'],.01),
          (['derivative_checks'],[]),(['rows',9,'name'],'up'),(['rows',208,'layer'],30),
          (['rows',0,'scalar_fisher',1],-1),(['rows',9,'coupled'],[1,2]),(['rows',2,'mse',1],0),
          (['rows',140,'kurtosis'],0),(['rows',2,'diagonal',0],float('nan')),
          (['rows',3,'top_permille_energy'],1.01),(['packs','e3'],'short'),(['rows'],f['rows'][:-1])],
        'plan':[
          (['tags'],p['tags'][:-1]),(['tags',0],3),(['tags',0],True),(['tags',74],(p['tags'][74]+1)%3),
          (['objective'],p['objective']+1),(['limit'],p['limit']-1),(['wire','linear'],expected-210),
          (['wire','total'],expected),(['wire','counts',0],0),(['wire','bpw'],2.35),
          (['wire','header'],0),(['wire','scale_bytes'],0),(['wire','code_bytes'],0),
          (['dual','price'],-1),(['dual','lower_bound'],2),(['dual','right_bytes'],expected*3)],
        'observation':[
          (['name'],'o235'),(['selected'],'down'),(['sha256'],'0'*64),(['tokens'],4096),(['seq_nll'],[]),
          (['seq_nll',13],-1),(['ppl'],54.99),(['token_loss_sha256'],'invalid'),
          (['rss_kib'],0),(['nll'],0)]}
    killed=[]
    for kind,spec in faults.items():
        obj,verify=validators[kind]
        for keys,wrong in spec:
            mutant=copy.deepcopy(obj)
            node=mutant
            for key in keys[:-1]:
                node=node[key]
            check(node[keys[-1]]!=wrong,'no-op mutation')
            node[keys[-1]]=wrong
            try:
                verify(mutant)
            except ValueError:
                killed.append(kind+'.'+'.'.join(map(str,keys)))
            else:
                raise ValueError(('survived',kind,keys))
    check(len(set(killed))==len(killed)==40,'mutant inventory')
    return killed

if __name__=='__main__':
    print(json.dumps(run(),separators=(',',':')))
