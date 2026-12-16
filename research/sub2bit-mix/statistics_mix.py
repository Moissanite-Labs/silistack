"""Window-level effects on the log scale, then paired exponentiation."""
import numpy as np
from solver import BUDGETS

def compare(records):
    rows={}
    draw=np.random.default_rng(812).integers(0,32,(10000,32))
    for name in records:
        if name=='fp32':
            continue
        others=['fp32','p-tuned-64','p-small-32','q2k']
        if name[0] in 'fodr' and name[1:].isdigit():
            others.append('s'+name[1:])
        if name[0] in 'or':
            others.append('f'+name[1:])
        row={}
        for base in others:
            delta=np.array(records[name]['seq_nll'])-records[base]['seq_nll']
            interval=np.exp(np.quantile(delta[draw].mean(axis=1),[.025,.975]))
            row[base]=dict(wins=int((delta<0).sum()),ties=int((delta==0).sum()),
                           ratio=float(np.exp(delta.mean())),interval=interval.tolist())
        rows[name]=row
    return rows

def verdicts(reg,test,pairs):
    checks={}
    for b in BUDGETS:
        name='f'+str(b)
        ratio=test[name]['ppl']/test['fp32']['ppl']
        cost=reg['arms'][name]['wire']['bpw']
        wins={r:pairs[name][r]['wins'] for r in ('p-tuned-64','p-small-32','q2k','s'+str(b))}
        success=cost<=b/100 and test[name]['ppl']<55 and min(wins.values())==32
        checks[name]=dict(cost=cost,ratio=ratio,within_135=ratio<=1.35,wins=wins,passed=success)
    return checks
