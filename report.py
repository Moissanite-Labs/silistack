"""Create deterministic, asset-free tables and window comparisons."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from statistics_mix import compare,verdicts
from solver import NAMES,BUDGETS,E

R=ROOT/'results'

def read(p):
    return json.loads(p.read_text())

def observations():
    reg=read(ROOT/'registration.json')
    names=reg['order']
    val,test=[{m:read(R/s/(m+'.json')) for m in names} for s in ['validation','test']]
    return reg,val,test

def label(m):
    return {'fp32':'FP32','p-tuned-64':'Uniform 64 distilled','p-small-32':'Uniform 32 small step',
            'q2k':'Q2_K','int2ws':'INT2 WS'}.get(m,m.upper())

def report():
    reg,val,test=observations()
    pairs=dict(validation=compare(val),test=compare(test))
    decisions=verdicts(reg,test,pairs['test'])
    header=['# Measured likelihoods','',
            'Every row covers 210 projections, 32 windows and 4,064 labels per split. Likelihoods use FP32 activations. The [registration](registration.json) binds every wire digest, byte decomposition and validation result. [All comparisons](results/paired.json) include ties and 95% paired percentile intervals from 10,000 window draws.','',
            'F uses the calibration gradient and the error at the same position. D uses the factorized diagonal. O uses validation loss. S is the scalar control optimized at exactly F’s achieved byte count. R225 is the exploratory F225 half-step repeat added after validation. The three digits are the requested projection budget in hundredths of a bit. **F235** is the primary comparison.','',
            '| Arm | bpw | Code B | Scale B | Tags B | Linear B | Total B | Val PPL | Test PPL | Test / FP32 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    order=['fp32','p-tuned-64','p-small-32','q2k','int2ws']+[p+str(b) for b in BUDGETS for p in 'fos']+['d235','r225']
    for name in order:
        w=reg['arms'][name]['wire']
        ratio=test[name]['ppl']/test['fp32']['ppl']
        header.append(f"| {label(name)} | {w['bpw']:.6f} | {w['code_bytes']:,} | {w['scale_bytes']:,} | {w['header']} | {w['linear']:,} | {w['total']:,} | {val[name]['ppl']:.5f} | {test[name]['ppl']:.5f} | {ratio:.4f} |")
    header+=['','## Paired test windows','',
             'Each count requires strictly lower window mean NLL. The final column reports the ratio of perplexities to the 64-weight uniform baseline, with a paired 95% interval. For O and D the scalar column uses the corresponding F budget’s scalar comparator, which can differ in bytes.','',
             '| Model | vs 64 | vs 32 | vs scalar | vs Q2_K | vs FP32 | Relative to 64 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name in order[5:]:
        p=pairs['test'][name]
        wins=[p[k]['wins'] if k!=name else None for k in ['p-tuned-64','p-small-32','s'+name[1:],'q2k','fp32']]
        arm=p['p-tuned-64']
        a,b=arm['interval']
        header.append('| '+label(name)+' | '+' | '.join('—' if x is None else f'{x}/32' for x in wins)+f" | {arm['ratio']:.4f} [{a:.4f}, {b:.4f}] |")
    header+=['','## Registered decision','']
    for name in ['f235','f250']:
        d=decisions[name]
        status='passed' if d['passed'] else 'failed'
        header.append(f"{label(name)} **{status}** the joint gate at {d['cost']:.6f} bpw with {test[name]['ppl']:.5f} PPL ({d['ratio']:.4f}× FP32).")
        header.append('')
    header+=['The gate requires below 55 PPL and 32 wins against every listed comparator except FP32. The 1.35× reference is %.5f PPL. The test windows have prior published baseline aggregates. These data do not establish a population guarantee.'%(test['fp32']['ppl']*1.35),'']
    header+=['## Scale stability','']
    for name in ['f225','r225']:
        fit=read(R/(name+'.fit.json'))
        header.append(f"{label(name)} peaked at {max(fit['calibration_kl']):.5f} calibration KL, with {val[name]['ppl']:.5f} validation and {test[name]['ppl']:.5f} test PPL.")
        header.append('')
    header+=['The two starts are byte-identical. R225 halves the learning rate for all tiers. [Its secondary status](DESIGN.md) reflects the decision to add it after the initial validation comparison.','']
    return {'paired':pairs,'decisions':decisions},'\n'.join(header)

def diagnosis():
    reg,val,test=observations()
    o=read(R/'oracle.json')
    f=read(R/'fisher.json')
    p=read(R/'fisher_plans.json')|read(R/'oracle_plans.json')
    d=np.array([r['delta'] for r in o['rows']]).reshape(210,3)
    tags=np.array(p['f235']['tags']).reshape(30,7)
    families={n:read(R/'validation'/('f235-'+n+'.json')) for n in NAMES}
    lines=['# Allocation and interactions','',
           'Each of the first three loss columns sums 30 separate single-matrix interventions at one raw tier. The last two columns instead replace all 30 matrices of a family by their **final fitted F235** versions in a single forward pass, leaving everything else FP32. The accompanying KL uses the full teacher distribution. All loss changes are nats per validation label.','',
           '| Family | Tag 0 Δ | Tag 1 Δ | Tag 2 Δ | F235 counts 0 / 1 / 2 | F235 ΔNLL | F235 KL |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for i,n in enumerate(NAMES):
        a,b,c=d[i::7].sum(0)
        y=families[n]
        counts=' / '.join(str(x) for x in np.bincount(tags[:,i],minlength=3))
        lines.append(f"| {n} | {a:.6f} | {b:.6f} | {c:.6f} | {counts} | {y['nll']-val['fp32']['nll']:.6f} | {y['kl']:.6f} |")
    base=val['fp32']['nll']
    total=val['f235']['nll']-base
    part=sum(x['nll']-base for x in families.values())
    ktotal=val['f235']['kl']
    kpart=sum(x['kl'] for x in families.values())
    allowance=np.log(55)-base
    dominant=max(NAMES,key=lambda n:families[n]['kl'])
    lines+=['',f"The largest isolated KL is **{dominant}**. Down alone consumes {100*(families['down']['nll']-base)/allowance:.1f}% of the {allowance:.6f}-nat validation allowance for 55 PPL.",
            '',f"The seven isolated loss increases sum to {part:.6f}. The full model adds {total:.6f}, leaving an interaction of {total-part:+.6f}. The corresponding KL values are {kpart:.6f} in isolation and {ktotal:.6f} jointly, with an interaction of {ktotal-kpart:+.6f}. These identities describe a particular partition. They do not attribute the interaction to a unique pair.",
            '','## Price allocation','',
            '| Arm | Tag counts 0 / 1 / 2 | High at layers 0, 1, 28, 29 | Additive score | Dual bound | Price, nats per MB |',
            '|---|---:|---:|---:|---:|---:|']
    for name in sorted(p):
        plan=p[name]
        counts=' / '.join(map(str,plan['wire']['counts']))
        edge=np.array(plan['tags']).reshape(30,7)[[0,1,28,29]]
        lines.append(f"| {label(name)} | {counts} | {(edge==2).sum()}/28 | {plan['objective']/1e15:.7f} | {plan['dual']['lower_bound']:.7f} | {plan['dual']['price']*1e6:.6f} |")
    lines+=['','Each row minimizes a separate surrogate before adaptation. Absolute scores from different objectives are not directly comparable. The price bound relaxes the byte cap even for the exact-size controls. 1 MB denotes one million bytes.','',
            '## Do the proxies predict the value of an upgrade?','',
            'Pearson correlations across the 210 matrix-level gains from switching tag 0 to tag 2, measured against validation-only loss changes. These are descriptive and include the early layers.','']
    for key in ['diagonal','fisher','coupled','mse']:
        a=np.array([r[key] for r in f['rows']])
        rho=np.corrcoef(a[:,0]-a[:,2],d[:,0]-d[:,2])[0,1]
        lines.append(f'* {key} {rho:.5f}')
    lines+=['',f"Negative isolated changes occurred for {int((d<0).sum())} of the 630 candidates. The optimizer retains them. The oracle can thus select apparent gains that disappear under simultaneous substitution or on new windows.",
            '','[Full calibration analysis](FISHER.md) · [All validation interventions](results/oracle.json) · [Cross-check](results/crosscheck.json)','']
    return '\n'.join(lines)

if __name__=='__main__':
    data,table=report()
    for name,value in data.items():
        (R/(name+'.json')).write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n')
    (ROOT/'ACCURACY.md').write_text(table)
    (ROOT/'DIAGNOSIS.md').write_text(diagnosis())
