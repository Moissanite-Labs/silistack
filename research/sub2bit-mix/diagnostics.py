"""Validate the compiled single-projection evaluator against NumPy.

This independent run stops at validation. Test inference uses the NumPy path.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import RESULTS,CACHE,weight,check,writejson,np,rss
from core import layer,score,norm

def run():
    data=json.loads((RESULTS/'oracle.json').read_text())
    obs={(r['layer'],r['name'],r['method']):r for r in data['rows']}
    ids=np.load(CACHE/'val.npy')
    emb=weight('model.embed_tokens.weight')
    gain=weight('model.norm.weight')
    x=emb[ids.ravel()]
    tests=[(0,'down','p-half'),(15,'v','p64'),(29,'gate','e3')]
    snapshots={}
    for l in range(30):
        if any(j==l for j,_,_ in tests):
            snapshots[l]=x.copy()
        layer(x,l)
    ref=score(norm(x,gain),ids,emb)
    err=float(np.max(np.abs(np.array(ref['seq_nll'])-data['reference']['seq_nll'])))
    records=[]
    for l,n,m in tests:
        x=layer(snapshots.pop(l),l,m,n)
        for j in range(l+1,30):
            layer(x,j)
        row=score(norm(x,gain),ids,emb)
        old=obs[l,n,m]
        gap=float(np.max(np.abs(np.array(row['seq_nll'])-old['seq_nll'])))
        records.append(dict(layer=l,name=n,method=m,delta=row['nll']-ref['nll'],
                            max_abs_window_nll=gap,seq_nll=row['seq_nll']))
        check(max(err,gap)<1e-4,'oracle arithmetic drift')
    writejson(RESULTS/'crosscheck.json',dict(rows=records,reference=ref,
              max_abs_reference_window_nll=err,rss_kib=rss()))

if __name__=='__main__':
    run()
