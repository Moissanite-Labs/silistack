"""Exact single-matrix interventions with cached FP32 validation prefixes."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import E, NAMES
from fast import layer,score,start as setup
from common import CACHE, RESULTS, SHA, MODEL, check, weight, original, path, sha, writejson, np, rss

def run():
    check(sha(MODEL)==SHA and sha(CACHE/'val.npy')=='dcf2879215a60771a1d478ed275461b2a49b1d399b298e742d6268c290159a2e','input')
    ids=np.load(CACHE/'val.npy')
    e=weight('model.embed_tokens.weight')
    setup()
    x=e[ids.reshape(-1)]
    start=time.monotonic()
    for l in range(30):
        np.save(CACHE/f'prefix{l}',x)
        layer(x,l)
    ref=score(x,ids,e)
    print(ref['ppl'],rss(),time.monotonic()-start,flush=True)
    check(abs(ref['ppl']-36.907416)<.0001,'reference')
    loc=RESULTS/'oracle.json'
    state=dict(reference=ref,packs={},rows=[])
    if loc.exists():
        state=json.loads(loc.read_text())
        check(state['reference']==ref,'reference drift')
    done={(r['layer'],r['name'],r['method']) for r in state['rows']}
    for method in E:
        digest=sha(path(method))
        check(state['packs'].setdefault(method,digest)==digest,'changed tier')
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from fast import bind_worker
    from itertools import count
    slots=count()
    def probe(l,n,method):
        x=layer(np.load(CACHE/f'prefix{l}.npy'),l,method,n)
        for j in range(l+1,30):
            layer(x,j)
        v=score(x,ids,e)
        return dict(layer=l,name=n,method=method,delta=v['nll']-ref['nll'],
                    seq_nll=v['seq_nll'],token_loss_sha256=v['token_loss_sha256'])
    with ThreadPoolExecutor(max_workers=8,initializer=lambda:bind_worker(next(slots))) as pool:
        jobs=[pool.submit(probe,l,n,method) for l in range(30) for n in NAMES
              for method in E if (l,n,method) not in done]
        for job in as_completed(jobs):
            row=job.result()
            state['rows'].append(row)
            state['rows'].sort(key=lambda r:(r['layer'],NAMES.index(r['name']),E.index(r['method'])))
            state['rss_kib']=max(rss(),state.get('rss_kib',0))
            tmp=loc.with_suffix('.tmp')
            writejson(tmp,state)
            tmp.replace(loc)
            print(len(state['rows']),row['method'],row['layer'],row['name'],round(row['delta'],7),rss(),round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    run()
