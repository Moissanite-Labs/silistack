"""Offline integrity checks only. This module never scores a window."""
import hashlib
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import check, sha, writejson, CACHE, RESULTS, MODEL, SHA, np, path

RAW={
    'cal':'3ad26b10d6cbc5fd34818a16a10a3be0c6c076e013fb9fc5e7378ead0d06f8ac',
    'val':'327bcc47332e4ac00550f212c15091435d5680ff471c8c7cc63ac2ea311c4512',
    'eval':'1d570a1d9282cf0dcdd8729222353ccca7db3cd50389da054d6b780f0870fc97'}
FILES={
    'cal':'2da41610d7ef274e0f8552407bbe3ff43f9b69539a1ab7d2a737e09c0012c5e5',
    'val':'dcf2879215a60771a1d478ed275461b2a49b1d399b298e742d6268c290159a2e',
    'eval':'4937d9492636bd4acfd79343539537023a42488b344bd276ece72e761671981b'}
BASELINES={
    'p-tuned-64':'44a3a2e40ea52354bae1cf241fcb87a5e7dbef17dd64a4349f35fa49640389be',
    'p-small-32':'aa833780a87478cc30763d02b7bc9d0e1002ce2e802272d7f6b1162cdaa4a6c0',
    'int2ws':'88b32531c0e70bc49525656e651c4b48b44a45d6e1614211d3a710cd14112b02',
    'q2k':'ae6771d67d5337c7f6b29149522fdfbf7a391e57dd8756bc8d841deac25d2ad1'}

def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()

def inputs():
    check(sha(MODEL)==SHA,'checkpoint')
    for m,h in BASELINES.items():
        check(sha(path(m))==h,'control '+m)
    seen=set()
    windows={}
    for split in RAW:
        src=CACHE/(split+'.npy')
        check(sha(src)==FILES[split],'file digest')
        ids=np.load(src,allow_pickle=False)
        check(ids.shape==(32,128) and ids.dtype=='<u4' and ids.max()<49152,'shape')
        check(digest(ids)==RAW[split],'token digest')
        windows[split]=list(map(digest,ids))
        for row in ids:
            current={digest(row[i:i+16]) for i in range(113)}
            check(seen.isdisjoint(current),'cross-window span overlap')
            seen.update(current)
    check(len(set().union(*windows.values()))==96,'duplicates')
    return dict(checkpoint=SHA,baselines=BASELINES,files=FILES,tokens=RAW,
                windows=windows,distinct_spans=len(seen),shared_spans=0)

if __name__=='__main__':
    writejson(RESULTS/'inputs.json',inputs())
