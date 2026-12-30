"""Generate paired histories with disjoint case IDs and native weather splits."""
from pathlib import Path
import sys, random, multiprocessing as mp, json, gzip
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'foresight'),str(ROOT/'thousand')]
import game, houses

def run(case):
    split=case>=2000000
    key=51064+case%16 if split else 51000+case%64
    base,arms=weather[key]
    names=base+random.Random(case).sample(sorted(set(houses.EXTRA)-set(base)),2)
    records=[]
    for arm,schedule in enumerate(arms):
        row={k:houses.simulate(case,names,schedule,j==1) for j,k in enumerate(game.old.BRANCHES)}
        for x,y,a,b in game.samples([row],model):
            cards=[game.card(w,x,game.old.motives(w,h)) for w,h in zip(game.CAST,(b,a))]
            traits=[v for h in (b,a) for v in (h['estate'],h['dispute'],houses.FAITH.index(h['faith']))]
            records.append([case,key,arm,*cards[0],*cards[1],*traits,*map(int,y.values())])
    assert len(records)==24
    return records

if __name__=='__main__':
    root,base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    weather={k:houses.native(root,k) for k in range(51000,51080)}
    model=json.load(gzip.open(base/'tomorrow.gz'))
    with mp.get_context('fork').Pool(6) as pool:
        for kind,start,count in [('train',1000000,8192),('test',2000000,1024),('calibrate',1200000,1024),('transfer',2200000,1024)]:
            if (out/(kind+'.npz')).exists(): raise FileExistsError(kind)
            rows=np.array(pool.map(run,range(start,start+count),chunksize=16),dtype=np.int32).reshape(-1,20)
            np.savez_compressed(out/(kind+'.npz'),rows=rows)
            print(kind,len(rows),len(np.unique(rows[:,3:16],axis=0)),flush=True)
