from pathlib import Path
import sys, multiprocessing as mp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'addressee'))
from perform99 import *

def history99(seed):
    case=1400000+seed
    names,arms=houses.native(weather,51000+seed)
    names+=random.Random(case).sample(sorted(set(houses.EXTRA)-set(names)),2)
    for early in (False,True):
        yield case,houses.simulate(case,names,arms[seed%2],early)

def generate(seed):
    return [dict(seed=seed,**w) for case,events in history99(seed)
            for w in century(poet,events,case)[0]]

if __name__=='__main__':
    weather,base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    poet=load(base,base)
    with mp.get_context('fork').Pool(4) as pool:
        for name,keys in [('inner',range(32)),('outside',range(32,64))]:
            works=sum(pool.map(generate,keys),[])
            (out/(name+'.json')).write_text(json.dumps(works))
            print(name,len(works),flush=True)
