from perform99 import *
from copy import deepcopy

def audit(poet,row,path):
    first=json.loads((path/'books99.json').read_text())
    alt=play(poet,row,True)
    censored=deepcopy(row)
    for b in first:
        censored[b]=[{k:v for k,v in e.items() if k not in ('deed','truth','belief','open_at')}
                     for e in row[b] if e['year']<=95]
    replayed=play(poet,censored)
    report=[]
    for b,d in first.items():
        assert replayed[b]['books']==d['books']
        assert len(featured(d))==2
        for w,z in zip(featured(d),featured(alt[b])):
            assert w['author']==z['author'] and w['private']==z['private']
            assert len(w['draft'])==len(w['final'])==6
            for line in w['draft']+w['final']:
                seq=split(line)
                assert all(tuple(seq[t:t+5]) not in poet.banned for t in range(len(seq)-4))
            if w['role']=='dead':
                assert w['recipient']=='Willem Gannet' and w['echoes']
            report.append(dict(branch=b,author=w['author'],motive=w['motive'],
                        revisions=sum(a!=b for a,b in zip(w['draft'],w['final'])),
                        different_recipient=sum(a!=b for a,b in zip(w['final'],z['final']))))
    (path/'swapped.json').write_text(json.dumps(alt))
    return report

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    print(json.dumps(audit(load(base,path),json.loads((ROOT/'composition/case.jsonl').read_text()),path),indent=2))
