"""Learn quarter-ahead outcomes and which exchanges last a decade."""
from collections import namedtuple, Counter, defaultdict
from pathlib import Path
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lives'))
from train import update, probs, best, ACT

R=namedtuple('R','seed arm q side id parent name town author recipient age gen changed discovered war hunger stress love trust duty fear regret jealous silence secret vow last scar freedom date original report debt action newtrust newvow memory filed')
SPLIT=51064


def load(root,seed):
    groups=[[[],[]],[[],[]]]
    with (root/f'{seed}.tsv').open() as f:
        for line in f:
            r=R(*(v if i in (6,7) else int(v) for i,v in enumerate(line.rstrip().split('\t'))))
            assert r.seed==seed
            groups[r.arm][r.side].append(r)
    for left,right in zip(*groups):
        assert left[0]._replace(arm=1,war=right[0].war)[:33]==right[0][:33]
    for pair in groups:
        for side,chain in enumerate(pair):
            assert len(chain)==401
            for q,r in enumerate(chain):
                other=pair[1-side][q]
                assert r.q==q and (r.action>=0)==(q<400 and min(r.age,other.age)>=18 and r.gen==other.gen)
                if r.changed:
                    assert q and r.parent==chain[q-1].id and r.gen==chain[q-1].gen+1
                    assert not r.vow and not r.scar and r.secret
                elif q:
                    assert r.id==chain[q-1].id and r.vow==chain[q-1].newvow
                if r.date:
                    at=(r.date-1)//91
                    assert at<q and at*91+1==r.date
                    src=pair[1-side][at]
                    assert (src.id,src.action,chain[at].id)==(r.author,r.original,r.recipient)
                if r.discovered:
                    assert r.age>=18 and r.report==r.original
    return groups


def public(r,prev):
    return (r.hunger>0,r.town,r.war,min(8,r.hunger//4),r.q%4,r.hunger>prev.hunger)


def private(r):
    return (r.war,(r.love+r.trust)//20,r.secret,r.vow,r.scar,r.duty//20,
            r.freedom//25,min(3,r.silence),r.stress//20,r.debt//10,r.report)


def archive(r,o):
    # No archive register, future input or successor identity.
    return (o.action,r.action,r.war,r.vow,r.gen,r.debt//10,r.age//10)


def cases(pair):
    for i,chain in enumerate(pair):
        for j,r in enumerate(chain[:-1]):
            o=pair[1-i][j]
            h=chain[j+1].hunger
            yield 'world',public(r,chain[max(j-1,0)]),int(h>r.hunger)+2*int(h<r.hunger),3
            if r.action<0: continue
            yield 'character',private(r),r.action,6
            if o.action>0 and j+40<=400:
                yield 'dramaturge',archive(r,o),int(chain[j+40].date==1+j*91),2


def train(root):
    model={t:{} for t in ('world','character','dramaturge')}
    for seed in range(51000,SPLIT):
        for pair in load(root,seed):
            for task,x,y,n in cases(pair): update(model[task],x,y,n)
    return model


def evaluate(root,model):
    scores=defaultdict(Counter)
    counts=defaultdict(Counter)
    for seed in range(51000,51080):
        for arm,pair in enumerate(load(root,seed)):
            c=counts['war' if arm else 'peace']
            for chain in pair:
                for r in chain:
                    c['successions']+=r.changed
                    c['received_archive']+=int(r.changed and r.date!=0)
                    c['incorrect_accounts_at_handover']+=int(r.changed and r.report!=r.original)
                    c['discoveries']+=r.discovered
                    c['decisions']+=int(r.action>=0)
                    c['third_generation']+=int(r.changed and r.gen==2)
            if seed<SPLIT: continue
            for task,x,y,n in cases(pair):
                m=scores[task]
                table=model[task]
                guess=best(probs(table,x))
                m['total']+=1
                m['correct']+=guess==y
                m['majority']+=best(table[''])==y
                if task=='dramaturge':
                    m['retained']+=y
                    m['predicted']+=guess
                    m['hits']+=guess*y
                if task=='character' and y>=2:
                    m['unusual']+=1
                    m['hits']+=guess==y
    return dict(training={t:sum(d['']) for t,d in model.items()},held_out=scores,all_runs=counts)


if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    model=train(root)
    result=evaluate(root,model)
    (out/'experts.json').write_text(json.dumps(model,separators=(',',':')))
    (out/'scores.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
