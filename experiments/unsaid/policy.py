"""Learn action distributions and an evidence-only prior for a reported promise."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,json,gzip,math,importlib.util
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'afterlife'))
import voice
spec=importlib.util.spec_from_file_location('parallel',ROOT/'lives/train.py')
parallel=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parallel)


def features(r):
    return (r.war,r.last,(r.love+r.trust)//20,int(r.scar),r.secret,r.vow,
            r.jealous//20,r.regret//12,r.duty//25,r.stress//20,r.freedom//25)


def actions(path):
    counts={}
    for r in parallel.read(path):
        if r.seed<42600: parallel.update(counts,features(r),r.action,6)
    scores=Counter()
    n=0
    for r in parallel.read(path):
        if r.seed<42600: continue
        n+=1
        for label,x in [('context',features(r)),('baseline',features(r)[:2])]:
            p=parallel.probs(counts,x)
            scores[label+'_wait']+=(p[0]-int(r.action==0))**2
            scores[label+'_logloss']-=math.log(p[r.action])
    return counts,dict(n=n,**{k:v/n for k,v in scores.items()})


def evidence_key(history,belief):
    return ''.join(str(int(k in history)) for k in ['love','faith','marriage','exile'])+str(int(belief))


def beliefs(path):
    table=defaultdict(lambda:[1,1])
    n=0
    score=Counter()
    for row in sorted(map(json.loads,path.open()),key=lambda x:x['case']):
        pairs=defaultdict(set)
        for e in row['events']:
            past=pairs[tuple(sorted([e['actor'],e['target']]))]
            if e['kind']=='letter':
                key=evidence_key(past,e['belief'])
                y=int(e['truth'])
                if row['case']<400:
                    table[key][y]+=1
                    table['*'][y]+=1
                else:
                    n+=1
                    for name,k in [('context',key),('baseline','*')]:
                        c=table.get(k,table['*'])
                        score[name]+=(c[1]/sum(c)-y)**2
            past.add(e['kind'])
    return dict(table),dict(n=n,**{k:v/n for k,v in score.items()})


if __name__=='__main__':
    data,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    acts,a=actions(data/'lives')
    belief,b=beliefs(data/'festival/histories.jsonl')
    metrics=dict(actions=a,belief=b,training=sum(acts['']))
    print(metrics,flush=True)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    m=json.load(gzip.open(data/'mind.gz'))
    m.update(acts=acts,belief=belief)
    with gzip.open(out/'unsaid.gz','wt') as f: json.dump(m,f)
