from poet102 import *
from run import save,classify
from twins import alternatives


def evaluate(r,books,version):
    counts=defaultdict(Counter)
    for b in books:
        plan=b['plan']
        lines=b[version]
        margins={}
        for k,f in alternatives(plan):
            m=r.margin(plan,f,lines,b['author'])
            counts[k][classify(m)]+=1
            margins[k]=m
        state='belief' if 'belief' in margins else 'estate'
        if {'direction','order',state}<=margins.keys():
            counts['four'][classify(min(margins[k] for k in ('direction','order',state)))]+=1
    return counts

def seen_lines(path):
    seen=set()
    for name in ('inner','outer'):
        for b in json.loads((path/f'{name}-train.json').read_text()):
            seen.update(b['final'])
            seen.update(b['draft'])
            for lines in b['counter'].values(): seen.update(lines)
    return seen

def measure(v,r,path,base):
    books=list(generate(v,range(65,69)))
    old=json.loads((base/'heldout.json').read_text())
    assert len(old)==len(books)==128
    terms={w for group in v.anchors.values() for w,p in group.items() if p>=.2}
    terms.update(w for group in v.gov.values() for w,_,_ in group)
    for b,o in zip(books,old):
        assert b['plan']==o['plan'] and b['author']==o['author']
        b['old']=o['final']
        b['bag']=[' '.join(b['final'])]*len(b['final'])
        b['reverse']=b['final'][:-1][::-1]+b['final'][-1:]
        b['masked']=[' '.join(w for w in split(l) if w not in terms) for l in b['final']]
    save(path/'held102.json',books)
    score_saved(v,r,path)

def score_saved(v,r,path):
    books=json.loads((path/"held102.json").read_text())
    scores={k:evaluate(r,books,k) for k in ('old','draft','final','reverse','bag','masked')}
    seen=seen_lines(path)
    lines=[l for b in books for l in b['final']]
    scores['lines']=dict(total=len(lines),distinct=len(set(lines)),
                         unseen=sum(l not in seen for l in lines),
                         overlap5=sum(banned(split(l),v.deny) for l in lines),
                         changed=sum(l!=z for b in books for l,z in zip(b['draft'],b['final'])))
    save(path/'metrics102.json',scores)

def first(v,r,path):
    row=json.loads((ROOT/'composition/case.jsonl').read_text())
    result={k:century(v,row[k],row['case']) for k in ('events','early_discovery')}
    save(path/'books102.json',result)
    for branch,data in result.items():
        print(branch)
        for b in featured(data):
            print(b['author'],'→',b['recipient'])
            print(*b['final'],sep='\n')
    # Compare the two actual histories separately from synthetic perturbations.
    report=[]
    for branch,other in [('events','early_discovery'),('early_discovery','events')]:
        safe=[{k:v for k,v in e.items() if k not in ('open_at','deed','justified') and
               (k!='truth' or e['kind']=='secret')} for e in row[branch] if e['year']<=95]
        assert century(v,safe,row['case'])==result[branch]
        for b,f in zip(featured(result[branch]),featured(result[other])):
            assert b['author']==f['author']
            assert len(b['plan'])==len(f['plan'])
            def compare(n):
                return classify(r.margin(b['plan'][:n],f['plan'][:n],b['final'][:n],b['author']))
            report.append(dict(branch=branch,author=b['author'],full=compare(None),
                               without_address=compare(-1)))
    save(path/'actual102.json',report)

    lines=[l for data in result.values() for b in featured(data) for l in b['final']]
    seen=seen_lines(path)
    save(path/'reuse.json',dict(total=len(lines),unseen=sum(l not in seen for l in lines),
                                overlap5=sum(banned(split(l),v.deny) for l in lines)))

if __name__=='__main__':
    base,samples.weather,path=map(Path,sys.argv[1:4])
    v=Bard(base,path)
    model=json.loads((path/'inner3.json').read_text())
    v.learned.update({k:Counter(c) for k,c in model['learned'].items()})
    v.reader=Ranker(model['weights'])
    r=Ranker(json.loads((path/'outer3.json').read_text())['weights'])
    if sys.argv[4]=='test': measure(v,r,path,base)
    elif sys.argv[4]=='score': score_saved(v,r,path)
    elif sys.argv[4]=='first': first(v,r,path)
    else: raise ValueError(sys.argv[4])
