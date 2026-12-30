from voice import *

def save(path,obj):
    path.write_text(json.dumps(obj,indent=1)+'\n')

def classify(x):
    return 'win' if x>1e-8 else 'loss' if x< -1e-8 else 'tie'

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

def test(v,r,path,base):
    old=json.loads((base/'test.json').read_text())
    books=list(population(v,range(65,69)))
    assert len(old)==len(books)==128
    for b,o in zip(books,old):
        assert (b['author'],b['year'])==(o['author'],o['year'])
        n=len(b['plan'])
        b['old']=o['final'][:n-1]+o['final'][-1:]
        b['bag']=[' '.join(b['final'])]*n
        b['empty']=['']*n
        b['reverse']=b['final'][:-1][::-1]+b['final'][-1:]
    save(path/'heldout.json',books)
        # Remove the event lexicon to expose lexical shortcuts.
        terms={w for verbs,_ in LEX.values() for w in verbs.split()}|set(QUAL.values())
        b['masked']=[' '.join(w for w in split(l) if w not in terms) for l in b['final']]
    metrics={k:evaluate(r,books,k) for k in ('old','draft','final','reverse','bag','empty','masked')}
    seen=set()
    for name in ('inner','outside'):
        for b in json.loads((path/(name+'-books.json')).read_text()):
            seen.update(b['final'])
            for variant in b['counter'].values(): seen.update(variant)
    lines=[l for b in books for l in b['final']]
    metrics['lines']=dict(total=len(lines),distinct=len(set(lines)),
                          unseen=sum(l not in seen for l in lines),
                          revisions=sum(l!=z for b in books for l,z in zip(b['draft'],b['final'])))
    save(path/'metrics.json',metrics)

def first(v,r,path):
    row=json.loads((ROOT/'composition/case.jsonl').read_text())
    result={k:century(v,row[k],row['case']) for k in ('events','early_discovery')}
    save(path/'books101.json',result)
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
    save(path/'actual.json',report)

if __name__=='__main__':
    base,samples.weather,path=map(Path,sys.argv[1:4])
    inner,outside=[Ranker(json.loads((path/(k+'.json')).read_text())) for k in ('inner','outside')]
    writer=Voice(base,inner)
    if sys.argv[4]=='test': test(writer,outside,path,base)
    elif sys.argv[4]=='first': first(writer,outside,path)
    else: raise ValueError(sys.argv[4])
