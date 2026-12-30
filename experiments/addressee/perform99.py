from writer import *

def load(base,path):
    poet=Author(json.load(gzip.open(base/'tomorrow.gz')))
    model=json.loads((path/'writer4.json').read_text())
    poet.learned=Counter(model['learned'])
    for k,v in model['counts'].items():
        poet.listener.counts[k]=Counter(v)
        poet.listener.totals[k]=sum(v.values())
    poet.listener.prepare()
    return poet

def play(poet,row,swap=False):
    records={}
    for branch in ('events','early_discovery'):
        books,s=century(poet,row[branch],row['case'],swap)
        records[branch]=dict(books=books,reads={k:r.read for k,r in s.people.items()})
    return records

def featured(record):
    return [w for w in record['books'] if w['author'] in ('Corin Gannet','Mera Rillbank')]

def display(records):
    for branch,d in records.items():
        print(branch)
        for w in featured(d):
            print(w['author'],'→',w['recipient'])
            for version in ('draft','final'):
                print(version)
                print(*w[version],sep='\n')

if __name__=='__main__':
    base,path=map(Path,sys.argv[1:])
    row=json.loads((ROOT/'composition/case.jsonl').read_text())
    result=play(load(base,path),row)
    (path/'books99.json').write_text(json.dumps(result,indent=1)+'\n')
    display(result)
