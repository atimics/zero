"""One complete run of both fixed branches. Controls are separate."""
from scribe import *

class Restricted(Shelf):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode

    def read(self,who,b,p):
        if self.mode=='no_manuscripts' and b.author:
            self.check(who,b)
            return
        if self.mode=='no_margins':
            saved=b.margins
            b.margins=[]
            try: super().read(who,b,p)
            finally: b.margins=saved
        else: super().read(who,b,p)

def play(poet,row,branch,mode):
    events=row[branch]
    families=sorted({e['actor'].split()[-1] for e in events if e['kind']=='legacy'})
    heirs=[dict(year=101,kind='legacy',actor='Heir '+h,target='Heir '+h) for h in families]
    output=[]
    s=replay(events+heirs,row['case'],101,on_year=season(poet,row['case'],output),
             shelf=Restricted(mode))
    return dict(works=output,copies=[asdict(b) for b in s.books.values()],
                events=s.log,reads={who:r.read for who,r in s.people.items()})

def load(base,out):
    poet=Poet(json.load(gzip.open(base/'tomorrow.gz')))
    poet.learned.update(json.loads((out/'press4.json').read_text()))
    return poet

def perform(poet,row,out):
    result={}
    for branch in ('events','early_discovery'):
        result[branch]=d=play(poet,row,branch,'normal')
        print(branch)
        for w in d['works']:
            if w['author'] not in ('Mera Rillbank','Corin Gannet'): continue
            print(w['author'],w['year'],w['uid'])
            if w['note']:
                n=w['note']
                print('Margin',n['author'] or n['title'],n['uid'],n['page']+1,n['text'])
            for line in w['lines']: print(line)
    (out/'manuscripts.json').write_text(json.dumps(result,indent=1)+'\n')

if __name__=='__main__':
    base,out=map(Path,sys.argv[1:])
    perform(load(base,out),json.loads((ROOT/'composition/case.jsonl').read_text()),out)
