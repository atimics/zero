from scribe import *
import time

def train(root,base,out,n=32):
    out.mkdir(exist_ok=True)
    poet=Poet(json.load(gzip.open(base/'tomorrow.gz')))
    reports=[]
    for cohort in range(4):
        learned=Counter()
        stats=Counter()
        for seed in range(cohort*n,(cohort+1)*n):
            case=1100000+seed
            names,arms=houses.native(root,51000+seed%64)
            names+=random.Random(case).sample(sorted(set(houses.EXTRA)-set(names)),2)
            for early in (False,True):
                events=houses.simulate(case,names,arms[seed//64%2],early)
                s,books=history(poet,events,case)
                stats['centuries']+=1
                stats['books']+=len(books)
                stats['notes']+=sum(bool(b['note']) for b in books)
                for who,r in s.people.items():
                    for t,uid,page in r.read:
                        b=s.books[uid]
                        if not b.author or who==b.author: continue
                        stats['page_reads']+=1
                        seq=split(b.lines[page])
                        learned.update(seq)
                        learned.update(' '.join(pair) for pair in zip(seq,seq[1:]))
                        for when,writer,p,line in b.margins:
                            if p==page and when<t and writer!=who:
                                stats['note_reads']+=1
                                seq=split(line)
                                learned.update(seq)
                                learned.update(' '.join(pair) for pair in zip(seq,seq[1:]))
        poet.learned.update(learned)
        stats['features']=len(poet.learned)
        reports.append(dict(stats))
        print(cohort+1,stats,flush=True)
        (out/f'press{cohort+1}.json').write_text(json.dumps(poet.learned,sort_keys=True))
    (out/'metrics98.json').write_text(json.dumps(reports,indent=2)+'\n')

if __name__=='__main__':
    train(*map(Path,sys.argv[1:]))
