from writer import *

def fit(root,base,out):
    poet=Author(json.load(gzip.open(base/'tomorrow.gz')))
    poet.learned.update(json.loads((out/'press4.json').read_text()))
    stats=[]
    for cycle in range(4):
        total=Counter()
        for offset in range(8):
            n=cycle*8+offset
            case=1300000+n
            names,arms=houses.native(root,51000+n)
            names+=random.Random(case).sample(sorted(set(houses.EXTRA)-set(names)),2)
            for early in (False,True):
                events=houses.simulate(case,names,arms[n%2],early)
                works,s=century(poet,events,case)
                total['centuries']+=1
                for w in works:
                    total['books']+=1
                    total[w['role']]+=1
                    total['revisions']+=sum(a!=b for a,b in zip(w['draft'],w['final']))
                    for line in w['final']:
                        poet.listener.study([w['role'],w['motive']],split(line))
                for who,r in s.people.items():
                    for t,uid,page in r.read:
                        b=s.books[uid]
                        if b.author and b.author!=who:
                            seq=split(b.lines[page])
                            poet.learned.update(seq)
                            poet.learned.update(' '.join(pair) for pair in zip(seq,seq[1:]))
                            total['inherited_reads']+=1
        poet.listener.prepare()
        stats.append(dict(total))
        print(cycle+1,total,flush=True)
        (out/f'writer{cycle+1}.json').write_text(json.dumps(dict(counts=poet.listener.counts,
              learned=poet.learned,stats=stats),sort_keys=True))

if __name__=='__main__':
    fit(*map(Path,sys.argv[1:]))
