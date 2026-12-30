from shelf import *
sys.path.insert(0,str(ROOT/'thousand'))
import houses

def audit(root):
    totals=Counter()
    for case in range(2000000,2000128):
        base,arms=houses.native(root,51064+case%16)
        names=base+random.Random(case).sample(sorted(set(houses.EXTRA)-set(base)),2)
        for weather in arms:
            for early in (False,True):
                s=replay(houses.simulate(case,names,weather,early),case,100)
                totals['histories']+=1
                totals['people']+=len(s.people)
                totals['readers']+=sum(bool(p.read) for p in s.people.values())
                totals.update(e[1] for e in s.log)
                for person,reader in s.people.items():
                    for t,uid,p in reader.read:
                        b=s.books[uid]
                        assert reader.entered<=t and b.made<=t
                        assert not any(e[1]=='fire' and e[0]<=t and e[2]==uid and p in e[3] for e in s.log)
    return totals

if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
