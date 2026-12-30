from perform98 import *

def compare(poet,row,result):
    report={}
    for branch,normal in result.items():
        work=normal['works']
        assert len(work)==16
        assert len([w for w in work if w['author'] in ('Mera Rillbank','Corin Gannet')])==2
        for w in work:
            n=w['note']
            if n:
                assert any(uid==n['uid'] and page==n['page'] and t<=w['year']
                           for t,uid,page in normal['reads'][w['author']])
            for text in w['lines']+([n['text']] if n else []):
                seq=split(text)
                assert all(tuple(seq[j:j+5]) not in poet.banned for j in range(len(seq)-4))
        heirs={}
        for w in work:
            if w['year']!=95: continue
            who='Heir '+w['author'].split()[-1]
            heirs[who]=[page+1 for t,uid,page in normal['reads'][who] if uid==w['uid']]
            assert heirs[who]
        stats={'handoff_pages':heirs}
        for mode in ('no_manuscripts','no_margins'):
            control=play(poet,row,branch,mode)['works']
            assert len(control)==len(work)
            changed={}
            for a,b in zip(work,control):
                assert a['author']==b['author']
                changed[a['author']]=sum(x!=y for x,y in zip(a['lines'],b['lines']))
            assert not any(changed[w['author']] for w in work if w['year']==20)
            stats[mode]=changed
        report[branch]=stats
    return report

if __name__=='__main__':
    base,out=map(Path,sys.argv[1:])
    print(json.dumps(compare(load(base,out),json.loads((ROOT/'composition/case.jsonl').read_text()),
          json.loads((out/'manuscripts.json').read_text())),indent=2))
