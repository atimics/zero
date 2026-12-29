"""Read actual emitted lines, mutate their surface, and exercise unseen histories."""
from engine import *
from collections import Counter


def audit(m,results,source):
    stats=Counter()
    for branch,scenes in results.items():
        words=[]
        for s in scenes:
            e=s['event']
            for f,line in zip(concepts(e),s['lines'],strict=True):
                index=lattice(m,f)
                text=line['text']
                assert readback(m,f,text,index)
                words.extend(re.findall("[a-z]+(?:'[a-z]+)*",text.lower()))
                stats['emitted']+=1
                for alt in corrupt(f):
                    for w,_ in project(m,alt):
                        assert not readback(m,f,' '.join(w)+'.',index)
                        assert guard(m['guard'],f,alt)<0
                        stats['semantic_foil_rejected']+=1
                for w,other in [('broken','kept'),('kept','broken'),('thought','learned'),('learned','believed')]:
                    if w in text.split():
                        assert not readback(m,f,text.replace(w,other),index)
                        stats['word_edits_rejected']+=1
                assert not readback(m,f,text.replace(' ',' not ',1),index)
                stats['negations_rejected']+=1
                for field in ('tense','negated'):
                    x=features(f)
                    y=checks(x,{**x,field:None})
                    assert m['guard']['bias']+sum(w*v for w,v in zip(m['guard']['weights'],y))<0
            if e['kind'] in ('letter','secret'):
                key='belief' if e['kind']=='letter' else 'truth'
                noise='truth' if key=='belief' else 'former'
                def compose(a,b):
                    event={**e,key:a,noise:b}
                    st=dict(tail=[],last_image=False,used=set())
                    return [decode(m,x,e['kind'],st)['text'] for x in concepts(event)]
                for a in (True,False):
                    assert compose(a,False)==compose(a,True)
                    assert compose(a,False)[-1]!=compose(not a,False)[-1]
                    stats['scope_interventions']+=1
        assert m['banned'].isdisjoint(five(words))
    for row in map(json.loads,source.open()):
        if row['case']<400: continue
        for e in row['events']:
            if e['kind'] not in ('letter','secret'): continue
            f=concepts(e)[-1]
            assert guard(m['guard'],f,f)>0
            for field in ('agent','predicate','scope','inner_agent','polarity','object','negated','tense'):
                ref=features(f)
                vector=checks(ref,{**ref,field:None})
                assert m['guard']['bias']+sum(a*b for a,b in zip(m['guard']['weights'],vector))<0
            stats['held_out_structured_claims']+=1
    return stats


if __name__=='__main__':
    out,source=map(Path,sys.argv[1:])
    print(json.dumps(audit(prepare(out),json.loads((out/'performance.json').read_text()),source),indent=2))
