"""Replay every line from its donor spans and check source overlap and role reversals."""
import json,gzip,re,sys
from pathlib import Path
from lyric import five,blocklist,nodes,tree
from perform import say,concepts

def run(out):
    s=json.load(gzip.open(out/'syntax.gz'))
    ly=json.load(gzip.open(out/'lyric.gz'))
    rows={(a,b):(w,t) for a,b,w,t,_ in ly['rows']}
    banned=blocklist()
    results={}
    for name,scenes in json.loads((out/'raw.json').read_text()).items():
        words=[]
        checks=[]
        for entry in scenes:
            e=entry['event']
            for f in entry['record']:
                assert say(s,f['facts'])==f
            if e['kind'] in ('love','letter','secret','blood','mercy'):
                flip=dict(e,actor=e['target'],target=e['actor'])
                normal=[x['text'] for x in entry['record']]
                swapped=[say(s,c)['text'] for c in concepts(flip)]
                assert swapped==[x.replace('Rose','@').replace('Willem','Rose').replace('@','Willem') for x in normal]
                checks.append(e['kind'])
            v=entry['verse']
            original,t=rows[tuple(v['source'])]
            tokens=original.copy()
            assert len({tuple(x['source']) for x in [v,*v['grafts']]})==3
            for part in v['grafts']:
                w,tags=rows[tuple(part['source'])]
                a,b=part['span']
                l,r=part['donor_span']
                assert t[a:b]==tags[l:r]
                assert (a,b) in set(nodes(tree(t,ly['pmi'])))
                assert (l,r) in set(nodes(tree(tags,ly['pmi'])))
                tokens[a:b]=w[l:r]
            assert tokens==re.findall("[a-z]+(?:'[a-z]+)*",v['text'].lower())
            words.extend(tokens)
        assert banned.isdisjoint(five(words))
        results[name]=dict(verified_lines=len(scenes),source_fivegrams=0,reverse_checks=checks)
    return results


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
