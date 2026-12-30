"""Report all eight signals through each community's successive listeners."""
from dialect import *

def gloss(path):
    games=json.loads((path/'meetings96.json').read_text())
    out=[]
    for branch,game in games.items():
        for turn in game['turns']:
            if turn['action']!='invention': continue
            line=turn['lines'][0]
            j=2*(turn['day']-1)+CAST.index(turn['speaker'])
            record=dict(branch=branch,day=turn['day'],speaker=turn['speaker'],text=line['text'])
            for c,key in enumerate(('River','Hearth')):
                track=[]
                for gen in range(1,9):
                    vocab,ds=load96(path,gen)
                    d=ds[2*j+c]
                    t=np.array([[vocab.index(w) for w in line['roles']]])
                    track.append(dict(seen=bool((d['seen']==t).all(1).any()),
                                      prior=d['bias'].tolist(),estimate=decode(d,t)[0].tolist()))
                record[key]=track
            out.append(record)
    return out

if __name__=='__main__':
    print(json.dumps(gloss(Path(sys.argv[1])),indent=1))
