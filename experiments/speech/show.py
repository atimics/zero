"""One greedy performance per fixed branch. Save the entire derivation."""
from play import *

def restore(m,pairs):
    a=Arena(m,pairs)
    a.weights={k:np.array(v) for k,v in m['speech'].items()}
    return a

def deals():
    groups=json.loads((ROOT/'witness/performance.json').read_text())
    people=[old.profiles(groups[b]) for b in old.BRANCHES]
    return people,[tuple(card(w,p[w]['private'],p[w]['goal']) for w in CAST) for p in people]

def meeting(m):
    people,pairs=deals()
    a=restore(m,pairs)
    _,_,speeches,bids=a.play(np.arange(len(pairs)),trace=True)
    result={}
    for j,b in enumerate(old.BRANCHES):
        players=people[j]
        turns=[dict(speaker=CAST[i%2],lines=[a.catalog[int(row[j])]]) for i,row in enumerate(speeches)]
        h=()
        for pos,act,probs in bids:
            if pos==j:
                turns.append(dict(speaker=CAST[len(h)%2],lines=realize(m,h,act),policy=dict(zip(ACTIONS,probs))))
                h=h+(act,)
        if h[-1]=='call':
            w=CAST[len(h)%2]
            k='cloak' if w==CAST[0] else 'letter'
            turns.append(dict(speaker=w,lines=old.show(m,k,old.bundle(players[w]['private'],k))))
        if h[-1]=='trial':
            for k,w in old.OWNER.items():
                turns.append(dict(speaker=w,lines=old.show(m,k,old.bundle(players[w]['private'],k))))
        transfer,fee,caught=outcome(h,pairs[j])
        result[b]=dict(turns=turns,actions=h,transfer=transfer,fee=fee,caught=caught)
    return result

if __name__=='__main__':
    out=Path(sys.argv[1])
    result=meeting(json.load(gzip.open(out/'speech.gz')))
    (out/'conversation.json').write_text(json.dumps(result,indent=2)+'\n')
    for b,d in result.items():
        print(b)
        for t in d['turns']: print(t['speaker'],*(l['text'] for l in t['lines']))
