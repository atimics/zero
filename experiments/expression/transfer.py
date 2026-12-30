"""Separate novelty of full lines from changes to their semantic verbs."""
from perform102 import *

def summarize(path,base):
    books=json.loads((path/'held102.json').read_text())
    teacher=json.loads((base/'inner-books.json').read_text())
    # Normalize spelling and strip the varying names before checking collisions.
    def normalize(b,line):
        names={p.split()[0].lower() for e in b['plan'] for p in (e['actor'],e['target'])}
        return tuple('@' if w in names else w for w in split(line))
    seen=set()
    for side in ['inner','outer']:
        for b in json.loads((path/(side+'-train.json')).read_text()):
            for lines in (b['draft'],b['final'],*b['counter'].values()):
                seen.update(normalize(b,l) for l in lines)
    known=defaultdict(set)
    for b in teacher:
        for e,l in zip(b['plan'],b['final']):
            known[e['kind']].update(split(l))
    def stats(works):
        out=Counter()
        for b in works:
            for line,trace,e in zip(b['final'],b['sources'],b['plan']):
                out['lines']+=1
                out['name_normalized_unseen']+=int(normalize(b,line) not in seen)
                out['fragments_'+str(len(trace)-1)]+=1
                out['new_content_word']+=int(any(len(w)>3 and w not in known[e['kind']]
                                            for w in normalize(b,line)))
                for author,_ in trace: out[author+'_references']+=1
        return out
    saved=json.loads((path/'books102.json').read_text())
    save(path/'transfer.json',dict(test=stats(books),featured=stats(
        [b for data in saved.values() for b in featured(data)])))

if __name__=='__main__':
    summarize(*map(Path,sys.argv[1:]))
