"""Ordered, source-addressed facts. Only observations can commit state."""
from expert import completion, parse, render, shortened


def changes(frame):
    """Explicit game semantics. Amounts record flows, not invented balances."""
    s = frame['slots']
    a = frame['action']
    actor, target, place = (s.get(k) for k in ('actor','recipient','place'))
    if a=='breed':
        yield ('foal_due_days',place,actor,target),330
        return
    if a in ('war','peace','alliance'):
        yield ('relation',*sorted((actor,target))), a
    elif a=='join':
        yield ('joined',actor,target), True
    elif a=='reinforce':
        yield ('reinforced',target,actor), True
    elif a=='fund':
        yield ('market_funding',place,actor), int(s['crowns'])
    elif a=='raid':
        yield ('raid_losses',place,actor), {'wheat':int(s['food']), 'crowns':int(s['crowns'])}
    elif a=='close':
        yield ('bridge',place), 'closed'
        yield ('relief_convoy',place), 'delayed'
    elif a=='anoint':
        yield ('lawful_crown',s['realm']), target
    elif a=='succeed':
        yield ('ruler',s['realm']), actor
    elif a=='abbot':
        yield ('abbot','Scriptorium'), actor
    elif a=='appoint':
        yield ('champion','dragon host'), target
    elif a=='slay':
        yield ('alive',target), False
        yield ('slayer',target), actor
    elif a=='death':
        yield ('alive',actor), False
    elif a=='burn':
        yield ('burned_by',place), actor
    elif a=='bake':
        yield ('bakery_flow',place), {'wheat':-int(s['wheat']), 'bread':int(s['bread'])}
    elif a=='mill':
        yield ('mill_flow',place), {s['material']:-int(s['input']), 'Paper':int(s['paper'])}
    elif a=='hunger':
        yield ('hunger_pressure',place), int(s['pressure'])
        yield ('food_weeks',place), int(s['weeks'])
    elif a=='reserve':
        yield ('stored_food',place), int(s['food'])
        yield ('reserve_gap',place), max(0,int(s['target'])-int(s['food']))
    elif a in ('shear','quarry','cut','handcut','repair'):
        field={'shear':'wool','quarry':'stone','cut':'wood','handcut':'wood','repair':'stone'}[a]
        yield ('flow',place,field,a), int(s[field]) * (-1 if a=='repair' else 1)
    elif a=='craft':
        yield ('crafted_at',s['item']), place
    elif a=='post':
        yield ('notice',place,s['item']), actor
    elif a=='deliver':
        yield ('delivered_to',s['item']), place
        yield ('warning_heard',place), True
    elif a in ('ruin','damage'):
        yield ('lore',s['item']), 'lost' if a=='ruin' else 'partly lost'
    elif a=='fail':
        yield ('harvest_supply',place,target), 'insufficient'
    elif a=='defer':
        yield ('repairs',place), 'deferred'
    else:
        raise ValueError(a)


class Memory:
    def __init__(self,model,world,rank=None):
        self.model, self.world, self.rank = model,world,rank
        self.history = []
        self.sources = {}
        self.state = {}

    def ingest(self,world,day,source,text):
        if world!=self.world:
            raise ValueError('different world')
        if source in self.sources:
            entry = self.sources[source]
            if (entry['day'],entry['text'])!=(day,text):
                raise ValueError('conflicting evidence')
            return entry
        if self.history and day<self.history[-1]['day']:
            raise ValueError('out of order')
        frame = parse(self.model,text)
        if not frame:
            return None
        ending = completion(self.model,text)
        inferred = frame['action'] in self.model['partial'] and shortened(text)==text
        if inferred and not ending:
            return None
        candidates = render(self.model,frame)
        story = max(candidates,key=self.rank) if self.rank else candidates[0]
        writes = [] if inferred else list(changes(frame))
        entry = dict(world=world,day=day,source=source,text=text,**frame,
                     narration=story, predicted_tail=ending, inferred=inferred,
                     effects=[dict(key=list(key),previous=self.state.get(key),value=v)
                              for key,v in writes])
        # Hypothetical completions stay out of the observed timeline.
        if not inferred:
            self.state.update(writes)
            self.history.append(entry)
            self.sources[source] = entry
        return entry

    def recall(self,action,field,**bindings):
        return [(row['day'],row['slots'][field]) for row in self.history
                if row['action']==action and field in row['slots']
                and all(row['slots'].get(k)==v for k,v in bindings.items())]


def ranker(directory,checkpoint):
    """The ZERO subword model can order role-preserving realizations only."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'butterfly'))
    from specialists import Neural, Codec, np, V
    directory=Path(directory)
    codec=Codec(json.loads((directory/'merges.json').read_text()))
    neural=Neural(checkpoint,np.fromfile(directory/'meta','u1').reshape(V,3),128,False)

    def score(text):
        neural.reset()
        value=0.
        for token in codec.encode(text.encode()):
            value += np.log(neural.distribution()[token])
            neural.consume(token)
        return value / len(text.encode())
    return score
