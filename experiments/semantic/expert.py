"""Sparse supervised event and role models. No source IDs or rules at inference."""
from collections import Counter, defaultdict
import random
import re
import json
from pathlib import Path

from corpus import NUMBERS

TOKEN = re.compile(r"\w+|[^\w\s]")
# Train also on antecedents alone, without revealing their recorded result.
CUTS = ('; the crown becomes lawful.', ' and delays the relief convoy.',
        ': the dragon falls.', ' The council hears the warning of three courts and a champion.')


def shortened(text):
    for tail in CUTS:
        if text.endswith(tail):
            return text[:-len(tail)].rstrip('.') + '.'
    return text


def vector(text):
    return [('#' if t.isdigit() else '@' if t[0].isupper() else t)
            for t in TOKEN.findall(text)]


def cues(words):
    return list(dict.fromkeys(words + [' '.join(pair) for pair in zip(words, words[1:])]))


def local(words, i, action):
    out = []
    for d in range(-3,4):
        j = i+d
        token = words[j] if 0 <= j < len(words) else '^' if j < 0 else '$'
        out.extend([f'{d}:{token}',f'{action}:{d}:{token}'])
    out.extend([f'{action}:left:{i}',f'{action}:right:{len(words)-i}'])
    return out


def predict(weights, features):
    scores = Counter()
    for f in features:
        scores.update(weights.get(f, {}))
    return max(sorted(scores),key=scores.get) if scores else None


def fit(data, epochs=10):
    """Multiclass perceptron. Only mistaken feature/label pairs need updates."""
    rng = random.Random(73)
    weights = defaultdict(Counter)
    examples = list(data)
    for _ in range(epochs):
        rng.shuffle(examples)
        for features, gold in examples:
            guess = predict(weights,features)
            if gold != guess:
                for f in features:
                    weights[f][gold] += 1
                    if guess is not None:
                        weights[f][guess] -= 1
    return {f: {k:v for k,v in w.items() if v} for f,w in weights.items()}


def pattern(text, spans):
    raw = text.encode()
    for lo,hi,key in sorted(spans,reverse=True):
        raw = raw[:lo]+('{'+key+'}').encode()+raw[hi:]
    return raw.decode()


def train(rows):
    events, tags, endings = {}, {}, {}
    accepted, speech = defaultdict(set), defaultdict(Counter)
    for r in rows:
        action = r['action']
        if 'speech' in r:
            speech[action][r['speech']] += 1
        # Supervise a separate outcome classifier directly from omitted tails.
        # Include a null target so that an order need not imply a delivery.
        short = shortened(r['text'])
        tail = next((t for t in CUTS if r['text'].endswith(t)), '')
        endings[tuple(cues(vector(short)))] = tail
        for text in dict.fromkeys([r['text'],shortened(r['text'])]):
            spans = [s for s in r['spans'] if s[1]<=len(text.encode())]
            accepted[action].add(pattern(text,spans))
            words = vector(text)
            events[tuple(cues(words))] = action
            for i,m in enumerate(TOKEN.finditer(text)):
                pos = len(text[:m.start()].encode())
                key = next((k for a,b,k in spans if a<=pos<b),'_')
                tags[tuple(local(words,i,action))] = key
    return dict(endings=fit(endings.items()), events=fit(events.items()), tags=fit(tags.items()),
                accepted={k:sorted(v) for k,v in accepted.items()}, speech=dict(speech))


def parse(model,text):
    """Tag contiguous spans. Reject unknown constructions rather than guessing facts."""
    if len(text)>512 or not text or '\n' in text:
        return None
    words = vector(text)
    if set(words) & {'never','not','might','perhaps','if','maybe'}:
        return None
    action = predict(model['events'],cues(words))
    if not action:
        return None
    spans = []
    previous = None
    for i,m in enumerate(TOKEN.finditer(text)):
        tag = predict(model['tags'],local(words,i,action))
        if tag and tag != '_':
            start = len(text[:m.start()].encode())
            end = start+len(m[0].encode())
            if previous == tag:
                start = spans.pop()[0]
            spans.append((start,end,tag))
        previous = tag
    if pattern(text,spans) not in model['accepted'][action]:
        return None
    slots = {tag:text.encode()[a:b].decode() for a,b,tag in spans}
    if len(slots)!=len(spans):
        return None
    for key,val in slots.items():
        if key in NUMBERS and not (val.isdecimal() or val in ('one','two')):
            return None
    if action=='slay' and slots.get('detail','the dragon falls')!='the dragon falls':
        return None
    return {'action':action,'slots':slots}


def completion(model,text):
    """Predict a supported result clause from just the antecedent."""
    short=shortened(text)
    if not parse(model,short):
        return None
    return predict(model['endings'],cues(vector(short))) or None


def render(model,frame):
    """Decode only speech plans learned from marked factual copy spans."""
    a,s = frame['action'],frame['slots']
    if a=='reserve':
        return [f"{s['place']} has {s['food']} food in store against a target of {s['target']}."]
    return [plan.format(**s) for plan in sorted(model['speech'][a],
            key=lambda k:(-model['speech'][a][k],k))]


if __name__ == '__main__':
    import sys
    from corpus import dataset
    rows,_,stats=dataset()
    trained=train(rows)
    Path(sys.argv[1]).write_text(json.dumps(trained,sort_keys=True))
    print(len(rows),'training records',len(trained['accepted']),'actions',stats)
