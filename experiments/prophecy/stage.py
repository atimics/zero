"""Select an observed reversal. Generate a dramatic monologue, never a fact."""
import ctypes as c
import json, re, sys
from itertools import product
from pathlib import Path


def scene(events):
    # First held-out three-event chain where each watch partner figures in a feud.
    for a,b,d in zip(events,events[1:],events[2:]):
        if (a['seed']==b['seed']==d['seed'] and a['town']==b['town']==d['town']
            and a['actual']=='watch' and b['actual']==d['actual']=='blame'
            and a['actor']==b['actor'] and a['other']==d['other']
            and a['actor'].split()[-1]==d['actor'].split()[-1]
            and a['actor']!=d['actor']):
            return a,b,d
    raise ValueError('no matching drama')


def lines(a,b,d):
    lover=a['actor'].split()[0]
    speaker=a['other'].split()[0]
    family=a['actor'].split()[-1]
    accused=b['other'].split()[0]
    accuser=d['actor'].split()[0]
    yield f'{speaker} at {a["town"]}',[
        'They [paid|gave] us [silver|pennies] for the watch we kept.',
        'I would have [paid|given] [twice as much|all I had] to keep it longer.',
        f'{lover}, [do you mind|can you recall] the [little|broken] bell?',
        'How [soft|low] we [spoke|talked], for fear the dawn would hear.',
    ]
    yield 'After the burning',[
        'The [grain|wheat] went up. A [thousand|hundred] loaves of smoke.',
        f'You [gave|taught] the fire a name. You called it {accused}.',
        f'Then {accuser} [spoke|rose], and [gave the fire|lent the flame] my own.',
        f'Two mouths, one [name|house] of {family}. [Whom|Which] shall I believe?',
    ]
    yield 'The next watch, imagined',[
        'If [ever|once more] we should [meet|stand] upon the wall,',
        'And [you|thou] should [ask|call] the password of the night,',
        'I know [a word|one word] that [once|then] would let me in.',
        'I [dare not|will not] [say|speak] it. [You must say it first.|Say it first, my love.]',
    ]


def variants(line):
    parts=re.split(r'\[([^]]+)\]',line)
    for pieces in product(*(s.split('|') for s in parts)):
        yield ''.join(pieces)


def run(directory,so):
    events=[json.loads(line) for line in (directory/'encounters.jsonl').read_text().splitlines()]
    cast=scene(events)
    lib=c.CDLL(str(so.resolve()))
    data=(Path(__file__).resolve().parents[2]/'docs/model.litq8').read_bytes()
    assert lib.lm_load(data,len(data))==0
    lib.likelihood.restype=c.c_double
    lib.likelihood.argtypes=[c.c_char_p,c.c_char_p]
    transcript=[]
    for title,stanza in lines(*cast):
        transcript.append(title)
        prev=''
        for line in stanza:
            best=max(variants(line),key=lambda text:lib.likelihood(prev.encode(),text.encode()))
            transcript.append(best)
            prev=best+'\n'
        transcript.append('')
    # Unconstrained comparison. Only the prompt is supplied.
    prompt=cast[0]['other'].upper()+'.\n'+transcript[1]+'\n'
    lib.lm_reset()
    lib.lm_seed(cast[0]['seed'])
    for token in prompt.encode(): lib.lm_feed(token)
    raw=''
    for _ in range(240):
        t=lib.lm_sample(c.c_float(.82),12,c.c_float(1.04))
        if t<32 and t!=10: break
        raw+=chr(t)
        lib.lm_feed(t)
    return dict(events=cast,constrained=transcript,prompt=prompt,free=raw)


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
