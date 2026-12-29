"""Validate quarterly archive transitions and write one evidence record per heir.

Run with python3 enrich.py /tmp/hundred /tmp/legacy_enriched.jsonl.
The pre, inherited and post namespaces represent distinct information horizons.
Days identify observation snapshots, not inferred birth or death dates.
Entity IDs are strings to preserve 64-bit values in JSON readers.
"""
from collections import Counter
from hashlib import sha256
from itertools import takewhile
from pathlib import Path
import json
import sys

from inheritance import ACT, SPLIT, load


def draw(seed, lane):
    """Unsigned draw at step zero, matching the two succession checks in C."""
    mask = (1 << 32) - 1
    x = (seed + lane * 0xb5297a4d) & mask
    x ^= x >> 16
    x = (x * 0x7feb352d) & mask
    x ^= x >> 15
    x = (x * 0x846ca68b) & mask
    return x ^ (x >> 16)


def day(q):
    return 1 + 91*q


def stamp(r):
    return dict(q=r.q, day=day(r.q))


def subject(r):
    return dict(id=str(r.id), name=r.name, generation=r.gen, home=r.town)


def cap(x):
    return min(100, max(0, x))


def exchange(r, o):
    return dict(**stamp(r), other=subject(o), at_war=bool(r.war),
                action=ACT[r.action], received=ACT[o.action],
                trust_before=r.trust, trust_after=r.newtrust,
                vow_after=bool(r.newvow), other_vow_after=bool(o.newvow))


def act(n):
    # Archive zero denotes an absent document. Decision zero means wait.
    return ACT[n] if n else None


def evidence(c, other, j, before):
    r, prev = c[j], c[j-1]
    assert prev.filed == r.date
    original_item = None
    if r.date:
        src = (r.date-1)//91
        a, b = other[src], c[src]
        assert (a.id,b.id) == (r.author,r.recipient) and b.id == r.parent
        assert a.action == r.original and b.filed == r.date
        original_item = dict(**stamp(a), author=subject(a), recipient=subject(b),
                action=ACT[a.action], reciprocal_action=ACT[b.action],
                at_war=bool(a.war), source_row=f'{r.seed}:{r.arm}:{src}:{1-r.side}')
    period = list(takewhile(lambda s: s.id == r.id, c[j:]))
    adult = next((s for s in period if s.age >= 18), None)
    events = [s for s in period if s.action >= 0]
    end = period[-1]
    adult_record = None
    if adult:
        t = c[adult.q-1]
        assert t.id == r.id and t.age < 18
        assert (adult.date,adult.original,adult.author,adult.recipient) == (
                r.date,r.original,r.author,r.recipient)
        adult_record = dict(**stamp(adult), age=adult.age,
                account_before=act(t.report), account_after=act(adult.report),
                corrected=bool(adult.discovered),
                corrected_to=act(adult.report) if adult.discovered else None,
                trust_before=t.newtrust, trust_after=adult.trust,
                trust_change=adult.trust-t.newtrust,
                fear_before=t.fear, fear_after=adult.fear, fear_change=adult.fear-t.fear,
                at_war=bool(adult.war), exchange_eligible=adult.action>=0)
    state = ('not_observed_at_adulthood' if not adult else 'no_archive' if not r.date
             else 'corrected' if adult.discovered else 'false_unresolved'
             if adult.report != r.original else 'accurate')
    status = ('active' if events else 'underage_at_cutoff' if not adult
              else 'no_eligible_partner_window')
    next_row = c[end.q+1] if end.q < 400 else None
    return dict(seed=r.seed, arm=r.arm, side=r.side, generation=r.gen,
        split='train' if r.seed < SPLIT else 'test',
        handover_id=f'{r.seed}:{r.arm}:{r.side}:{r.gen}',
        pre=dict(previous_snapshot=stamp(prev), predecessor=subject(prev),
                 original=original_item, carried_account=act(before), debt=r.debt),
        inherited=dict(first_observed=stamp(r), heir=subject(r),
            ancestor_id=str(r.parent), age=r.age, account=act(r.report),
            changed_in_transmission=before!=r.report,
            incorrect=(r.report!=r.original if r.date else None),
            debt=r.debt, initial_trust=r.trust, initial_fear=r.fear, initial_vow=bool(r.vow)),
        post=dict(observation=status, account_state=state, adult_opening=adult_record,
            first_exchange=exchange(events[0],other[events[0].q]) if events else None,
            exchange_count=len(events), actions=dict(Counter(ACT[s.action] for s in events)),
            received=dict(Counter(ACT[other[s.q].action] for s in events)),
            ever_mutual_vows=any(s.newvow and other[s.q].newvow for s in events) if events else None,
            last_snapshot=dict(**stamp(end), age=end.age, trust_after=end.newtrust,
                vow_after=bool(end.newvow), filed_day_after=end.filed or None),
            next_heir_id=str(next_row.id) if next_row else None, cutoff=end.q==400))


def records(root):
    weights = [0,1,4,7,8,6]
    for seed in range(51000,51080):
        for arm,pair in enumerate(load(root,seed)):
            for side,c in enumerate(pair):
                other = pair[1-side]
                date = original = report = weight = debt = 0
                for j,r in enumerate(c):
                    before = report
                    lane = 20*r.gen+side
                    if r.changed:
                        assert r.age==0 and r.id!=r.parent and r.trust==44
                        if date and draw(seed,lane+6)%3==0:
                            report = 3 if report==4 else 4
                        weight //= 2
                    opening = r.gen>0 and r.age>=18 and c[j-1].age<18
                    correction = bool(opening and date and draw(seed,lane+8)%2 and original!=report)
                    if correction:
                        report = original
                    assert bool(r.discovered) == correction
                    if opening:
                        modifier = (15 if report!=4 else -24) if date else 0
                        assert r.trust == cap(c[j-1].trust+modifier-(debt if date else 0))
                        assert r.fear == cap(c[j-1].fear+(debt if date else 0))
                    assert (r.date,r.original,r.report,r.debt) == (date,original,report,debt)
                    if not date:
                        assert (r.author,r.recipient) == (0,0)
                    if r.changed:
                        yield evidence(c,other,j,before)
                    if r.action >= 0:
                        incoming = other[j].action
                        if incoming and weights[incoming]>=weight:
                            date,original,report,weight = day(j),incoming,incoming,weights[incoming]
                        debt = max(0,min(30,debt+10*(incoming==4)-10*(incoming==5)))
                        silence = r.silence+1 if incoming in (0,4) else 0
                        target = cap(r.trust+4*(incoming in (1,2,3,5))+8*(incoming==2)
                                     +7*(incoming==5)-28*(incoming==4)-4*(silence>2))
                        assert r.newtrust == target
                        assert r.newvow == (0 if r.action==4 else 1 if r.action==3 else r.vow)
                    else:
                        assert r.newtrust == r.trust and r.newvow == r.vow
                    assert r.filed == date


def main(root,out):
    if not __debug__:
        raise RuntimeError('Run without -O so validation is active')
    rows = list(records(root))
    assert len(rows) == 562 == len({r['handover_id'] for r in rows})
    result = ''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows)
    out.write_bytes(result.encode())
    assert [json.loads(s) for s in out.read_text().splitlines()] == rows
    print(Counter(r['post']['account_state'] for r in rows))
    print(len(rows),sha256(result.encode()).hexdigest())


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
