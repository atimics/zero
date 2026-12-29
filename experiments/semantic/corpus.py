"""Read field supervision from Crownless. No grammar or labels at inference."""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'full-event-rehearsal/input'
# Semantic annotation vocabulary. Fields are indexed by the source annotations,
# not by their order in the sentence. Different raids can be indistinguishable.
SCHEMA = {
    'horse_bred_0': 'breed place actor recipient',
    'bandit_pressure_1': 'join actor recipient days place',
    'bandit_pressure_0': 'reinforce actor recipient',
    'kingdom_action_0': 'fund actor crowns place',
    'goblin_raided_0': 'raid actor place food crowns',
    'settlement_raided_0': 'raid actor place food crowns',
    'war_declared_0': 'war actor recipient',
    'peace_declared_0': 'peace actor recipient',
    'alliance_declared_0': 'alliance actor recipient',
    'route_closed_0': 'close place',
    'king_anointed_0': 'anoint actor recipient realm',
    'royal_succession_1': 'succeed actor recipient realm',
    'dragon_patron_named_0': 'appoint actor recipient',
    'dragon_slain_0': 'slay actor recipient detail',
    'dragon_retaliation_0': 'burn actor place crowns',
    'bakery_production_0': 'bake place wheat bread',
    'paper_milled_0': 'mill place input material paper',
    'shortage_0': 'hunger place weeks pressure',
    'shortage_1': 'reserve place food target',
    'quarry_output_0': 'quarry place stone',
    'sheep_sheared_0': 'shear place wool',
    'character_died_0': 'death actor age place',
    'notice_posted_0': 'post actor place item',
    'treasure_crafted_0': 'craft place item gold gems weeks',
    'prophecy_delivered_0': 'deliver item place',
    'monastic_succession_1': 'abbot actor recipient',
    'lore_lost_0': 'ruin item',
    'lore_lost_1': 'damage item',
    'harvest_failed_0': 'fail place recipient',
    'masonry_repair_0': 'repair place stone',
    'masonry_repair_1': 'defer place stone',
    'woodlot_harvest_0': 'cut place wood tools',
    'woodlot_harvest_1': 'handcut place wood',
}
NUMBERS = set('days crowns food wheat bread input paper weeks pressure target stone wool age gold gems wood tools'.split())


def read(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def frame(text, rule, fields, base=0):
    action, *roles = SCHEMA[rule].split()
    raw = text.encode()
    spans, gold = [], {}
    for field in fields:
        i = field['field']
        lo, hi = field['start']-base, field['end']-base
        if lo < 0 or raw[lo:hi].decode() != field['text']:
            raise ValueError((rule, text, field))
        gold[roles[i]] = field['text']
        spans.append((lo,hi,roles[i]))
    if set(roles) != set(gold):
        raise ValueError('incomplete fields')
    return dict(text=text, action=action, slots=gold, spans=spans)


def rehearsal(name):
    for r in read(DATA/name):
        if r['rule'] not in SCHEMA or r['unknown'] is not None:
            continue
        line = r['prefix'].splitlines()[-1]
        text = re.sub(r'^- (?:\? )?(?:~ )?', '', line)
        row = frame(text,r['rule'],r['fields'],len(r['prefix'].encode())-1-len(text.encode()))
        row.update(source=r['id'], pair=r['pair'])
        # Learn the speech patterns by replacing marked output spans with roles.
        if not r['retold'] and r['confidence']>=50:
            raw = r['output'].encode()
            for field in sorted(r['copies'],key=lambda x:-x['start']):
                key = SCHEMA[r['rule']].split()[field['field']+1]
                raw = raw[:field['start']] + ('{'+key+'}').encode() + raw[field['end']:]
            row['speech'] = raw.decode()
        yield row


def dataset():
    train = list(rehearsal('rehearsal.jsonl'))
    test, stats = [], Counter()
    seen = set()
    for path in sorted(ROOT.glob('*/input/*accounts.jsonl')):
        for r in read(path):
            src = r['source']['provenance']
            side = 'train' if src['world_seed'] < 1800 else 'test'
            stats[side+'_raw'] += 1
            p = r.get('packet')
            if not p or p['rule'] not in SCHEMA:
                stats[side+'_unsupported'] += 1
                continue
            if p['text'] != r['event']['text']:
                stats[side+'_conflict'] += 1
                continue
            key = side,p['text']
            if key in seen:
                stats[side+'_duplicate'] += 1
                continue
            seen.add(key)
            row = frame(p['text'],p['rule'],p['fields'])
            row.update(world=src['world_seed'],day=r['event']['day'],
                       source=src['event_id'],account=r['id'])
            (train if side=='train' else test).append(row)
    known = {r['text'] for r in train}
    stats['test_seen_text'] = sum(r['text'] in known for r in test)
    return train,test,dict(stats)
