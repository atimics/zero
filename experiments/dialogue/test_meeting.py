from meet import *
import unittest
from copy import deepcopy

here=Path(__file__).parent
def fixtures():
    return json.loads((ROOT/'witness/performance.json').read_text())

class TestMeeting(unittest.TestCase):
    def test_blind(self):
        for group in fixtures().values():
            views=packets(group)
            stripped={person:{'packet':deepcopy(group[person]['packet'])}
                      for person in ('Mera Rillbank','Corin Gannet')}
            for person,p in stripped.items():
                q=p['packet']
                q['facts']={'report':q['facts']['report']} if person.startswith(A) else {}
                q['things']={k:t for k,t in q['things'].items() if k in ('letter','cloak')}
            self.assertEqual(views,packets(stripped))
            self.assertTrue(views[A].keys().isdisjoint(views[B]))

    def test_turns(self):
        performances=json.loads((here/'conversation.json').read_text())
        self.assertEqual(set(performances),set(BRANCHES))
        for b,r in performances.items():
            private=packets(fixtures()[b])
            seen=set()
            previous={}
            for t in r['turns']:
                w=t['speaker']
                listener=B if w==A else A
                if listener in previous: self.assertEqual(previous[listener],t['listener_before'])
                for k,v in t['shared'].items():
                    self.assertNotIn(k,seen)
                    self.assertEqual(private[w][k],v)
                    seen.add(k)
                if not t['shared']: self.assertEqual(t['listener_before'],t['listener_after'])
                previous[listener]=t['listener_after']
                for line in t['lines']:
                    self.assertTrue(all(step['source'] for step in line['trace']))
            self.assertEqual(previous,r['final'])
            self.assertEqual(r['final'][A],r['final'][B])

    def test_marginal(self):
        table=fit([({'x':i,'y':j},{k:i for k in TOPICS},None,None)
                   for i in range(2) for j in range(2)])
        self.assertEqual(belief(table,{'y':1})['doubt'],.5)
        self.assertGreater(belief(table,{'x':1})['doubt'],.5)
