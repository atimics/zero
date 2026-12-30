import unittest
from render import *

root=Path(__file__).parent

class TestMaterial(unittest.TestCase):
    def test_transitions(self):
        perf=json.loads((root/'performance.json').read_text())
        row=json.loads(CASE.read_text())
        self.assertEqual(perf['events'][:4],perf['early_discovery'][:4])
        for b in BRANCHES:
            ids=[i for i,e in enumerate(row[b]) if {e['actor'],e['target']}==VOICE.keys()]
            self.assertEqual(ids,[s['id'] for s in perf[b]])
            h=House()
            for s in perf[b]:
                h.observe(s['kind'])
                self.assertEqual(s['before'],h.state)
                if s['gesture']:
                    a=Act(**s['gesture'])
                    self.assertIn(a,list(h.options()))
                    self.assertTrue(all(t['source'] for t in s['trace']))
                    h.apply(a)
                self.assertEqual(h.state,s['after'])

    def test_draft(self):
        h=House()
        self.assertFalse(any(a.item in ('answer','letter','seal') for a in h.options()))
        h.observe('letter')
        self.assertFalse(any(a.verb=='finished' for a in h.options()))
        h.apply(next(a for a in h.options() if a.verb=='began'))
        self.assertTrue(any(a.verb=='finished' for a in h.options()))

    def test_scores(self):
        s=json.loads((root/'metrics.json').read_text())
        self.assertLess(s['affect']['logloss'],s['routine']['logloss'])
