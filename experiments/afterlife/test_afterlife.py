import unittest
from voice import *

root=Path(__file__).parent
trained=json.loads((root/'training.json').read_text())

class Persistent(unittest.TestCase):
    def test_decay(self):
        m=Mind()
        m.tick(10)
        m.shift('guilt',1)
        m.tick(28)
        self.assertAlmostEqual(m.level['guilt'],.5)
        with self.assertRaises(AssertionError): m.tick(27)

    def test_reactivation(self):
        row=json.loads(CASE.read_text())
        for branch in BRANCHES:
            values=[]
            for echo in [False,True]:
                minds=defaultdict(Mind)
                for e in row[branch]:
                    if {e['actor'],e['target']}==VOICE.keys():
                        advance(minds,visible(e),trained['means'],echo)
                values.append(minds[next(iter(VOICE))].level['guilt'])
            if branch=='events': self.assertGreater(values[1],values[0])
            else: self.assertEqual(values,[0,0])

    def test_performance(self):
        perf=json.loads((root/'performance.json').read_text())
        self.assertEqual(perf['events'][:4],perf['early_discovery'][:4])
        row=json.loads(CASE.read_text())
        for b in BRANCHES:
            ids=[i for i,e in enumerate(row[b]) if {e['actor'],e['target']}==VOICE.keys()]
            self.assertEqual(ids,[s['id'] for s in perf[b]])
            for s in perf[b]:
                e=visible(row[b][s['id']])
                self.assertEqual(engine.concepts(e),[l['fact'] for l in s['lines']])
                if s['reflection']:
                    self.assertTrue(all(t['source'] for t in s['reflection']['trace']))
                for person in VOICE:
                    self.assertTrue(all(0<=v<=1 for v in s['feelings'][person].values()))

    def test_heads(self):
        for scores in trained['scores'].values():
            self.assertLess(scores['persistent'],scores['immediate'])
