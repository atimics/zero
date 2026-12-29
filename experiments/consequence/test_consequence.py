import unittest
from perform_pair import *
from learn import train

ROOT=Path(__file__).parent

class Consequence(unittest.TestCase):
    def test_online(self):
        e=dict(year=56,kind='letter',actor='A',target='B',belief=False)
        self.assertEqual(state([visible(e)]),state([visible(dict(e,truth=True,open_at=7))]))
        self.assertNotEqual(state([e]),state([dict(e,belief=True)]))

    def test_learning(self):
        def estimate(delta):
            events=[dict(kind='legacy',actor=x,target=x,estate=4) for x in 'ab']
            events.extend([dict(kind='letter',actor='a',target='b',belief=True,year=3),
                           dict(kind='loss',actor='a',target='b',estate=4+delta,year=6)])
            t=train([dict.fromkeys(BRANCHES,events)])
            return forecast(t,dict(belief=True),4)[0]
        self.assertEqual(estimate(-2),-2)
        self.assertEqual(estimate(1),1)

    def test_heldout(self):
        scores=json.loads((ROOT/'evaluation.json').read_text())
        for phase in scores.values():
            for k in phase['constant']:
                self.assertLess(phase['fitted'][k],phase['constant'][k])

    def test_performance(self):
        perf=json.loads((ROOT/'performance.json').read_text())
        row=json.loads(CASE.read_text())
        self.assertEqual(perf['events'][:4],perf['early_discovery'][:4])
        moves=fit()
        for b in BRANCHES:
            ids=[i for i,e in enumerate(row[b]) if {e['actor'],e['target']}==VOICE.keys()]
            self.assertEqual(ids,[s['id'] for s in perf[b]])
            for s in perf[b]:
                e=visible(row[b][s['id']])
                self.assertEqual(engine.concepts(e),[l['fact'] for l in s['lines']])
                if s['image']:
                    img=s['image']
                    self.assertIn(img['measurement'],moves)
                    self.assertEqual(img['measurement']['verb'],img['trace'][0]['head'])
