import unittest
from speak import *

ROOT=Path(__file__).parent
class TestSpeech(unittest.TestCase):
    def test_complete(self):
        row=json.loads(CASE.read_text())
        perf=json.loads((ROOT/'performance.json').read_text())
        self.assertEqual(perf['events'][:4],perf['early_discovery'][:4])
        for b in BRANCHES:
            ids=[i for i,e in enumerate(row[b]) if {e['actor'],e['target']}==VOICE.keys()]
            self.assertEqual(ids,[s['id'] for s in perf[b]])
            withheld=set()
            for s in perf[b]:
                e=visible(row[b][s['id']])
                self.assertCountEqual(engine.concepts(e),[l['fact'] for l in
                    s['spoken']+s['withheld'] if 'fact' in l])
                for l in s['spoken']:
                    if 'recalled' in l: withheld.remove(l['recalled'])
                if s['withheld']: withheld.add(s['id'])
                self.assertAlmostEqual(sum(s['motives']['actions'].values()),1)
                if s['kind']=='secret': self.assertEqual(s['subjective'],float(e['truth']))

    def test_appraisal(self):
        d=dict(longing=.7,guilt=0,resentment=0)
        self.assertAlmostEqual(appraise(.6,d,0),.6)
        self.assertGreater(appraise(.6,d,1),.6)
        self.assertLess(appraise(.6,dict(d,guilt=1),1),.6)

    def test_scores(self):
        s=json.loads((ROOT/'metrics.json').read_text())
        self.assertLess(s['actions']['context_wait'],s['actions']['baseline_wait'])
        self.assertLess(s['belief']['context'],s['belief']['baseline'])
