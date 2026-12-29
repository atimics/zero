import unittest
from engine import *

ROOT=Path(__file__).parent
class Meaning(unittest.TestCase):
    def test_frozen_performance(self):
        row=json.loads((ROOT.parent/'composition/case.jsonl').read_text())
        results=json.loads((ROOT/'performance.json').read_text())
        for branch,scenes in results.items():
            events=[e for e in row[branch] if {e['actor'],e['target']}=={'Rose Rillbank','Willem Gannet'}]
            self.assertEqual(events,[s['event'] for s in scenes])
            for s in scenes:
                self.assertEqual(concepts(s['event']),[l['fact'] for l in s['lines']])
                for l in s['lines']:
                    self.assertTrue(l['trace'])
                    self.assertGreater(l['rejected'],0)
        self.assertEqual([s['lines'] for s in results['events'][:4]],
                         [s['lines'] for s in results['early_discovery'][:4]])

    def test_scope(self):
        fact=dict(predicate='learn',agent=VOICE,content=dict(predicate='keep',agent=HEARER,patient='promise'))
        for other in corrupt(fact):
            self.assertTrue(any(checks(features(fact),features(other))))
        self.assertEqual(features(fact)['scope'],'learn')

    def test_polarity(self):
        row=json.loads((ROOT.parent/'composition/case.jsonl').read_text())
        for e in row['events']:
            if e['kind']=='secret':
                for truth in (False,True):
                    f=concepts(dict(e,truth=truth))[-1]
                    self.assertEqual(features(f)['polarity'],truth)


if __name__=='__main__': unittest.main()
