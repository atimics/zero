import unittest
from decode import CASE,VOICE,Path,json,engine,visible,motifs

class Earned(unittest.TestCase):
    def test_sources(self):
        row=json.loads(CASE.read_text())
        results=json.loads(Path(__file__).with_name('performance.json').read_text())
        self.assertEqual(set(results),{'events','early_discovery'})
        self.assertEqual(results['events'][:4],results['early_discovery'][:4])
        for branch,scenes in results.items():
            events=row[branch]
            direct=[i for i,e in enumerate(events) if {e['actor'],e['target']}==VOICE.keys()]
            self.assertEqual(direct,[s['id'] for s in scenes])
            for s in scenes:
                event=visible(events[s['id']])
                self.assertEqual(engine.concepts(event),[l['fact'] for l in s['lines']])
                image=s['image']
                a,b=sorted((image['agent'],image['patient']),key=lambda x:x['id'])
                self.assertEqual(b['id'],s['id'])
                self.assertLess(a['id'],b['id'])
                for x in (a,b):
                    self.assertIn(x,list(motifs(visible(events[x['id']]),x['id'])))
                self.assertTrue(all(t['source'] for t in image['trace']))

    def test_visibility(self):
        e=dict(kind='letter',year=1,actor='A',target='B',belief=False)
        self.assertEqual(visible(e),visible(dict(e,truth=True,open_at=2)))
