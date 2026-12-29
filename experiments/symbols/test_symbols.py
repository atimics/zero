import unittest
from induce import *

class Symbols(unittest.TestCase):
    def test_inflection(self):
        m=dict(forms={'found/VBD':'founded','find/VBD':'found'},
               rules={'VBD|@':{'@':1}},source={'VBD|@|@':['test',1]})
        for lemma,surface,want in [('find',False,'found'),('found',True,'found'),('found',False,'founded')]:
            self.assertEqual(engine.syntax.linearize(m,('VBD',lemma,{}),surface=surface)[0],[want])

    def test_transfer(self):
        ctx=context([['a','b'],['c','d']])
        self.assertEqual(project(ctx,dict(a={},b={'x':1},c={},d={'y':1}))['a'],{'x':1.35})
        d=json.loads(Path(__file__).with_name('induction.json').read_text())
        self.assertTrue(any(set(s)!=set(d['shuffled'][k]) for k,s in d['symbols'].items()))

    def test_first_run(self):
        from sing import CASE,VOICE,visible,motifs
        root=Path(__file__).parent
        m=json.loads((root/'induction.json').read_text())
        case=json.loads(CASE.read_text())
        perf=json.loads((root/'performance.json').read_text())
        self.assertEqual(set(perf),{'events','early_discovery'})
        self.assertEqual(perf['events'][:4],perf['early_discovery'][:4])
        for branch,scenes in perf.items():
            events=case[branch]
            self.assertEqual([s['id'] for s in scenes],[i for i,e in enumerate(events)
                             if {e['actor'],e['target']}==VOICE.keys()])
            for s in scenes:
                e=visible(events[s['id']])
                self.assertEqual([l['fact'] for l in s['lines']],engine.concepts(e))
                image=s['image']
                self.assertEqual(image['verb'],image['trace'][0]['head'])
                a,b=sorted((image['agent'],image['patient']),key=lambda x:x['id'])
                self.assertLess(a['id'],b['id'])
                self.assertEqual(b['id'],s['id'])
                for x in (a,b):
                    self.assertIn(x,list(motifs(m,visible(events[x['id']]),x['id'])))
