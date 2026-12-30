import unittest
from bargain import *

HERE=Path(__file__).parent

class Stakes(unittest.TestCase):
    def test_public_record(self):
        for h in json.loads((HERE/'hearing.json').read_text()).values():
            views={w:dict(p['private']) for w,p in h['private'].items()}
            public={}
            last={}
            for t in h['turns']:
                w=t['speaker']
                other=OTHER[w]
                if other in last: self.assertEqual(last[other],t['listener_before'])
                for k,v in t['disclosed'].items():
                    self.assertEqual(views[w][k],v)
                    self.assertNotIn(k,public)
                    public[k]=v
                if not t['disclosed']: self.assertEqual(t['listener_before'],t['listener_after'])
                last[other]=t['listener_after']
                for l in t['lines']: self.assertTrue(all(s['source'] for s in l['trace']))
            self.assertEqual(last,h['final'])
            for d in h['decisions']:
                self.assertEqual(d['release'],d['margin']>=0)
                for k in BUNDLES[d['item']]: self.assertEqual(k in public,d['release'])
            self.assertEqual(sum(p['goal']['estate'] for p in h['private'].values()),
                             sum(h['result']['balances'].values()))

    def test_record_required(self):
        self.assertFalse(ruling({'punishment':1},{}))
        self.assertFalse(ruling({'punishment':.6},{'record':True}))
        self.assertTrue(ruling({'punishment':.8},{'record':True}))

    def test_metrics(self):
        s=json.loads((HERE/'metrics.json').read_text())
        self.assertLess(s['context'],s['bundle'])
