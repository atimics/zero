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
