import unittest
import run
from twins import *

class LedgerTests(unittest.TestCase):
    def test_disclosure(self):
        a,b,c=map(Self,'ABC')
        e=dict(kind='letter',actor='A',target='B',belief=False,truth=True,year=6)
        for person in a,b,c: person.observe(e)
        self.assertEqual(a.beliefs,{})
        self.assertEqual(b.beliefs,{'A':False})
        self.assertEqual(c.history,[])
        b.observe(dict(kind='secret',year=12,actor='B',target='A',truth=True))
        self.assertEqual([e['kind'] for e in b.history],['letter','doubt','trust'])
        self.assertEqual(b.beliefs,{'A':True})

    def test_private(self):
        a=Self('A')
        a.observe(dict(kind='legacy',actor='A',target='A',year=26,
                       dispute=1,estate=6,deed={'truth':True}))
        self.assertNotIn('truth',str(a.history))
        self.assertEqual(a.plan('future','child')[-1]['kind'],'warn')

    def test_direction(self):
        a=Self('A')
        a.observe(dict(kind='love',actor='A',target='Maud',year=2))
        p=a.plan('future','child')
        f=dict(alternatives(p))['direction']
        r=Ranker()
        l=['I loved Maud.','I shelter you.']
        self.assertEqual(r.margin(p,f,l,'A',True),0)
        self.assertGreater(r.margin(p,f,l,'A'),0)
        self.assertLess(r.margin(p,f,['Maud loved me.',l[1]],'A'),0)
